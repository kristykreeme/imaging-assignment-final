"""Live inference for the prototype: every request runs the member's notebook pipeline.

Nothing here reads a saved mask or a saved prediction. The pipeline() function
comes from app/study_methods/<member>.py, generated from the member's notebook,
and the choices it needs come from <member>/results/selection.json. Reference
masks are used only to score and outline a known dataset image, never to make
the prediction.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import sys
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'group_study'))
import analysis  # noqa: E402  (scoring only: Dice, lesion counts)
import classify  # noqa: E402  (approved models and the pooled training rows)
from study_methods import charvi, evangeline, kritikaa, sama  # noqa: E402

METHODS = dict(charvi=charvi, sama=sama, kritikaa=kritikaa, evangeline=evangeline)
NAMES = dict(charvi='Charvi', sama='Samaa', kritikaa='Kritikaa', evangeline='Evangeline')
TARGET = dict(charvi='liver', sama='liver', kritikaa='tumour', evangeline='tumour')
STEP_NAMES = {'diffusion': 'anisotropic diffusion', 'bilateral': 'bilateral filter', 'nlm': 'non-local means',
              'guided': 'guided filter', 'median': 'median filter', 'Gaussian': 'Gaussian filter',
              'CLAHE': 'CLAHE', 'HE': 'HE', 'butterworth': 'Butterworth low-pass', 'homomorphic': 'homomorphic filter'}
MAX_FILES = 50


def png(data, mask=False):
    """Decode one upload. Only single-frame 8-bit PNGs of 512 x 512 are accepted."""
    if not data.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Upload PNG files only.')
    # Pillow can silently convert 16-bit RGB to 8-bit RGB. Check the PNG header first.
    if len(data) < 33 or data[12:16] != b'IHDR' or data[24] != 8:
        raise ValueError('Use an 8-bit grayscale PNG.')
    try:
        with Image.open(BytesIO(data), formats=['PNG']) as img:
            img.verify()
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError('The PNG is incomplete or damaged.') from error
    with Image.open(BytesIO(data), formats=['PNG']) as img:
        if getattr(img, 'is_animated', False) or img.size != (512, 512):
            raise ValueError('Use a single 512 x 512 PNG per file.')
        if img.mode not in ('L', 'RGB', 'RGBA'):
            raise ValueError(f'Use an 8-bit grayscale PNG (this file is mode {img.mode}).')
        if 'transparency' in img.info:
            raise ValueError('Remove transparency before uploading.')
        if img.mode in ('RGB', 'RGBA'):
            rgb = np.asarray(img)
            if img.mode == 'RGBA' and rgb[:, :, 3].min() != 255:
                raise ValueError('Remove transparency before uploading.')
            if not np.all(rgb[:, :, :3] == rgb[:, :, :1]):
                raise ValueError('Use a grayscale PNG without coloured annotations.')
        a = np.asarray(img.convert('L'))
    if mask:
        return a > 0
    if np.ptp(a) == 0 or not ((a > 0) & (a < 255)).any():
        raise ValueError('This looks like a blank image or a binary mask. Choose a CT slice from images/.')
    return a


def scores(pred, ref):
    """Dice and IoU against a reference; None when there is no reference or it has no target."""
    if ref is None or not ref.any():
        return None, None
    return analysis.dice_iou(pred, ref)


def contours(a, pred, ref=None, base_rgb=False):
    """Red band (3 px) just inside the prediction, green band (4 px) just outside the reference.

    Putting the two bands on opposite sides of each boundary keeps both visible
    where they coincide. A mask thinner than 6 px is filled red, so a small
    tumour is never hidden.
    """
    rgb = a.copy() if base_rgb else cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if ref is not None and ref.any():
        green = (cv2.dilate(ref.astype('uint8'), k, iterations=4) > 0) & ~ref
        rgb[green] = (0, 255, 0)
    if pred.any():
        red = pred & ~(cv2.erode(pred.astype('uint8'), k, iterations=3) > 0)
        rgb[red] = (255, 0, 0)
    return rgb


def zoom(rgb, *masks, pad=40):
    """Crop an overlay around the given masks and enlarge it to 512 px for small targets."""
    union = np.zeros(rgb.shape[:2], bool)
    for m in masks:
        if m is not None:
            union |= m
    if not union.any():
        return rgb
    y, x = np.where(union)
    y0, y1 = max(y.min() - pad, 0), min(y.max() + 1 + pad, rgb.shape[0])
    x0, x1 = max(x.min() - pad, 0), min(x.max() + 1 + pad, rgb.shape[1])
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = max(min(cy - side // 2, rgb.shape[0] - side), 0), max(min(cx - side // 2, rgb.shape[1] - side), 0)
    crop = rgb[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (512, 512), interpolation=cv2.INTER_NEAREST)


def strategy_name(s):
    """Lower-case a method name for running text, except names of people."""
    return s if s.split()[0] in ('Sauvola', 'Niblack', 'Chan-Vese') else s[0].lower() + s[1:]


def describe_phases(member, sel):
    """The algorithm of each phase, with the parameters chosen on training slices."""
    ops = METHODS[member]
    norm = 'percentile stretch (2nd-98th percentile of the Otsu body)'
    if ops.NORMALIZATION != 'Percentile stretch':
        norm += ' + ' + ops.NORMALIZATION.lower()
    steps = [] if sel['path'] == 'unenhanced' else sel['path'].split('+')
    enh = []
    for step in steps:
        label = STEP_NAMES.get(step, step)
        if step == ops.EDGE:
            label += ' (' + ', '.join(f'{k}={v}' for k, v in sel['edge_params'].items()) + ')'
        if step == 'HE':
            label = 'HE (not shown)'
        enh.append(label)
    phase1 = norm + ' → ' + (' → '.join(enh) if enh else 'no enhancement (unenhanced path selected)')
    se = getattr(ops, 'SE_NAME', 'custom')
    if TARGET[member] == 'liver':
        g = sel['gate']
        phase2 = (f"liver search area → {strategy_name(sel['strategy'])} → opening and closing ({se} element), hole filling "
                  f"→ liver-present check (overlap {g['t']}, grey-level change {g['zmax']})")
    else:
        lp = ', '.join(f'{k}={v}' for k, v in sel.get('liver_step', sel.get('liver_gate')).items() if k != 'amin')
        r = sel['reject']
        phase2 = (f"liver step: {ops.LIVER_STEP_NAME} ({lp}) → convex hull search area → {strategy_name(sel['strategy'])} "
                  f"→ opening and closing ({se} element) → keep blobs with area ≥ {r['amin']} px, darkness ≥ {r['cmin']}, "
                  f"solidity ≥ {r['smin']}, inside share ≥ {r['imin']}")
    phase3 = f"16 shared features → StandardScaler → {classify.MEMBER_MODEL[member]} trained on 160 pooled training slices (80/20 split)"
    return dict(phase1=phase1, phase2=phase2, phase3=phase3)


def describe(member, sel):
    """Full pipeline description in one line."""
    p = describe_phases(member, sel)
    return ' → '.join([p['phase1'], p['phase2']])


def cnr(image, inside, around):
    """Contrast-to-noise ratio between two regions of an image."""
    a, b = image[inside].astype(float), image[around].astype(float)
    if not a.size or not b.size:
        return None
    return float(abs(a.mean() - b.mean()) / max(np.sqrt(a.var() + b.var()), 1e-9))


def enhancement_metrics(normalized, enhanced, target, liver_ref, tumour_ref):
    """PSNR of the enhanced image against the normalized one, and CNR of the target before and after."""
    psnr = None if np.array_equal(normalized, enhanced) else float(cv2.PSNR(normalized, enhanced))
    out = dict(psnr=psnr, cnr_before=None, cnr_after=None)
    if target == 'liver' and liver_ref is not None and liver_ref.any():
        ring = (cv2.dilate(liver_ref.astype('uint8'), np.ones((21, 21), np.uint8)) > 0) & ~liver_ref
        inside, around = liver_ref, ring
    elif target == 'tumour' and tumour_ref is not None and tumour_ref.any() and liver_ref is not None:
        inside, around = tumour_ref, liver_ref & ~tumour_ref
    else:
        return out
    out.update(cnr_before=cnr(normalized, inside, around), cnr_after=cnr(enhanced, inside, around))
    return out


def shown_enhancement(member, sel, stages):
    """The enhanced image without any HE step, or None when only HE was applied."""
    ops = METHODS[member]
    steps = sel['path'].split('+')
    if steps == ['HE']:
        return None, 'HE (not shown)'
    if steps[-1] == 'HE':
        first = steps[0]
        return ops.make_methods(sel)[first](stages['normalized']), STEP_NAMES[first] + ' (before HE)'
    title = ' + '.join(STEP_NAMES.get(s, s) for s in steps)
    return stages['enhanced'], title


def batch_metrics(pairs):
    """Accuracy, recall, specificity and F1 for (true, predicted) labels of the uploaded batch."""
    if not pairs:
        return None
    truth, predictions = zip(*pairs)
    return classify.scores(truth, predictions)


@dataclass
class Reference:
    member: str
    key: str
    split: str
    label: int
    mask: np.ndarray


def reference_index():
    """Keep the grouping information separate from the scoring annotations."""
    index, groups = {}, {}
    for m in METHODS:
        manifest = pd.read_csv(ROOT / 'data' / f'{m}_50' / 'manifest.csv')
        for r in manifest.itertuples():
            index[r.png_pixels_sha256] = (m, r.id, r.split, int(r.label))
            groups[r.png_pixels_sha256] = r.group_id
    return index, groups


INDEX, GROUPS = reference_index()


def image_groups(images):
    """Keep known slice pairs together. New uploads form a separate input batch."""
    batches = {}
    for name, image in images.items():
        group = GROUPS.get(sha256(image.tobytes()).hexdigest())
        batches.setdefault(group, {})[name] = image
    return batches.values()


def lookup(image, target):
    """Reference for a known dataset image, matched by exact pixels, never by filename."""
    hit = INDEX.get(sha256(image.tobytes()).hexdigest())
    if hit is None:
        return None
    m, key, split, label = hit
    path = ROOT / 'data' / f'{m}_50' / split / target / f'{key}.png'
    return Reference(m, key, split, label, png(path.read_bytes(), mask=True))


class Model:
    """One member's pipeline plus the approved classifier, refitted on the 160 training rows."""

    def __init__(self, member):
        self.member = member
        self.ops = METHODS[member]
        self.target = TARGET[member]
        self.sel = json.loads((ROOT / member / 'results' / 'selection.json').read_text())
        self.name = classify.MEMBER_MODEL[member]
        train = pd.read_csv(ROOT / 'group_study' / 'combined_200.csv')
        self.features = classify.feature_columns(train)
        assert self.features == list(self.ops.FEATURES)
        self.training_ids = {f'p{r.patient}_s{r.slice:03d}' for r in train.itertuples() if r.phase3 == 'train'}
        train = train[train.phase3 == 'train']
        self.classifier = classify.pipeline(self.name).fit(train[self.features], train.label)
        self.pipeline_text = describe(member, self.sel)
        self.phases = describe_phases(member, self.sel)
        # Held-out scores of this model from group_study/classify.py (40 pooled test slices).
        table = pd.read_csv(ROOT / member / 'results' / 'classification.csv')
        row = table[(table.model == self.name) & table.set.str.startswith('test, pooled')].iloc[0]
        self.study_test = {k: float(row[k]) for k in ('accuracy', 'recall', 'specificity', 'F1')}

    def run(self, images):
        """Process {name: image} live and return per-image results with every stage."""
        started = time.perf_counter()
        stages = {}
        for batch in image_groups(images):
            stages.update(self.ops.pipeline(batch, self.sel))
        # Segmentation uses neighbouring slices, so report its average time.
        elapsed_ms = 1000 * (time.perf_counter() - started)
        prep_ms = sum(s['enhancement_ms'] for s in stages.values())
        segmentation_ms = (elapsed_ms - prep_ms) / len(images)
        rows = []
        for name, image in images.items():
            s = stages[name]
            t = time.perf_counter()
            values, _ = self.ops.extract(s['normalized'], s['enhanced'], s['roi'], s['candidates'])
            frame = pd.DataFrame([values], columns=self.features)
            prediction = int(self.classifier.predict(frame)[0])
            # For SVM the predicted label can differ from the most probable label.
            column = list(self.classifier.classes_).index(prediction)
            confidence = float(self.classifier.predict_proba(frame)[0, column])
            step3 = time.perf_counter() - t
            liver_ref = lookup(image, 'liver')
            tumour_ref = lookup(image, 'tumour')
            ref = liver_ref if self.target == 'liver' else tumour_ref
            dice, iou = scores(s['final'], ref.mask if ref else None)
            shown, shown_title = shown_enhancement(self.member, self.sel, s)
            lesion = (analysis.lesions(s['final'], ref.mask) if (ref is not None and self.target == 'tumour') else None)
            rows.append(dict(name=name, stages=s, prediction=prediction, confidence=confidence, reference=ref,
                             dice=dice, iou=iou, shown=shown, shown_title=shown_title, pixels=int(s['final'].sum()),
                             features=dict(zip(self.features, values)), lesions=lesion,
                             timing=dict(enhancement=s['enhancement_ms'], segmentation=segmentation_ms,
                                         classification=1000 * step3),
                             enhancement=enhancement_metrics(s['normalized'], s['enhanced'], self.target,
                                                             liver_ref.mask if liver_ref else None,
                                                             tumour_ref.mask if tumour_ref else None)))
        return rows, time.perf_counter() - started
