"""Local browser prototype. Run with:  .venv/bin/python -B app/app.py  (Windows: .venv\\Scripts\\python.exe -B app\\app.py)

The user picks slices from the built-in gallery (or uploads PNGs), clicks Process,
and the server runs the selected member's notebook pipeline on those pixels right
then. No saved mask or prediction is read. Open http://127.0.0.1:8765.
"""
import argparse
import base64
from datetime import datetime
import errno
import json
import re
import sys
import traceback
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Semaphore
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen

import cv2
import numpy as np

from study import strategy_name, MAX_FILES, NAMES, STEP_NAMES, Model, contours, png, zoom, batch_metrics

# Each tumour member is paired with a liver member so every image shows both organs.
PAIR = {'charvi': 'evangeline', 'evangeline': 'charvi', 'sama': 'kritikaa', 'kritikaa': 'sama'}

HOST = '127.0.0.1'
PORT = 8765
URL = f'http://{HOST}:{PORT}'
HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data'
SETS = {'test': 'Segmentation test', 'extra': 'Extra patient · classifier training', 'train': 'Training'}
lock = Semaphore(1)
LABELS = {0: 'No tumour', 1: 'Tumour'}


def uri(a):
    """Encode a grey image, boolean mask or RGB image as a PNG data URI."""
    if a.dtype == bool:
        a = a.astype('uint8') * 255
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    return 'data:image/png;base64,' + base64.b64encode(cv2.imencode('.png', a)[1].tobytes()).decode()


@lru_cache(maxsize=4)
def model(member):
    """Load one member's pipeline and refit the approved classifier once per server start."""
    return Model(member)


def decode(item):
    """Validate one uploaded file and return (name, 8-bit image)."""
    if not isinstance(item, dict) or not isinstance(item.get('name'), str) or not item['name'].strip():
        raise ValueError('Each upload needs a filename.')
    if not isinstance(item.get('data'), str):
        raise ValueError('Missing PNG data.')
    try:
        raw = base64.b64decode(item['data'], validate=True)
    except ValueError:
        raise ValueError('Could not read the uploaded file.') from None
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError(f"{item['name']}: use PNG files up to 2 MB.")
    try:
        return item['name'], png(raw)
    except (ValueError, OSError) as e:
        raise ValueError(f"{item['name']}: {e}") from None


KEY_FEATURES = [('roi_area_pixels', 'Liver area (px)', 0), ('roi_mean_grey', 'Liver mean grey', 1),
                ('roi_glcm_contrast', 'Liver GLCM contrast', 3), ('roi_glcm_entropy', 'Liver GLCM entropy', 3),
                ('roi_eccentricity', 'Liver eccentricity', 3), ('lesion_area_fraction', 'Lesion share of liver', 3)]


@lru_cache(maxsize=4)
def gallery(member):
    """The member's 50 dataset slices, grouped by set, with small previews.

    Only the input images are listed and shown; masks stay on disk and are used
    after processing, matched by exact pixels, to score the live result.
    """
    out = []
    for key, title in SETS.items():
        for path in sorted((DATA / f'{member}_50' / key / 'images').glob('*.png')):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            small = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
            thumb = 'data:image/jpeg;base64,' + base64.b64encode(cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()
            out.append(dict(id=path.stem, set=key, set_title=title, thumb=thumb))
    return out


def sample(member, item):
    """Read one gallery slice from disk by member, set and id (input image only)."""
    if not isinstance(item, dict):
        raise ValueError('Unknown gallery image.')
    key, name = item.get('set'), item.get('id', '')
    if not isinstance(key, str) or key not in SETS or not isinstance(name, str) or not re.fullmatch(r'p\d+_s\d+', name):
        raise ValueError('Unknown gallery image.')
    path = DATA / f'{member}_50' / key / 'images' / f'{name}.png'
    if not path.is_file():
        raise ValueError(f'{name}: not in the gallery.')
    return f'{name}.png', png(path.read_bytes())


def panel(title, image, note=None):
    """One captioned image in a step; image None means 'not shown'."""
    return dict(title=title, image=None if image is None else uri(image), note=note)


def phases(member, r):
    """The three steps for one image, each with its pictures, algorithm and numbers."""
    m = model(member)
    s = r['stages']
    ref = r['reference'].mask if r['reference'] else None
    e = r['enhancement']
    step1 = dict(algorithm=m.phases['phase1'], panels=[
        panel('Original slice', s['original']),
        panel(f'Normalized · {m.ops.NORMALIZATION.lower()}', s['normalized']),
        panel(f"Enhanced · {r['shown_title']}", r['shown'], None if r['shown'] is not None else 'HE output is not displayed'),
    ], metrics=[('PSNR vs normalized', None if e['psnr'] is None else f"{e['psnr']:.1f} dB"),
                (f'{m.target.capitalize()} CNR before → after',
                 None if e['cnr_before'] is None else f"{e['cnr_before']:.2f} → {e['cnr_after']:.2f}")])
    area = 'Liver search area' if m.target == 'liver' else f'Search area · convex hull of {m.ops.LIVER_STEP_NAME} liver'
    final_note = 'after the liver-present check' if m.target == 'liver' else 'after the size / darkness / solidity rule'
    step2_metrics = [('Dice', None if r['dice'] is None else f"{r['dice']:.3f}"),
                     ('IoU', None if r['iou'] is None else f"{r['iou']:.3f}"),
                     (f'Predicted {m.target} px', f"{r['pixels']:,}"),
                     (f'Reference {m.target} px', None if ref is None else f"{int(ref.sum()):,}")]
    if r['lesions'] is not None and r['lesions']['reference_lesions']:
        step2_metrics.append(('Lesions found', f"{r['lesions']['lesions_found']} of {r['lesions']['reference_lesions']}"))
    step2 = dict(algorithm=m.phases['phase2'], panels=[
        panel(area, s['search']),
        panel(f"Raw mask · {m.sel['strategy']}", s['raw']),
        panel(f'Cleaned · opening, closing ({m.ops.SE_NAME})', s['clean']),
        panel(f'Final mask · {final_note}', s['final']),
    ], metrics=step2_metrics)
    f = r['features']
    step3 = dict(algorithm=m.phases['phase3'], prediction=LABELS[r['prediction']], confidence=r['confidence'],
                 truth=LABELS[r['reference'].label] if r['reference'] else None,
                 features=[(label, f"{f[k]:,.{d}f}") for k, label, d in KEY_FEATURES])
    return [step1, step2, step3]


def members():
    """One-line summary of each member's selected pipeline for the picker."""
    out = {}
    for k in ('charvi', 'sama', 'kritikaa', 'evangeline'):
        m = model(k)
        path = 'no enhancement' if m.sel['path'] == 'unenhanced' else ' + '.join(STEP_NAMES.get(x, x) for x in m.sel['path'].split('+'))
        liver = f"{m.ops.LIVER_STEP_NAME} liver step → " if m.target == 'tumour' else ''
        out[k] = dict(name=NAMES[k], target=m.target,
                      summary=f"{path} → {liver}{strategy_name(m.sel['strategy'])} → {m.name}")
    return out


def render(q):
    """Run the member's pipeline on the uploaded images now and build the response."""
    if not isinstance(q, dict):
        raise ValueError('Expected an analysis request.')
    member = q.get('member')
    if not isinstance(member, str) or member not in NAMES:
        raise ValueError('Choose a member.')
    files, picks = q.get('files', []), q.get('samples', [])
    if not isinstance(files, list) or not isinstance(picks, list) or not 1 <= len(files) + len(picks) <= MAX_FILES:
        raise ValueError(f'Choose 1 to {MAX_FILES} images.')
    chosen = [decode(f) for f in files] + [sample(member, p) for p in picks]
    if len({name for name, _ in chosen}) != len(chosen):
        raise ValueError('Use unique file names.')
    images = dict(chosen)
    m = model(member)
    partner = model(PAIR[member])
    rows, seconds = m.run(images)
    other, seconds_other = partner.run(images)
    other = {r['name']: r for r in other}
    organs = {m.target: m, partner.target: partner}
    out, dice, iou = [], [], []
    for r in rows:
        ref = r['reference']
        o = other[r['name']]
        by_target = {m.target: r, partner.target: o}
        if r['dice'] is not None:
            dice.append(r['dice'])
            iou.append(r['iou'])
        original = r['stages']['original']
        views = {}
        for target in ('liver', 'tumour'):
            x = by_target[target]
            refmask = x['reference'].mask if x['reference'] else None
            full = contours(original, x['stages']['final'], refmask)
            views[target] = dict(member=NAMES[organs[target].member], dice=x['dice'], iou=x['iou'],
                                 overlay=uri(full), zoomed=uri(zoom(full, x['stages']['final'], refmask, x['stages']['search'])))
        both = cv2.cvtColor(original, cv2.COLOR_GRAY2RGB)
        masks = []
        for x in by_target.values():
            prediction = x['stages']['final']
            reference = x['reference'].mask if x['reference'] else None
            masks.extend([prediction, reference])
            both = contours(both, prediction, reference, base_rgb=True)
        views['all'] = dict(overlay=uri(both), zoomed=uri(zoom(both, *masks)))
        out.append(dict(
            name=r['name'], prediction=LABELS[r['prediction']], label=r['prediction'],
            truth=LABELS[ref.label] if ref else None, truth_label=ref.label if ref else None,
            correct=None if ref is None else bool(ref.label == r['prediction']),
            classifier_training=None if ref is None else ref.key in m.training_ids,
            false_alarm=bool(ref is not None and not ref.mask.any() and r['pixels'] > 0),
            dice=r['dice'], iou=r['iou'], pixels=r['pixels'],
            reference_pixels=int(ref.mask.sum()) if ref else None,
            views=views,
            timing={k: round(v, 1) for k, v in r['timing'].items()},
            phases=phases(member, r)))
    known = [(x['truth_label'], x['label']) for x in out if x['truth_label'] is not None]
    return dict(member=NAMES[member], target=m.target, partner=NAMES[partner.member], pipeline=m.pipeline_text,
                phase_algorithms=m.phases,
                partner_pipeline=partner.pipeline_text, classifier=m.name,
                rows=out, mean_dice=float(np.mean(dice)) if dice else None,
                mean_iou=float(np.mean(iou)) if iou else None, scored=len(dice),
                classification=batch_metrics(known), study_test=m.study_test,
                seconds=round(seconds + seconds_other, 2), ran_at=datetime.now().strftime('%H:%M:%S'))


class Handler(BaseHTTPRequestHandler):
    def send(self, body, mime='text/plain', status=200):
        self.send_response(status)
        self.send_header('Content-Type', mime + '; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.headers.get('Host') != f'{HOST}:{PORT}':
            return self.send_error(403)
        if self.path == '/health':
            return self.send(b'CT study local')
        if self.path == '/':
            return self.send((HERE / 'index.html').read_bytes(), 'text/html')
        if self.path == '/members':
            return self.send(json.dumps(members()).encode(), 'application/json')
        url = urlparse(self.path)
        if url.path == '/gallery':
            who = parse_qs(url.query).get('member', [''])[0]
            if who not in NAMES:
                return self.send_error(404)
            return self.send(json.dumps(gallery(who)).encode(), 'application/json')
        self.send_error(404)

    def do_POST(self):
        if (self.path != '/analyse' or self.headers.get('Origin') != URL or
                self.headers.get('Host') != f'{HOST}:{PORT}' or self.headers.get_content_type() != 'application/json'):
            return self.send_error(403)
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 140 * 1024 * 1024:
                return self.send_error(413)
            with lock:
                result = render(json.loads(self.rfile.read(length)))
            self.send(json.dumps(result).encode(), 'application/json')
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as e:
            self.send(str(e).encode(), status=400)
        except Exception:
            traceback.print_exc()
            self.send(b'Processing failed. Check the server log.', status=500)


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = sys.platform != 'win32'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run the local CT slice explorer.')
    parser.add_argument('--port', type=int, default=PORT)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Choose a port from 1 to 65535.')
    PORT = args.port
    URL = f'http://{HOST}:{PORT}'
    try:
        server = LocalServer((HOST, PORT), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        with urlopen(URL + '/health', timeout=2) as response:
            if response.read() != b'CT study local':
                raise
        print(f'Already running at {URL}. Restart the server to load code or model changes.')
        if not args.no_browser:
            webbrowser.open(URL)
    else:
        print(URL, flush=True)
        if not args.no_browser:
            webbrowser.open(URL)
        with server:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
