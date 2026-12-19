"""Shared evaluation helpers for the four notebooks.

Nothing here segments or enhances an image. These functions only score masks
against reference annotations, count lesions and run the statistical test, so
every member reports the same measurements in the same way.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import wilcoxon

SIZE_BINS = [(0, 100, 'under 100 px'), (100, 1000, '100-999 px'), (1000, np.inf, '1000 px and over')]


def dice_iou(pred, ref, empty=np.nan):
    """Return Dice and IoU. When both masks are empty, return `empty` for both.

    A false mask against an empty reference scores zero. The summary excludes
    all target-free slices from mean Dice and counts false masks separately.
    """
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    total = pred.sum() + ref.sum()
    if total == 0:
        return empty, empty
    inter = np.count_nonzero(pred & ref)
    return 2 * inter / total, inter / np.count_nonzero(pred | ref)


def slice_score(pred, ref):
    """Dice on one slice for selection: 1 if both masks are empty, else Dice."""
    return dice_iou(pred, ref, empty=1.0)[0]


def lesions(pred, ref):
    """Count reference lesions (connected components) and which ones are found.

    A lesion is found when any predicted pixel overlaps it. Returns the number
    of reference lesions, the number found, the sizes of missed lesions and the
    number of predicted blobs that touch no reference lesion.
    """
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    lab, n = ndi.label(ref, structure=np.ones((3, 3)))
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) if n else []
    hit = ndi.maximum(pred, lab, index=np.arange(1, n + 1)) if n else []
    missed = [int(s) for s, h in zip(sizes, hit) if not h]
    plab, pn = ndi.label(pred, structure=np.ones((3, 3)))
    false_blobs = 0
    for i in range(1, pn + 1):
        if not (ref & (plab == i)).any():
            false_blobs += 1
    return dict(reference_lesions=int(n), lesions_found=int(n - len(missed)),
                missed_sizes=missed, all_sizes=[int(s) for s in sizes],
                predicted_blobs=int(pn), false_blobs=false_blobs)


def size_bin(size):
    """Name the size group of a lesion in pixels."""
    for lo, hi, name in SIZE_BINS:
        if lo <= size < hi:
            return name


def lesion_totals(table):
    """Total reference and found lesions by size group from a lesion table."""
    rows = []
    for _, r in table.iterrows():
        missed = list(r.missed_sizes)
        for s in r.all_sizes:
            found = s not in missed
            if not found:
                missed.remove(s)
            rows.append([r.set, size_bin(s), found])
    frame = pd.DataFrame(rows, columns=['set', 'size', 'found'])
    if frame.empty:
        return frame
    return frame.groupby(['set', 'size']).found.agg(reference='size', found='sum').reset_index()


def compare_methods(scores, final, alternative):
    """Wilcoxon signed-rank test of per-slice Dice, final method vs one alternative.

    `scores` has one row per slice and one column per method. Slices where the
    two methods tie exactly are dropped by the test (zero_method='wilcox').
    """
    a, b = scores[final].to_numpy(float), scores[alternative].to_numpy(float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 6 or np.allclose(a, b):
        return dict(final=final, alternative=alternative, n=len(a), mean_final=np.mean(a) if len(a) else np.nan,
                    mean_alternative=np.mean(b) if len(b) else np.nan, statistic=np.nan, p_value=np.nan)
    stat, p = wilcoxon(a, b, zero_method='wilcox')
    return dict(final=final, alternative=alternative, n=len(a), mean_final=a.mean(),
                mean_alternative=b.mean(), statistic=float(stat), p_value=float(p))


def summarise(metrics, target):
    """Mean Dice and IoU per set on target-present slices, plus false-positive rate.

    `metrics` needs columns set, has_target, Dice, IoU and pred_pixels.
    """
    rows = []
    for name, part in metrics.groupby('set', sort=False):
        pos = part[part.has_target]
        neg = part[~part.has_target]
        rows.append(dict(set=name, images=len(part), with_target=len(pos),
                         Dice=pos.Dice.mean() if len(pos) else np.nan,
                         IoU=pos.IoU.mean() if len(pos) else np.nan,
                         target_free=len(neg),
                         false_positive_rate=(neg.pred_pixels > 0).mean() if len(neg) else np.nan))
    return pd.DataFrame(rows)
