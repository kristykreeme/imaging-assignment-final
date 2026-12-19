"""Write <member>/results/failure_analysis.md for every member below 0.75 Dice.

A member is included when mean Dice on the 12 test slices or on the 10 extra
slices (slices containing the target) is below 0.75. Every number comes from
the member's saved notebook outputs and the reference masks; reference masks
are used here only to explain failures.
Run from the repository root after the notebooks:  python group_study/failure_report.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = {'charvi': 'Charvi', 'sama': 'Samaa', 'kritikaa': 'Kritikaa', 'evangeline': 'Evangeline'}
THRESHOLD = 0.75


def load(path):
    """Read a PNG as an array."""
    return np.asarray(Image.open(path).convert('L'))


def measure(member, key, split, target):
    """Per-slice measurements that explain a failure."""
    data = ROOT / 'data' / f'{member}_50' / split
    res = ROOT / member / 'results'
    ref = load(data / target / f'{key}.png') > 0
    liver = load(data / 'liver' / f'{key}.png') > 0
    enhanced = load(res / 'enhanced' / f'{key}.png').astype(float)
    pred = load(res / 'masks' / f'{key}.png') > 0
    raw = load(res / 'raw_masks' / f'{key}.png') > 0
    search = load(res / 'search' / f'{key}.png') > 0
    if target == 'tumour':
        rest = enhanced[liver & ~ref]
        spread = 1.4826 * np.median(abs(rest - np.median(rest))) + 1 if rest.size else np.nan
        contrast = (np.median(rest) - enhanced[ref].mean()) if rest.size else np.nan
    else:
        contrast, spread = np.nan, np.nan
    inter = (pred & ref).sum()
    return dict(id=key, set=split, target_pixels=int(ref.sum()),
                grey_difference=float(contrast), difference_in_spreads=float(contrast / spread),
                inside_search=float((search & ref).sum() / ref.sum()),
                raw_overlap=float((raw & ref).sum() / ref.sum()),
                predicted_pixels=int(pred.sum()), leaked_pixels=int((pred & ~ref).sum()),
                Dice=float(2 * inter / (pred.sum() + ref.sum())))


def observation(r):
    """Report visible differences without guessing why a mask failed."""
    if r.inside_search < 0.5:
        return 'Over half the target falls outside the search area'
    if not r.predicted_pixels:
        if r.raw_overlap:
            return 'The raw mask overlapped the target but cleanup left no prediction'
        return 'No raw overlap or final prediction'
    if r.Dice == 0:
        return 'The final mask missed the target entirely'
    if r.leaked_pixels > r.target_pixels:
        return 'More pixels outside the target than in the reference'
    return 'Partial overlap' if r.Dice < 1 else 'Exact match'


def methods_table(member):
    """Best mean Dice per strategy on each set, at the enhancement path of the final method."""
    trials = pd.read_csv(ROOT / member / 'results' / 'enhancement_segmentation_all.csv')
    sel = json.loads((ROOT / member / 'results' / 'selection.json').read_text())
    pos = trials[trials.has_target]
    t = pos.groupby(['strategy', 'path', 'set']).Dice.mean().unstack('set')[['train', 'test', 'extra']]
    best_path = t.reset_index().sort_values('train', ascending=False).groupby('strategy').head(1)
    final_path = t.xs(sel['path'], level='path').reset_index().assign(path=sel['path'])
    return best_path, final_path, sel


def write(member):
    """Build the markdown report for one member and return the summary row."""
    res = ROOT / member / 'results'
    summary = pd.read_csv(res / 'segmentation_summary.csv').set_index('set')
    test, extra = summary.loc['test', 'Dice'], summary.loc['extra', 'Dice']
    if test >= THRESHOLD and extra >= THRESHOLD:
        return None
    sel = json.loads((res / 'selection.json').read_text())
    target = sel['target']
    metrics = pd.read_csv(res / 'phase2_validation.csv')
    pos = metrics[metrics.has_target]
    rows = [measure(member, r.id, r.set, target) for r in pos.itertuples()]
    m = pd.DataFrame(rows)
    m['observation'] = [observation(r) for r in m.itertuples()]
    m.to_csv(res / 'failure_measurements.csv', index=False)
    worst = m[m.set != 'train'].nsmallest(6, 'Dice')
    best_path, final_path, _ = methods_table(member)
    lesions = pd.read_csv(res / 'lesion_detection.csv') if (res / 'lesion_detection.csv').exists() else None
    by_set = m.groupby('set')[['target_pixels', 'difference_in_spreads', 'inside_search', 'Dice']].mean()

    lines = [f'# {MEMBERS[member]} | {target.capitalize()} segmentation', '',
             f"Mean Dice was {test:.3f} on the {int(summary.loc['test', 'with_target'])} target-positive "
             f"test slices and {extra:.3f} on the {int(summary.loc['extra', 'with_target'])} target-positive "
             f"extra slices. The target was 0.75 on each set. Only the 28 training slices guided selection. "
             "Per-slice measurements are in `failure_measurements.csv`.", '',
             '## Methods tried', '',
             'The table shows the enhancement with the highest training Dice for each strategy before cleanup.', '',
             '| Strategy | Enhancement | Train Dice | Test Dice | Extra Dice |', '|---|---|---|---|---|']
    for r in best_path.itertuples():
        lines.append(f'| {r.strategy} | {r.path} | {r.train:.3f} | {r.test:.3f} | {r.extra:.3f} |')
    lines += ['', f"With the selected enhancement ({sel['path']}), the raw scores were", '',
              '| Strategy | Train Dice | Test Dice | Extra Dice |', '|---|---|---|---|']
    for r in final_path.itertuples():
        mark = ' (selected)' if r.strategy == sel['strategy'] else ''
        lines.append(f'| {r.strategy}{mark} | {r.train:.3f} | {r.test:.3f} | {r.extra:.3f} |')
    lines += ['', f"After cleanup and filtering, the final masks scored {summary.loc['train', 'Dice']:.3f} "
              f"(train), {test:.3f} (test) and {extra:.3f} (extra). See `selection.json` for the thresholds "
              "and `enhancement_effect.csv` for the comparison with unenhanced slices.", '',
              '## Lowest Dice on test and extra slices', '',
              '| Slice | Set | Reference px | Inside search area | Predicted px | Outside reference px | Dice | Observation |',
              '|---|---|---|---|---|---|---|---|']
    for r in worst.itertuples():
        lines.append(f'| {r.id} | {r.set} | {r.target_pixels} | {r.inside_search:.1%} | '
                     f'{r.predicted_pixels} | {r.leaked_pixels} | {r.Dice:.3f} | {r.observation} |')
    lines += ['', '## What limits the result', '']
    for name in ['train', 'test', 'extra']:
        part = m[m.set == name]
        avg = by_set.loc[name]
        lines.append(f"- On {name} slices, the target averaged {avg.target_pixels:.0f} pixels. "
                     f"The search area covered {avg.inside_search:.1%} of the target on average. "
                     f"The final mask missed the entire target on {int((part.Dice == 0).sum())} of {len(part)} slices.")
    if lesions is not None:
        lines += ['', 'The lesion count treats any overlap as a detection. A mask can touch a lesion '
                  'and still score poorly on Dice if it also includes many surrounding pixels.', '',
                  '| Set | Lesions found | Reference lesions | Mean darkness relative to liver (robust spreads) |',
                  '|---|---|---|---|']
        for name, part in lesions.groupby('set'):
            lines.append(f"| {name} | {part.lesions_found.sum()} | {part.reference_lesions.sum()} | "
                         f"{by_set.loc[name, 'difference_in_spreads']:.2f} |")
    lines += ['', 'Each set comes from a single patient. More patients are needed to test how well '
              'these settings transfer. Tuning on the extra slices would compromise that comparison.']
    (res / 'failure_analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return dict(member=member, test=test, extra=extra)


if __name__ == '__main__':
    for member in MEMBERS:
        print(member, write(member))
