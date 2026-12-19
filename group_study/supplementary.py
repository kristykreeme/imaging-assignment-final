"""Supplementary analyses for the report, run after the four notebooks and classify.py.

For each member this writes to <member>/results/:
- independent_enhancement.csv: every Phase 1 path ranked by PSNR and by CNR alone on the
  training slices, next to the best training Dice that path reaches in Phase 2.
- raw_vs_final.csv: Dice before and after morphological cleanup (and the rejection rule)
  on the training, test and extra slices, to show what cleanup alone does.
- single_slice.csv: Dice when every image is processed on its own, without the other
  slices of its scan, next to the Dice of the normal batch run.
- glcm_angle_tests.csv: per-angle GLCM means for slices with and without tumour, with a
  Mann-Whitney U test and a bootstrap 95% interval for the difference (training slices).
- dice_ci.csv: bootstrap 95% intervals for mean test and extra Dice.

The two pooled tables in group_study use the 160 Phase 3 training rows.

Run from the repository root:
    python group_study/supplementary.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from study_methods import charvi, evangeline, kritikaa, sama  # noqa: E402

MEMBERS = {'charvi': charvi, 'sama': sama, 'kritikaa': kritikaa, 'evangeline': evangeline}
TARGET = {'charvi': 'liver', 'sama': 'liver', 'kritikaa': 'tumour', 'evangeline': 'tumour'}
SEED = 42


def dice(pred, ref):
    """Dice of two boolean masks; None when the reference is empty."""
    if not ref.any():
        return None
    return 2 * (pred & ref).sum() / (pred.sum() + ref.sum())


def bootstrap(values, n=5000):
    """Mean and 95% percentile interval of the mean, resampling slices with replacement."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(SEED)
    means = rng.choice(v, (n, len(v))).mean(axis=1)
    return v.mean(), *np.percentile(means, [2.5, 97.5])


def independent_enhancement(member, res):
    """Rank Phase 1 paths by PSNR and CNR alone, then show the Dice each one reaches."""
    q = pd.read_csv(res / 'phase1_all_50.csv')
    q = q[(q.set == 'train') & (q.path != 'unenhanced')]
    quality = q.replace([np.inf, -np.inf], np.nan).groupby('path')[['PSNR', 'CNR']].mean()
    rank = pd.read_csv(res / 'development_ranking.csv')
    best = rank[rank.eligible].groupby('path').Dice.max().rename('best_train_Dice')
    table = quality.join(best, how='inner')
    table['PSNR_rank'] = table.PSNR.rank(ascending=False).astype(int)
    table['CNR_rank'] = table.CNR.rank(ascending=False).astype(int)
    table['Dice_rank'] = table.best_train_Dice.rank(ascending=False, method='min').astype(int)
    table = table.sort_values('Dice_rank')
    table.to_csv(res / 'independent_enhancement.csv')
    return table


def raw_vs_final(res):
    """Mean raw and final Dice per set, over slices that contain the target."""
    v = pd.read_csv(res / 'phase2_validation.csv')
    v = v[v.has_target]
    rows = []
    for name, g in list(v.groupby('set')) + [('all 50', v)]:
        rows.append(dict(set=name, n=len(g), raw_Dice=g.raw_Dice.mean(), final_Dice=g.Dice.mean(),
                         change=g.Dice.mean() - g.raw_Dice.mean()))
    table = pd.DataFrame(rows)
    table.to_csv(res / 'raw_vs_final.csv', index=False)
    return table


def single_slice(member, res):
    """Process every image on its own and compare with the batch run."""
    ops = MEMBERS[member]
    sel = json.loads((res / 'selection.json').read_text())
    manifest = pd.read_csv(ROOT / 'data' / f'{member}_50' / 'manifest.csv')
    batch = pd.read_csv(res / 'phase2_validation.csv').set_index('id')
    rows = []
    for r in manifest.itertuples():
        folder = ROOT / 'data' / f'{member}_50' / r.split
        image = np.asarray(Image.open(folder / 'images' / f'{r.id}.png').convert('L'))
        ref = np.asarray(Image.open(folder / TARGET[member] / f'{r.id}.png').convert('L')) > 0
        final = ops.pipeline({r.id: image}, sel)[r.id]['final']
        rows.append(dict(id=r.id, set=r.split, has_target=bool(ref.any()), alone_Dice=dice(final, ref),
                         batch_Dice=batch.loc[r.id, 'Dice'] if ref.any() else None,
                         alone_false_mask=bool(final.any() and not ref.any()),
                         batch_false_mask=bool(batch.loc[r.id, 'pred_pixels'] > 0 and not ref.any())))
    table = pd.DataFrame(rows)
    table.to_csv(res / 'single_slice.csv', index=False)
    return table


def angle_comparison(g):
    """Per-angle GLCM: class means, Mann-Whitney U p-value and a bootstrap interval for the difference."""
    rng = np.random.default_rng(SEED)
    rows = []
    for angle, part in g.groupby('angle'):
        for f in ['energy', 'contrast', 'homogeneity', 'correlation', 'entropy']:
            a, b = part[part.label == 0][f].to_numpy(), part[part.label == 1][f].to_numpy()
            diffs = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(2000)]
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            rows.append(dict(angle=angle, feature=f, no_tumour=a.mean(), tumour=b.mean(), difference=b.mean() - a.mean(),
                             ci_low=lo, ci_high=hi, p_value=mannwhitneyu(a, b).pvalue))
    return pd.DataFrame(rows)


def glcm_tests(res):
    """Each member's own comparison uses the 28 segmentation training slices."""
    angles = pd.read_csv(res / 'glcm_angles.csv')
    table = angle_comparison(angles[angles.split == 'train'])
    table.to_csv(res / 'glcm_angle_tests.csv', index=False)
    return table


def pooled_features():
    """Rebuild the report's feature and per-angle comparisons on classifier training data."""
    folder = ROOT / 'group_study'
    data = pd.read_csv(folder / 'combined_200.csv')
    train = data[data.phase3 == 'train']
    assert len(train) == 160
    rows = []
    for feature in charvi.FEATURES:  # all four notebooks use the same 16 columns
        a = train[train.label == 0][feature]
        b = train[train.label == 1][feature]
        scale = np.sqrt((a.var() + b.var()) / 2)
        d = (b.mean() - a.mean()) / scale if scale else np.nan
        rows.append(dict(feature=feature, no_tumour=a.mean(), tumour=b.mean(),
                         d=d, p_value=mannwhitneyu(a, b).pvalue))
    pd.DataFrame(rows).to_csv(folder / 'feature_tests_pooled.csv', index=False)

    ids = {f'p{r.patient}_s{r.slice:03d}' for r in train.itertuples()}
    angles = pd.concat([pd.read_csv(ROOT / m / 'results' / 'glcm_angles.csv') for m in MEMBERS])
    selected = angles[angles.id.isin(ids)]
    assert len(selected) == 160 * 4 and selected.id.nunique() == 160
    pooled = angle_comparison(selected)
    # Keep the existing column names used for the pooled report table.
    pooled = pooled.rename(columns={'feature': 'f', 'no_tumour': 'no', 'tumour': 'yes',
                                   'difference': 'diff', 'ci_low': 'lo', 'ci_high': 'hi', 'p_value': 'p'})
    pooled[['f', 'angle', 'no', 'yes', 'diff', 'lo', 'hi', 'p']].to_csv(
        folder / 'glcm_angle_tests_pooled.csv', index=False)


def dice_ci(res):
    """Bootstrap 95% intervals for mean Dice on the test and extra slices."""
    v = pd.read_csv(res / 'phase2_validation.csv')
    v = v[v.has_target]
    rows = []
    for name in ('test', 'extra'):
        d = v[v.set == name].Dice
        mean, lo, hi = bootstrap(d)
        rows.append(dict(set=name, n=len(d), Dice=mean, ci_low=lo, ci_high=hi))
    table = pd.DataFrame(rows)
    table.to_csv(res / 'dice_ci.csv', index=False)
    return table


def main():
    pooled_features()
    for member in MEMBERS:
        res = ROOT / member / 'results'
        print(f'\n== {member}')
        print(independent_enhancement(member, res).round(3).to_string())
        print(raw_vs_final(res).round(3).to_string(index=False))
        print(dice_ci(res).round(3).to_string(index=False))
        print(glcm_tests(res).round(3).to_string(index=False))
        s = single_slice(member, res)
        t = s[s.has_target]
        print('single slice: mean Dice alone', t.groupby('set').alone_Dice.mean().round(3).to_dict(),
              'batch', t.groupby('set').batch_Dice.mean().round(3).to_dict(),
              'false masks alone', int(s.alone_false_mask.sum()), 'batch', int(s.batch_false_mask.sum()))


if __name__ == '__main__':
    main()
