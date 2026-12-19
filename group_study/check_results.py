"""Audit the four executed notebooks and write group_study/summary.csv.

Checks: the image set, clean in-order notebook execution, training-only
selection, saved masks against the saved scores, rule 6 (different filters and
final methods), the shared feature files, the approved classifiers and the
absence of physical-unit processing. Run from the repository root after the
notebooks and classify.py:  python group_study/check_results.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'group_study'))
import check_dataset  # noqa: E402
import classify  # noqa: E402
import analysis  # noqa: E402
import export_methods  # noqa: E402

BOOKS = export_methods.BOOKS
# The brief allows bilateral or anisotropic diffusion against median or Gaussian; each member uses a different pair.
PAIRS = {'charvi': ('diffusion', 'Gaussian'), 'sama': ('bilateral', 'median'),
         'kritikaa': ('bilateral', 'Gaussian'), 'evangeline': ('diffusion', 'median')}
FAMILY = {'Seeded region growing': 'region growing', 'Marker-controlled watershed': 'watershed',
          'Distance-transform watershed': 'watershed'}
APPROVED = {
    'Dummy baseline': dict(strategy='most_frequent'),
    'Logistic Regression': dict(max_iter=2500, random_state=42),
    'K-Nearest Neighbours': dict(n_neighbors=7),
    'Support Vector Machine': dict(kernel='rbf', probability=True, decision_function_shape='ovr', random_state=42),
    'Decision Tree': dict(max_depth=8, random_state=42, class_weight='balanced'),
    'Random Forest': dict(n_estimators=250, random_state=42, class_weight='balanced'),
    'Extra Trees': dict(n_estimators=250, random_state=42, class_weight='balanced'),
    'Gaussian Naive Bayes': dict(),
    'HistGradientBoosting': dict(max_iter=150, learning_rate=0.08, random_state=42),
}


def mask(path):
    """Read a saved mask PNG as booleans."""
    return np.asarray(Image.open(path).convert('L')) > 0


def check_notebook(member):
    """The notebook ran top to bottom without errors, with execution counts in order."""
    nb = json.loads((ROOT / BOOKS[member]).read_text(encoding='utf-8'))
    counts = []
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        assert cell.get('execution_count'), f'{member}: a code cell was not executed'
        counts.append(cell['execution_count'])
        for out in cell.get('outputs', []):
            assert out['output_type'] != 'error', f"{member}: error output {out.get('ename')}"
        assert cell['source'] and ''.join(cell['source']).lstrip().startswith('#'), f'{member}: code cell without a step comment'
    # The last classification cell can be rerun after everyone exports their features.
    assert counts[:-1] == list(range(1, len(counts))) and counts[-1] >= len(counts), (
        f'{member}: execution counts out of order {counts}')
    module = ROOT / 'app' / 'study_methods' / f'{member}.py'
    assert module.read_text(encoding='utf-8') == export_methods.module_source(member), (
        f'{member}: run group_study/export_methods.py to update the app')


def check_selection(member, manifest):
    """The saved choice equals the best eligible path and strategy on training slices only."""
    res = ROOT / member / 'results'
    sel = json.loads((res / 'selection.json').read_text())
    trials = pd.read_csv(res / 'enhancement_segmentation_all.csv')
    train = set(manifest[manifest.split == 'train'].id)
    assert not trials.duplicated(['id', 'path', 'strategy']).any()
    assert set(trials.id) == set(manifest.id)
    assert trials.groupby(['path', 'strategy']).size().eq(50).all()
    dev = trials[trials.id.isin(train) & trials.has_target]
    ranked = dev.groupby(['path', 'strategy'])[['Dice', 'IoU']].mean().sort_values(['Dice', 'IoU'], ascending=False)
    saved = pd.read_csv(res / 'development_ranking.csv')
    # Rebuild the order from the trials before trusting the selected method.
    pd.testing.assert_frame_equal(saved[['path', 'strategy', 'Dice', 'IoU']], ranked.reset_index())
    eligible = saved[saved.eligible]
    assert (eligible.iloc[0].path, eligible.iloc[0].strategy) == (sel['path'], sel['strategy'])
    assert set(trials.path) >= {'unenhanced', 'HE', 'CLAHE'}
    effect = pd.read_csv(res / 'enhancement_effect.csv')
    assert set(effect.path) == {'unenhanced', sel['path']}
    return sel


def check_masks(member, manifest, target):
    """Recompute Dice and IoU from the saved final masks and compare with the notebook table."""
    res = ROOT / member / 'results'
    val = pd.read_csv(res / 'phase2_validation.csv').set_index('id')
    assert len(val) == 50 and val.index.is_unique
    for r in manifest.itertuples():
        pred = mask(res / 'masks' / f'{r.id}.png')
        ref = mask(ROOT / 'data' / f'{member}_50' / r.split / target / f'{r.id}.png')
        row = val.loc[r.id]
        assert row['set'] == r.split and row.has_target == ref.any(), r.id
        assert pred.sum() == row.pred_pixels and ref.sum() == row.ref_pixels, r.id
        raw = mask(res / 'raw_masks' / f'{r.id}.png')
        for prefix, prediction in [('', pred), ('raw_', raw)]:
            expected = analysis.dice_iou(prediction, ref)
            saved = [row[prefix + 'Dice'], row[prefix + 'IoU']]
            assert np.allclose(expected, saved, equal_nan=True), (r.id, prefix, expected, saved)
    summary = pd.read_csv(res / 'segmentation_summary.csv').set_index('set')
    selected = val[val['set'] != 'extra']
    all_sets = pd.concat([val, selected.assign(set='all 40 selected'), val.assign(set='all 50')])
    expected = analysis.summarise(all_sets, target).set_index('set')
    pd.testing.assert_frame_equal(summary.sort_index(), expected.sort_index())
    return summary


def check_features():
    """The combined file equals the member exports, shares the 16 columns and has the 80/20 split."""
    data = classify.load(ROOT)
    combined = pd.read_csv(ROOT / 'group_study' / 'combined_200.csv')
    assert len(combined) == 200 and not combined.isna().any().any()
    pd.testing.assert_frame_equal(combined, data)
    assert not any('HU' in c for c in classify.feature_columns(data))
    for m in BOOKS:
        own = combined[combined.member == m]
        manifest = pd.read_csv(ROOT / 'data' / f'{m}_50' / 'manifest.csv')
        manifest = manifest.rename(columns={'slice_zero_based': 'slice'}).assign(member=m)
        pd.testing.assert_frame_equal(own[classify.META].reset_index(drop=True), manifest[classify.META])
        assert own.phase3.value_counts().to_dict() == {'train': 40, 'test': 10}
        assert own.split.value_counts().to_dict() == {'train': 28, 'test': 12, 'extra': 10}
        test = own[own.phase3 == 'test']
        assert set(test.split) == {'test'} and test.label.nunique() == 2
        angles = pd.read_csv(ROOT / m / 'results' / 'glcm_angles.csv')
        assert set(angles.id) == set(manifest.id) and set(angles.angle) == {0, 45, 90, 135}
        assert len(angles) == 200 and not angles.duplicated(['id', 'angle']).any()


def check_classifiers():
    """Only the approved models, with exactly the approved settings."""
    assert set(classify.models) == set(APPROVED)
    for name, params in APPROVED.items():
        got = classify.models[name].get_params()
        for k, v in params.items():
            assert got[k] == v, (name, k, got[k], v)
    assert set(classify.MEMBER_MODEL.values()) <= set(APPROVED)
    source = (ROOT / 'group_study' / 'classify.py').read_text(encoding='utf-8')
    source += (ROOT / 'app' / 'study.py').read_text(encoding='utf-8')
    assert 'GridSearchCV' not in source and 'max_depth=1' not in source


def check_predictions(member):
    """Recount confusion matrices and check the member and group tables agree."""
    folder = ROOT / member / 'results'
    predictions = pd.read_csv(folder / 'classification_predictions.csv')
    scores = pd.read_csv(folder / 'classification.csv')
    summary = pd.read_csv(ROOT / 'group_study' / 'classification_summary.csv')
    own = summary[summary.member == member].drop(columns='member').reset_index(drop=True)
    pd.testing.assert_frame_equal(scores, own)
    assert len(scores) == 6 and set(scores.model) == {classify.MEMBER_MODEL[member], 'Dummy baseline'}
    for row in scores.itertuples():
        part = predictions[(predictions.model == row.model) & (predictions['set'] == row.set)]
        assert len(part) == row.n and not part.duplicated(['patient', 'slice']).any()
        for key, value in classify.scores(part.label, part.prediction).items():
            assert np.isclose(value, getattr(row, key)), (member, row.set, key)
    return scores


def check_no_physical_units():
    """No physical intensity-unit terms in the code, notebooks or documents of the active work."""
    pattern = re.compile(r'\bHU\b|Hounsfield|-1024')
    hits = []
    for folder, dirs, files in ROOT.walk():
        dirs[:] = [d for d in dirs if d not in ('.git', '.venv', '__pycache__', 'data', '.ipynb_checkpoints')]
        for name in files:
            path = folder / name
            if path.suffix in ('.py', '.ipynb', '.md', '.json', '.csv', '.html', '.txt', '.bat'):
                if path.name == 'check_results.py':
                    continue
                text = path.read_text(encoding='utf-8', errors='ignore')
                if path.suffix == '.ipynb':
                    # Scan code, markdown and text outputs, not embedded image data.
                    cells = json.loads(text)['cells']
                    parts = [''.join(c['source']) for c in cells]
                    for c in cells:
                        for o in c.get('outputs', []):
                            parts.append(''.join(o.get('text', '')) + ''.join(o.get('data', {}).get('text/plain', '')))
                    text = '\n'.join(parts)
                for line in text.splitlines():
                    if pattern.search(line):
                        hits.append(f'{path.relative_to(ROOT)}: {line.strip()[:100]}')
    assert not hits, 'physical-unit references:\n' + '\n'.join(hits[:20])


def main():
    """Run every check and write the group summary."""
    check_dataset.check()
    check_classifiers()
    check_features()
    check_no_physical_units()
    rows, finals = [], {}
    for member in BOOKS:
        manifest = pd.read_csv(ROOT / 'data' / f'{member}_50' / 'manifest.csv')
        check_notebook(member)
        sel = check_selection(member, manifest)
        target = sel['target']
        seg = check_masks(member, manifest, target)
        finals[member] = sel['strategy']
        cls = check_predictions(member)
        model = classify.MEMBER_MODEL[member]
        get = lambda name, s, col='accuracy': cls[(cls.model == name) & (cls.set.str.startswith(s))][col].iloc[0]
        lesions = ROOT / member / 'results' / 'lesion_detection.csv'
        found = ''
        if lesions.exists():
            t = pd.read_csv(lesions)
            found = '; '.join(f'{s} {int(g.lesions_found.sum())}/{int(g.reference_lesions.sum())}' for s, g in t.groupby('set'))
        rows.append(dict(member=member, target=target, enhancement=sel['path'], segmentation=sel['strategy'],
                         dice_train=seg.loc['train', 'Dice'], dice_test_12=seg.loc['test', 'Dice'],
                         iou_test_12=seg.loc['test', 'IoU'], dice_extra_10=seg.loc['extra', 'Dice'],
                         iou_extra_10=seg.loc['extra', 'IoU'], dice_all_50=seg.loc['all 50', 'Dice'],
                         false_positive_rate=seg.loc['all 50', 'false_positive_rate'], lesions_found=found,
                         meets_075=bool(seg.loc['test', 'Dice'] >= 0.75 and seg.loc['extra', 'Dice'] >= 0.75),
                         classifier=model,
                         cv_accuracy=get(model, 'grouped'), dummy_cv_accuracy=get('Dummy baseline', 'grouped'),
                         test40_accuracy=get(model, 'test, pooled'), dummy_test40_accuracy=get('Dummy baseline', 'test, pooled'),
                         own10_accuracy=get(model, f'test, {member}'), dummy_own10_accuracy=get('Dummy baseline', f'test, {member}')))
    # Rule 6: different filter pairs and different final methods.
    assert len(set(PAIRS.values())) == 4
    for m, (e, o) in PAIRS.items():
        assert json.loads((ROOT / m / 'results' / 'selection.json').read_text())['edge_params'] is not None
        assert f"EDGE, OTHER = '{e}', '{o}'" in ''.join(json.loads((ROOT / BOOKS[m]).read_text(encoding='utf-8'))['cells'][6]['source'])
    # Check the two tumour pipelines' liver steps.
    text = (ROOT / BOOKS['kritikaa']).read_text(encoding='utf-8')
    assert 'def liver_context' not in text and 'def liver_compare' not in text and 'def propagate' not in text
    assert 'k-means' in text
    assert "LIVER_STEP_NAME = 'marker-controlled watershed'" in (ROOT / BOOKS['evangeline']).read_text(encoding='utf-8')
    families = [FAMILY.get(s, s) for s in finals.values()]
    assert len(set(families)) == 4, f'final methods repeat: {finals}'
    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT / 'group_study' / 'summary.csv', index=False)
    with pd.option_context('display.width', 220, 'display.max_columns', 30):
        print(summary.round(3).to_string(index=False))
    beaten = summary.test40_accuracy > summary.dummy_test40_accuracy
    print('All checks passed.', 'Every model beats the Dummy baseline on the 40 test rows.' if beaten.all()
          else 'Does not beat the Dummy on the 40 test rows: ' + ', '.join(summary.member[~beaten]))


if __name__ == '__main__':
    main()
