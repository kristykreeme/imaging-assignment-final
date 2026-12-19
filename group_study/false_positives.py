"""False-positive check for the two tumour pipelines on tumour-free liver slices.

Every slice in the dataset that contains liver but no tumour is processed by
Kritikaa's and Evangeline's final pipelines (the exported notebook code), in two
ways: in its original group and alone (a one-slice upload). Only after running
the pipeline do we select tumour-free slices for scoring. The table reports the share of slices
with any predicted tumour and the mean number of predicted blobs per slice.
Run from the repository root:  python group_study/false_positives.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
from study_methods import evangeline, kritikaa  # noqa: E402

MEMBERS = ['charvi', 'sama', 'kritikaa', 'evangeline']


def read(member, split, kind, key):
    """Load one PNG from the dataset."""
    return np.asarray(Image.open(ROOT / 'data' / f'{member}_50' / split / kind / f'{key}.png').convert('L'))


def scan_groups():
    """Supply the same neighbours as the notebooks, including positive slices."""
    for member in MEMBERS:
        manifest = pd.read_csv(ROOT / 'data' / f'{member}_50' / 'manifest.csv')
        for _, group in manifest.groupby('group_id', sort=False):
            split = group.split.iloc[0]
            images = {k: read(member, split, 'images', k) for k in group.id}
            yield member, split, images, group


def run():
    """Process every tumour-free liver slice with both tumour pipelines."""
    rows = []
    for owner, ops in [('kritikaa', kritikaa), ('evangeline', evangeline)]:
        sel = json.loads((ROOT / owner / 'results' / 'selection.json').read_text())
        for source, split, images, group in scan_groups():
            context = ops.pipeline(images, sel)
            negatives = group[(group.label == 0) & (group.liver_pixels > 0)]
            for k in negatives.id:
                alone = ops.pipeline({k: images[k]}, sel)[k]['final']
                for mode, mask in [('scan context', context[k]['final']), ('single slice', alone)]:
                    rows.append(dict(pipeline=owner, source=source, split=split, id=k, mode=mode,
                                     used_for_tuning=(source == owner and split == 'train'),
                                     predicted=bool(mask.any()), blobs=int(ndi.label(mask, np.ones((3, 3)))[1]),
                                     pixels=int(mask.sum())))
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / 'group_study' / 'false_positives.csv', index=False)
    summary = (table.groupby(['pipeline', 'mode', 'used_for_tuning'])
               .agg(slices=('id', 'size'), share_with_tumour=('predicted', 'mean'), blobs_per_slice=('blobs', 'mean'))
               .reset_index())
    summary.to_csv(ROOT / 'group_study' / 'false_positives_summary.csv', index=False)
    print(summary.round(3).to_string(index=False))
    return summary


if __name__ == '__main__':
    run()
