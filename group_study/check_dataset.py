"""Check the rebuilt image set: 160 selected slices plus 40 extra test slices.

Run from the repository root:  python group_study/check_dataset.py
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ['charvi', 'sama', 'kritikaa', 'evangeline']


def load_manifests():
    """Return all four member manifests as one table with a member column."""
    parts = []
    for m in MEMBERS:
        part = pd.read_csv(ROOT / 'data' / f'{m}_50' / 'manifest.csv')
        part.insert(0, 'member', m)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def check():
    """Assert the counts, split, class balance and leakage rules for task 2."""
    df = load_manifests()
    assert len(df) == 200
    assert df.id.is_unique and df.group_id.notna().all()
    assert df.groupby('group_id').patient.nunique().max() == 1
    assert df.groupby('group_id').split.nunique().max() == 1
    assert (df.split != 'extra').sum() == 160 and (df.split == 'extra').sum() == 40
    for m, part in df.groupby('member'):
        counts = part.split.value_counts().to_dict()
        assert counts == {'train': 28, 'test': 12, 'extra': 10}, (m, counts)
        test = part[part.split == 'test']
        assert test.label.nunique() == 2, f'{m}: test rows need both classes'
        selected = set(part[part.split != 'extra'].patient)
        assert selected.isdisjoint(set(part[part.split == 'extra'].patient)), m
        pairs = part[part.split != 'extra'].groupby('group_id').size()
        assert len(pairs) == 20 and pairs.eq(2).all(), f'{m}: expected 20 slice pairs'
        assert part[part.split == 'extra'].group_id.nunique() == 1
    # Every PNG must exist and no two images may share identical pixels.
    hashes = {}
    for r in df.itertuples():
        folder = ROOT / 'data' / f'{r.member}_50' / r.split
        path = folder / 'images' / f'{r.id}.png'
        a = np.asarray(Image.open(path))
        assert a.shape == (512, 512) and a.dtype == np.uint8 and np.ptp(a) > 0, path
        h = hashlib.sha256(a.tobytes()).hexdigest()
        assert h == r.png_pixels_sha256, path
        assert h not in hashes, f'duplicate pixels: {path} and {hashes[h]}'
        hashes[h] = path
        liver = np.asarray(Image.open(folder / 'liver' / path.name))
        tumour = np.asarray(Image.open(folder / 'tumour' / path.name))
        for mask in (liver, tumour):
            assert mask.shape == a.shape and ((mask == 0) | (mask == 255)).all(), path
        assert (tumour <= liver).all(), f'{r.id}: tumour pixels outside liver'
        assert np.count_nonzero(liver) == r.liver_pixels, r.id
        assert np.count_nonzero(tumour) == r.tumour_pixels and int(tumour.any()) == r.label, r.id
    table = df.groupby(['member', 'split', 'label']).size().unstack(fill_value=0)
    print(table)
    print('Images:', len(df), '| unique pixel arrays:', len(hashes))
    return df


if __name__ == '__main__':
    check()
