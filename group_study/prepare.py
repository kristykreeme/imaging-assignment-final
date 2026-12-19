"""Build every member's 50 grayscale PNGs from LiTS NIfTI files.

Each member has two image sets:

* 40 selected slices from one patient (Charvi 1, Samaa 0, Kritikaa 22,
  Evangeline 29). The slices, labels, 28/12 split and slice-pair group_id come
  from data/image_dataset/manifest.csv, which keeps main's selection protocol.
  They are written to data/<member>_50/train and data/<member>_50/test.
* 10 extra test slices from a different patient (Charvi 6, Samaa 10,
  Kritikaa 8, Evangeline 5) in data/<member>_50/extra. These are the evan
  branch's original test PNGs. They are kept byte for byte and only checked.

Intensity handling: the stored pixel values are read without any calibration
slope or intercept. Each slice is linearly mapped
from its own minimum to its own maximum onto 0-255. No physical unit is used.

Mask convention: the liver PNG is 255 where the LiTS label is 1 or 2, so the
liver mask includes tumour. The tumour PNG is 255 where the label is 2.

Run from the repository root:  python group_study/prepare.py
"""
import csv
import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SELECTION = ROOT / 'data' / 'image_dataset' / 'manifest.csv'
MEMBERS = ['charvi', 'sama', 'kritikaa', 'evangeline']
EXTRA_PATIENT = {'charvi': 6, 'sama': 10, 'kritikaa': 8, 'evangeline': 5}
COLUMNS = ['id', 'patient', 'slice_zero_based', 'split', 'group_id', 'label',
           'tumour_pixels', 'liver_pixels', 'png_pixels_sha256']


def volume_path(n, kind):
    """Return the local NIfTI file for case n ('volume' or 'segmentation')."""
    for suffix in ('.nii.gz', '.nii'):
        path = ROOT / 'data' / 'raw_volumes' / f'{kind}-{n}{suffix}'
        if path.exists():
            return path
    raise FileNotFoundError(f'Place {kind}-{n}.nii.gz in data/raw_volumes')


def read_nifti(path):
    """Read a single-file NIfTI-1 volume as stored values, shape (z, y, x).

    Only the header fields needed for the array are parsed. The scaling
    slope and intercept are deliberately ignored.
    """
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as f:
        raw = f.read()
    h = raw[:352]
    assert h[344:347] == b'n+1' and struct.unpack_from('<f', h, 108)[0] == 352
    dim = struct.unpack_from('<3h', h, 42)
    assert dim[:2] == (512, 512)
    code = struct.unpack_from('<h', h, 70)[0]
    dtype = np.dtype({2: 'u1', 4: '<i2', 8: '<i4', 16: '<f4', 64: '<f8', 512: '<u2'}[code])
    data = np.frombuffer(raw[352:352 + dim[0] * dim[1] * dim[2] * dtype.itemsize], dtype=dtype)
    # NIfTI stores x fastest, so C order gives (z, y, x). Flipping y gives the
    # project's display orientation (same as numpy.rot90 on an (x, y) slice).
    return data.reshape(dim[2], 512, 512)[:, ::-1, :]


def to_gray(stored):
    """Map one slice from its own min-max range to 8-bit grey levels."""
    a = stored.astype(float)
    assert np.ptp(a) > 0
    return np.rint(255 * (a - a.min()) / np.ptp(a)).astype('uint8')


def write_pngs(folder, name, gray, labels):
    """Save the image, liver mask (labels 1 and 2) and tumour mask (label 2)."""
    for kind, a in [('images', gray), ('liver', (labels >= 1) * 255), ('tumour', (labels == 2) * 255)]:
        dest = folder / kind
        dest.mkdir(parents=True, exist_ok=True)
        Image.fromarray(a.astype('uint8')).save(dest / f'{name}.png')


def read_png(path):
    """Load a PNG as a uint8 array."""
    return np.asarray(Image.open(path).convert('L'))


def selection_rows(member):
    """Return main's 40 selected slices for one member."""
    with SELECTION.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['member'] == member]
    assert len(rows) == 40
    return rows


def prepare_selected(member):
    """Build the 40 selected slices for one member and return manifest rows."""
    rows = selection_rows(member)
    patient, = {int(r['patient']) for r in rows}
    ct = read_nifti(volume_path(patient, 'volume'))
    seg = read_nifti(volume_path(patient, 'segmentation'))
    assert ct.shape == seg.shape
    out = []
    for r in rows:
        z = int(r['slice'])
        labels = seg[z]
        assert np.isin(labels, [0, 1, 2]).all()
        tumour = int((labels == 2).sum())
        assert int(r['label']) == int(tumour > 0)
        gray = to_gray(ct[z])
        name = f'p{patient}_s{z:03d}'
        write_pngs(ROOT / 'data' / f'{member}_50' / r['split'], name, gray, labels)
        out.append([name, patient, z, r['split'], r['group_id'], int(r['label']), tumour,
                    int((labels > 0).sum()), hashlib.sha256(gray.tobytes()).hexdigest()])
    return out


def extra_rows(member):
    """Describe the 10 unchanged extra test slices from their PNG files."""
    folder = ROOT / 'data' / f'{member}_50' / 'extra'
    out = []
    for path in sorted((folder / 'images').glob('*.png')):
        name = path.stem
        patient, z = int(name[1:name.index('_')]), int(name.split('_s')[1])
        assert patient == EXTRA_PATIENT[member]
        gray = read_png(path)
        liver = read_png(folder / 'liver' / path.name) > 0
        tumour = int((read_png(folder / 'tumour' / path.name) > 0).sum())
        out.append([name, patient, z, 'extra', f'{member}_extra', int(tumour > 0), tumour,
                    int(liver.sum()), hashlib.sha256(gray.tobytes()).hexdigest()])
    assert len(out) == 10
    return out


def prepare(member):
    """Write data/<member>_50/manifest.csv after building the 40 slices."""
    rows = prepare_selected(member) + extra_rows(member)
    assert len(rows) == 50 and len({r[-1] for r in rows}) == 50
    with (ROOT / 'data' / f'{member}_50' / 'manifest.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    counts = {s: sum(r[3] == s for r in rows) for s in ('train', 'test', 'extra')}
    print(member, counts)


if __name__ == '__main__':
    for m in MEMBERS:
        prepare(m)
