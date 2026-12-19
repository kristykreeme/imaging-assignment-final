"""Checks for the browser prototype. Run: .venv/bin/python -B tests/test_study_app.py"""
import base64
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
import app  # noqa: E402
import study  # noqa: E402

MEMBERS = ['charvi', 'sama', 'kritikaa', 'evangeline']


def encode(a, mode='L'):
    """PNG bytes of an array in the given mode."""
    buf = io.BytesIO()
    Image.fromarray(a).convert(mode).save(buf, format='PNG')
    return buf.getvalue()


def extra_files(member, n=None):
    """The member's extra test PNGs as upload dictionaries."""
    folder = ROOT / 'data' / f'{member}_50' / 'extra' / 'images'
    paths = sorted(folder.glob('*.png'))[:n]
    return [dict(name=p.name, data=base64.b64encode(p.read_bytes()).decode()) for p in paths]


class UploadTests(unittest.TestCase):
    def test_accepts_8bit_grayscale(self):
        a = (np.arange(512 * 512) % 256).reshape(512, 512).astype('uint8')
        self.assertTrue(np.array_equal(study.png(encode(a)), a))

    def test_rejects_16bit_wrong_size_colour_and_non_png(self):
        a16 = (np.arange(512 * 512) % 65535).reshape(512, 512).astype('uint16')
        buf = io.BytesIO()
        Image.fromarray(a16).save(buf, format='PNG')
        with self.assertRaises(ValueError):
            study.png(buf.getvalue())
        with self.assertRaises(ValueError):
            study.png(encode(np.zeros((256, 256), 'uint8') + np.eye(256, dtype='uint8')))
        rgb = np.zeros((512, 512, 3), 'uint8')
        rgb[..., 0] = 200
        rgb[0, 0] = 1
        with self.assertRaises(ValueError):
            study.png(encode(rgb, 'RGB'))
        with self.assertRaises(ValueError):
            study.png(b'GIF89a' + b'\0' * 100)

    def test_rejects_damaged_transparent_and_mask_images(self):
        image = np.arange(512 * 512, dtype='uint8').reshape(512, 512)
        mask = np.zeros_like(image)
        mask[100:150, 100:150] = 255
        transparent = io.BytesIO()
        Image.fromarray(image).save(transparent, format='PNG', transparency=100)
        for raw in [encode(image)[:80], transparent.getvalue(), encode(mask), encode(np.zeros_like(mask))]:
            with self.assertRaises(ValueError):
                study.png(raw)
        self.assertTrue(np.array_equal(study.png(encode(mask), mask=True), mask > 0))

    def test_rejects_invalid_batches_before_processing(self):
        item = extra_files('sama', 1)[0]
        for files in [[], [item] * 51, [item, item], [None], [dict(name='bad.png', data='!')]]:
            with self.assertRaises(ValueError):
                app.render(dict(member='sama', files=files))


class ContourTests(unittest.TestCase):
    def test_bands_are_thick_and_both_visible_where_they_overlap(self):
        a = np.full((512, 512), 100, 'uint8')
        m = np.zeros((512, 512), bool)
        m[200:300, 200:300] = True
        rgb = study.contours(a, m, m)
        red = np.all(rgb == (255, 0, 0), axis=2)
        green = np.all(rgb == (0, 255, 0), axis=2)
        # Along the middle row the red band is 3 px wide inside and green is 4 px wide outside.
        row = 250
        self.assertEqual(int(red[row, 195:205].sum()), 3)
        self.assertEqual(int(green[row, 190:200].sum()), 4)
        self.assertFalse((red & ~m).any())
        self.assertFalse((green & m).any())

    def test_small_tumour_is_not_hidden(self):
        a = np.full((512, 512), 100, 'uint8')
        small = np.zeros((512, 512), bool)
        small[250:254, 250:254] = True
        rgb = study.contours(a, small, small)
        red = np.all(rgb == (255, 0, 0), axis=2)
        self.assertTrue(red[small].all())


class PipelineTests(unittest.TestCase):
    def test_live_run_matches_the_notebook_masks(self):
        # Mix all three sets in one request. Context must stay inside each group.
        for member in MEMBERS:
            m = app.model(member)
            images = dict(app.sample(member, item) for item in app.gallery(member))
            rows, _ = m.run(images)
            self.assertEqual(len(rows), 50)
            folder = ROOT / member / 'results'
            features = pd.read_csv(folder / f'{member}_features_50.csv').set_index('id')
            predictions = pd.read_csv(folder / 'classification_predictions.csv')
            own = predictions[(predictions.model == m.name) & (predictions.set == f'test, {member} (10)')]
            held_out = {f'p{r.patient}_s{r.slice:03d}': r.prediction for r in own.itertuples()}
            self.assertEqual(len(held_out), 10)
            for row in rows:
                key = Path(row['name']).stem
                saved = np.asarray(Image.open(folder / 'masks' / row['name'])) > 0
                np.testing.assert_array_equal(row['stages']['final'], saved, err_msg=key)
                expected = features.loc[key, m.features].to_numpy(float)
                np.testing.assert_allclose(list(row['features'].values()), expected, atol=1e-10, err_msg=key)
                if key in held_out:
                    self.assertEqual(row['prediction'], held_out[key], key)

    def test_unrecognised_names_never_join_unrelated_scans(self):
        keys = ['p1_s010.png', 'photo.png', 'p2_s011.png', 'p1_s011.png', 'p1_s024.png']
        for member in ['charvi', 'sama', 'evangeline']:
            groups = study.METHODS[member].blocks(keys)
            self.assertCountEqual(groups, [['photo.png'], ['p1_s010.png', 'p1_s011.png'],
                                           ['p2_s011.png'], ['p1_s024.png']])

    def test_reference_matches_pixels_even_if_the_name_changes(self):
        _, image = app.decode(extra_files('sama', 1)[0])
        self.assertIsNotNone(study.lookup(image, 'liver'))
        changed = image.copy()
        changed[0, 0] ^= 1
        self.assertIsNone(study.lookup(changed, 'liver'))

    def test_confidence_belongs_to_the_predicted_label(self):
        model = app.model('sama')
        name, image = app.decode(extra_files('sama', 1)[0])
        # SVM's decision and probability estimate may fall on opposite sides of 0.5.
        with patch.object(model.classifier, 'predict', return_value=np.array([1])), \
             patch.object(model.classifier, 'predict_proba', return_value=np.array([[0.55, 0.45]])):
            rows, _ = model.run({name: image})
        self.assertEqual(rows[0]['confidence'], 0.45)

    def test_empty_roi_and_empty_reference(self):
        image = np.full((32, 32), 120, dtype='uint8')
        empty = np.zeros_like(image, bool)
        for ops in study.METHODS.values():
            features, angles = ops.extract(image, image, empty, empty)
            self.assertEqual(features, [0] * 16)
            self.assertFalse(angles.any())
        self.assertEqual(study.scores(~empty, empty), (None, None))
        self.assertIsNone(study.batch_metrics([]))
        negative = study.batch_metrics([(0, 0), (0, 1)])
        self.assertEqual(negative['recall'], 'not defined: one class')
        self.assertEqual(negative['specificity'], 0.5)

    def test_dark_spots_must_have_at_least_ten_pixels(self):
        image = np.full((64, 64), 180, dtype='uint8')
        image[16, 16] = 150
        image[36:44, 36:44] = 80
        for member in ['charvi', 'sama']:
            spots = study.METHODS[member].dark_candidates(image, np.ones_like(image, bool))
            self.assertFalse(spots[16, 16])
            self.assertTrue(spots[40, 40])

    def test_app_never_reads_saved_masks_or_predictions(self):
        source = (ROOT / 'app' / 'study.py').read_text(encoding='utf-8') + (ROOT / 'app' / 'app.py').read_text(encoding='utf-8')
        for forbidden in ["'masks'", 'classification_predictions', 'phase2_validation']:
            self.assertNotIn(forbidden, source)

    def test_three_steps_with_algorithm_metrics_and_no_he_image(self):
        for member in MEMBERS:
            result = app.render(dict(member=member, files=extra_files(member, 2)))
            row = result['rows'][0]
            step1, step2, step3 = row['phases']
            self.assertEqual(len(step1['panels']), 3)
            self.assertEqual(len(step2['panels']), 4)
            self.assertIn('percentile stretch', step1['algorithm'])
            sel = json.loads((ROOT / member / 'results' / 'selection.json').read_text(encoding='utf-8'))
            self.assertIn(study.strategy_name(sel['strategy']), step2['algorithm'])
            if sel['path'] == 'HE':
                self.assertIsNone(step1['panels'][2]['image'])
            labels = [m[0] for m in step2['metrics']]
            self.assertIn('Dice', labels)
            self.assertIn('IoU', labels)
            self.assertIn(step3['prediction'], ('Tumour', 'No tumour'))
            self.assertTrue(0 <= step3['confidence'] <= 1.0)
            self.assertEqual(len(step3['features']), 6)
            self.assertNotIn('equaliz', json.dumps(row['phases']).lower())

    def test_gallery_lists_only_input_images_and_samples_run_live(self):
        items = app.gallery('kritikaa')
        self.assertEqual(len(items), 50)
        self.assertEqual({x['set'] for x in items}, {'train', 'test', 'extra'})
        result = app.render(dict(member='kritikaa', samples=[{'set': 'test', 'id': 'p22_s133'}]))
        row = result['rows'][0]
        self.assertEqual(row['name'], 'p22_s133.png')
        self.assertIsNotNone(row['dice'])
        self.assertEqual(set(row['timing']), {'enhancement', 'segmentation', 'classification'})
        self.assertTrue(all(v > 0 for v in row['timing'].values()))
        for bad in ({'set': 'test', 'id': '../tumour/p22_s133'}, {'set': 'tumour', 'id': 'p22_s133'}):
            with self.assertRaises(ValueError):
                app.render(dict(member='kritikaa', samples=[bad]))

    def test_member_summaries_name_each_final_method(self):
        summary = app.members()
        self.assertEqual(set(summary), set(MEMBERS))
        self.assertIn('k-means', summary['kritikaa']['summary'])
        self.assertIn('watershed', summary['evangeline']['summary'])

    def test_each_organ_and_all_organs_view_with_classification_metrics(self):
        result = app.render(dict(member='kritikaa', files=extra_files('kritikaa', 3)))
        views = result['rows'][0]['views']
        self.assertEqual(set(views), {'liver', 'tumour', 'all'})
        self.assertEqual(views['liver']['member'], 'Samaa')
        self.assertEqual(views['tumour']['member'], 'Kritikaa')
        self.assertIsNotNone(views['liver']['dice'])
        c = result['classification']
        self.assertEqual(c['n'], 3)
        self.assertEqual(c['specificity'], 'not defined: one class')
        self.assertTrue(0 <= c['accuracy'] <= 1)
        self.assertEqual(set(result['study_test']), {'accuracy', 'recall', 'specificity', 'F1'})

    def test_pipeline_text_names_every_step_with_parameters(self):
        for member in MEMBERS:
            text = app.model(member).pipeline_text
            self.assertIn('percentile stretch', text)
            self.assertIn('→', text)
            sel = json.loads((ROOT / member / 'results' / 'selection.json').read_text(encoding='utf-8'))
            self.assertIn(study.strategy_name(sel['strategy']), text)
            if 'HE' in sel['path'].split('+'):
                self.assertIn('HE (not shown)', text)


if __name__ == '__main__':
    unittest.main(verbosity=1)
