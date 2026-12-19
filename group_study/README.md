# Four individual LiTS studies

Each member runs a complete classical pipeline in their own notebook. Liver members segment the liver; tumour members segment tumour inside their own liver estimate. Every image is normalized from its own grey levels; no physical intensity unit or fixed attenuation threshold is used.

| Member | Target | Notebook | Edge-preserving filter vs comparison | Frequency filter | Segmentation strategies compared | Classifier |
| --- | --- | --- | --- | --- | --- | --- |
| Charvi | Liver | [Charvi.ipynb](../charvi/Charvi.ipynb) | Anisotropic diffusion vs Gaussian | Homomorphic | Adaptive mean, seeded region growing | K-Nearest Neighbours |
| Samaa | Liver | [Samaa.ipynb](../sama/Samaa.ipynb) | Bilateral vs median | Butterworth low-pass | Multi-Otsu, marker-controlled watershed | Support Vector Machine |
| Kritikaa | Tumour | [Kritikaa.ipynb](../kritikaa/Kritikaa.ipynb) | Bilateral (up to 3 passes) vs Gaussian | Butterworth low-pass | k-means liver step; Niblack, seeded region growing, geodesic active contour | Random Forest |
| Evangeline | Tumour | [Evangeline.ipynb](../evangeline/Evangeline.ipynb) | Anisotropic diffusion vs median | Homomorphic | Group watershed liver step; Sauvola, distance-transform watershed, Chan-Vese | Decision Tree |

## Images

The repository includes [50 slices and their reference masks](../data/README.md) per member in `data/<member>_50`. Samaa's folder is `data/sama_50`.

- `train/` (28) and `test/` (12): 40 slices of one patient (Charvi 1, Samaa 0, Kritikaa 22, Evangeline 29), selected and split by slice pair (`group_id`) with main's protocol in `data/image_dataset/`. The label is 1 when the slice contains any tumour.
- `extra/` holds 10 slices of a different patient (Charvi 6, Samaa 10, Kritikaa 8, Evangeline 5). These are held out for segmentation and used for training the classifier.

`python group_study/prepare.py` rebuilds the 160 selected PNGs from `data/raw_volumes` by mapping each slice's stored values from its own minimum to maximum. The extra PNGs are checked, not rebuilt. `python group_study/check_dataset.py` checks the counts, split, classes and that no two images share pixels.

## Run order

Run from the repository root with the notebook environment (`evangeline/.venv`).

1. **Personal exports.** Run the notebooks in this order with Restart & Run All: Charvi, Samaa, Kritikaa, Evangeline. The tumour notebooks read the liver members' final methods so that no two final methods repeat (rule 6). Each notebook writes `results/<member>_features_50.csv` and `results/glcm_angles.csv`.
2. **Classification.** `python group_study/classify.py` merges the exports into [combined_200.csv](combined_200.csv), assigns the 80/20 Phase 3 split (40 training and 10 test slices per member, column `phase3`) and evaluates every member. Rerun the last cell of each notebook (or Restart & Run All again) to show the classification inside the notebook.
3. **App modules.** Run `python group_study/export_methods.py` before the analyses. Both the app and analysis scripts import these copies of the notebook cells tagged `export`.
4. **Analyses.** Run `python group_study/false_positives.py`, `python group_study/failure_report.py` and `python group_study/supplementary.py`. The last script also builds [feature comparisons](feature_tests_pooled.csv) and [per-angle GLCM comparisons](glcm_angle_tests_pooled.csv) on the 160 classifier training slices.
5. **Checks.** Run `python group_study/check_results.py` to audit the notebooks, images, masks, features and scores and write [summary.csv](summary.csv). Run `python -B tests/test_study_app.py` with the app environment to compare live results against the notebook exports.

## What each notebook saves

| File in `<member>/results` | Contents |
| --- | --- |
| `selection.json` | Every choice made on the 28 training slices: filter parameters, enhancement path, strategy, liver check or rejection rule |
| `phase1_all_50.csv`, `edge_filter_tuning.csv` | PSNR and CNR per slice and path; noise-recovery tuning of the edge-preserving filter |
| `enhancement_segmentation_all.csv`, `development_ranking.csv` | Every path and strategy on all 50 slices; training-only ranking |
| `enhancement_effect.csv` | Unenhanced vs selected enhancement, Dice and IoU on train, test and extra |
| `phase2_validation.csv`, `segmentation_summary.csv` | Final Dice, IoU and false-positive rate per slice and per set |
| `lesion_detection.csv` (tumour) | Reference lesions, lesions found and missed sizes per slice |
| `lost_detail.csv`, `lost_detail/` | Notes and overlays for the five highest-Dice slices |
| `method_comparison_wilcoxon.csv` | Wilcoxon signed-rank test, final vs alternative strategies |
| `failure_analysis.md` | Only for members below 0.75 Dice: methods tried, measured causes, limits |
| `classification.csv` | Confusion counts, accuracy, recall, specificity and F1 with the Dummy baseline |

## Evaluation rules

- Segmentation methods, parameters and thresholds are chosen on the 28 training slices only. The 12 test slices and the 10 extra slices are only evaluated in Phase 2.
- Phase 3 uses an 80/20 split per member: the 10 test slices are 5 of the 6 Phase 2 test pairs; the 40 training slices are the 28 Phase 2 training slices, the 10 extra slices and the sixth test pair (seed 42, from the larger class).
- Dice and IoU are averaged over slices that contain the target. Target-free slices are reported as a false-positive rate.
- Where a set has one class (the liver members' extra slices have no tumour; the tumour members' have only tumour), undefined metrics are marked "not defined: one class".
- A neighbouring slice can affect a prediction only within the same `group_id`. A group is a selected pair or the extra patient's ten slices. The algorithms further split a group if slice indices differ by more than two. The false-positive analysis keeps this context intact before selecting the slices to score.
- Cross-validation evaluates the classifier on features from a fixed segmentation pipeline. Classifier training and testing include slices from the same four primary patients. The results cannot establish performance on new patients. The slice-level bootstrap intervals and statistical tests are exploratory because nearby images are related.
