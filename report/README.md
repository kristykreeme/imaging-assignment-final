# Results and limitations

The results below come from the [group summary](../group_study/summary.csv). Training and test slices now stay in separate groups during the liver search and mask propagation. Bilateral filtering uses explicit rounding, and the liver feature excludes connected dark spots smaller than 10 pixels.

| Member | Selected enhancement | Test Dice (positive slices) | Extra Dice | False masks on target-free slices, all sets | Classifier accuracy on 40 test slices |
| --- | --- | ---: | ---: | ---: | ---: |
| Charvi | HE | 0.763 (12) | 0.970 | 8 of 11 | 82.5% |
| Samaa | CLAHE | 0.885 (10) | 0.936 | 10 of 11 | 80.0% |
| Kritikaa | Butterworth low-pass | 0.207 (2) | 0.143 | 23 of 28 | 80.0% |
| Evangeline | Median | 0.385 (6) | 0.000 | 16 of 18 | 75.0% |

Dice is averaged only over slices containing the target. Each extra set has ten target-positive slices. For Kritikaa, the two test slices scored 0.000 and 0.414. The mean of 0.207 therefore has very limited support. Both tumour methods fell below 0.75 on the test and extra sets. The classifiers beat the 50% majority baseline on the pooled test set, but that set shares patients with the training set.

## Supporting results

- [Classifier scores and confusion counts](../group_study/classification_summary.csv)
- [Tumour false positives](../group_study/false_positives_summary.csv)
- [Kritikaa’s failure analysis](../kritikaa/results/failure_analysis.md)
- [Evangeline’s failure analysis](../evangeline/results/failure_analysis.md)

Each notebook saves its own figures, predicted masks and overlays under its `results/` folder when run with the local data.
