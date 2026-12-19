# Evangeline's LiTS slices

[manifest.csv](manifest.csv) identifies each image by patient and zero-based slice index. Patient 29 supplies 28 training and 12 test slices for segmentation. Patient 5 supplies 10 extra slices from the [LiTS study](../README.md). They were selected by evenly sampling 10 of its 11 tumour-positive slices.

- `images/` contains 8-bit inputs scaled from each slice's own minimum to maximum.
- `liver/` includes liver and tumour. `tumour/` contains only tumour. Both hold reference masks for evaluation.


The classifier uses a different split. The 10 extra slices join its training rows. See the [group evaluation rules](../../group_study/README.md#evaluation-rules).
