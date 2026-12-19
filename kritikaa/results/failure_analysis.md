# Kritikaa | Tumour segmentation

Mean Dice was 0.207 on the 2 target-positive test slices and 0.143 on the 10 target-positive extra slices. The target was 0.75 on each set. Only the 28 training slices guided selection. Per-slice measurements are in `failure_measurements.csv`.

## Methods tried

The table shows the enhancement with the highest training Dice for each strategy before cleanup.

| Strategy | Enhancement | Train Dice | Test Dice | Extra Dice |
|---|---|---|---|---|
| Seeded region growing | CLAHE | 0.257 | 0.539 | 0.030 |
| Geodesic active contour | butterworth | 0.228 | 0.400 | 0.161 |
| Niblack | CLAHE | 0.210 | 0.420 | 0.051 |

With the selected enhancement (butterworth), the raw scores were

| Strategy | Train Dice | Test Dice | Extra Dice |
|---|---|---|---|
| Geodesic active contour (selected) | 0.228 | 0.400 | 0.161 |
| Niblack | 0.209 | 0.389 | 0.060 |
| Seeded region growing | 0.229 | 0.458 | 0.094 |

After cleanup and filtering, the final masks scored 0.229 (train), 0.207 (test) and 0.143 (extra). See `selection.json` for the thresholds and `enhancement_effect.csv` for the comparison with unenhanced slices.

## Lowest Dice on test and extra slices

| Slice | Set | Reference px | Inside search area | Predicted px | Outside reference px | Dice | Observation |
|---|---|---|---|---|---|---|---|
| p22_s133 | test | 1086 | 100.0% | 0 | 0 | 0.000 | The raw mask overlapped the target but cleanup left no prediction |
| p8_s477 | extra | 154 | 100.0% | 546 | 546 | 0.000 | The final mask missed the target entirely |
| p8_s479 | extra | 148 | 100.0% | 7794 | 7660 | 0.034 | More pixels outside the target than in the reference |
| p8_s480 | extra | 161 | 100.0% | 4976 | 4848 | 0.050 | More pixels outside the target than in the reference |
| p8_s475 | extra | 133 | 100.0% | 1595 | 1526 | 0.080 | More pixels outside the target than in the reference |
| p8_s483 | extra | 141 | 100.0% | 471 | 437 | 0.111 | More pixels outside the target than in the reference |

## What limits the result

- On train slices, the target averaged 738 pixels. The search area covered 78.0% of the target on average. The final mask missed the entire target on 1 of 10 slices.
- On test slices, the target averaged 1023 pixels. The search area covered 100.0% of the target on average. The final mask missed the entire target on 1 of 2 slices.
- On extra slices, the target averaged 152 pixels. The search area covered 100.0% of the target on average. The final mask missed the entire target on 1 of 10 slices.

The lesion count treats any overlap as a detection. A mask can touch a lesion and still score poorly on Dice if it also includes many surrounding pixels.

| Set | Lesions found | Reference lesions | Mean darkness relative to liver (robust spreads) |
|---|---|---|---|
| extra | 11 | 21 | 2.76 |
| test | 1 | 2 | 3.34 |
| train | 12 | 14 | 3.04 |

Each set comes from a single patient. More patients are needed to test how well these settings transfer. Tuning on the extra slices would compromise that comparison.
