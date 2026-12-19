# Evangeline | Tumour segmentation

Mean Dice was 0.385 on the 6 target-positive test slices and 0.000 on the 10 target-positive extra slices. The target was 0.75 on each set. Only the 28 training slices guided selection. Per-slice measurements are in `failure_measurements.csv`.

## Methods tried

The table shows the enhancement with the highest training Dice for each strategy before cleanup.

| Strategy | Enhancement | Train Dice | Test Dice | Extra Dice |
|---|---|---|---|---|
| Distance-transform watershed | median+HE | 0.114 | 0.187 | 0.021 |
| Sauvola | median | 0.099 | 0.297 | 0.016 |
| Chan-Vese | unenhanced | 0.016 | 0.068 | 0.000 |

With the selected enhancement (median), the raw scores were

| Strategy | Train Dice | Test Dice | Extra Dice |
|---|---|---|---|
| Chan-Vese | 0.016 | 0.077 | 0.000 |
| Distance-transform watershed | 0.092 | 0.210 | 0.023 |
| Sauvola (selected) | 0.099 | 0.297 | 0.016 |

After cleanup and filtering, the final masks scored 0.133 (train), 0.385 (test) and 0.000 (extra). See `selection.json` for the thresholds and `enhancement_effect.csv` for the comparison with unenhanced slices.

## Lowest Dice on test and extra slices

| Slice | Set | Reference px | Inside search area | Predicted px | Outside reference px | Dice | Observation |
|---|---|---|---|---|---|---|---|
| p29_s071 | test | 1144 | 0.0% | 488 | 488 | 0.000 | Over half the target falls outside the search area |
| p29_s072 | test | 904 | 0.0% | 335 | 335 | 0.000 | Over half the target falls outside the search area |
| p5_s451 | extra | 11 | 100.0% | 3225 | 3225 | 0.000 | The final mask missed the target entirely |
| p5_s452 | extra | 38 | 100.0% | 3387 | 3387 | 0.000 | The final mask missed the target entirely |
| p5_s453 | extra | 50 | 100.0% | 4683 | 4683 | 0.000 | The final mask missed the target entirely |
| p5_s454 | extra | 55 | 100.0% | 4579 | 4579 | 0.000 | The final mask missed the target entirely |

## What limits the result

- On train slices, the target averaged 508 pixels. The search area covered 32.0% of the target on average. The final mask missed the entire target on 10 of 16 slices.
- On test slices, the target averaged 988 pixels. The search area covered 61.2% of the target on average. The final mask missed the entire target on 2 of 6 slices.
- On extra slices, the target averaged 47 pixels. The search area covered 100.0% of the target on average. The final mask missed the entire target on 10 of 10 slices.

The lesion count treats any overlap as a detection. A mask can touch a lesion and still score poorly on Dice if it also includes many surrounding pixels.

| Set | Lesions found | Reference lesions | Mean darkness relative to liver (robust spreads) |
|---|---|---|---|
| extra | 0 | 10 | 1.06 |
| test | 4 | 6 | 2.02 |
| train | 6 | 16 | 1.95 |

Each set comes from a single patient. More patients are needed to test how well these settings transfer. Tuning on the extra slices would compromise that comparison.
