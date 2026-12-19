# LiTS liver and tumour analysis (CT036-3-3-IPPR)

A classical, non-deep-learning pipeline for abdominal CT slices from LiTS. Each member enhances each slice, segments the liver or a liver tumour, extracts 16 shared features (the brief's shape, first-order and GLCM features plus one lesion feature) and classifies whether the slice contains a tumour. Images are normalized from their own grey levels only.

| Member | Target | Notebook |
| --- | --- | --- |
| Charvi | Liver | [Charvi.ipynb](charvi/Charvi.ipynb) |
| Samaa | Liver | [Samaa.ipynb](sama/Samaa.ipynb) |
| Kritikaa | Tumour | [Kritikaa.ipynb](kritikaa/Kritikaa.ipynb) |
| Evangeline | Tumour | [Evangeline.ipynb](evangeline/Evangeline.ipynb) |

- Setup: [SETUP.md](SETUP.md)
- Workflow, run order and outputs: [group_study/README.md](group_study/README.md)
- Current results: [group_study/summary.csv](group_study/summary.csv) and [group_study/classification_summary.csv](group_study/classification_summary.csv)
- [Results and limitations](report/README.md)

## Running the public version

The repository includes [200 CT slices and 400 reference masks](data/README.md), plus the saved results for all four notebooks. Follow [setup](SETUP.md) to run the notebooks, gallery or tests. The original CT volumes, student numbers and Word report stay local.

If you downloaded an earlier copy without the PNGs, run `git pull --ff-only` in your clone or [download and extract the latest ZIP](https://github.com/kristykreeme/imaging-assignment-final/archive/refs/heads/main.zip). Open the folder containing `data/` and `requirements.txt` in VS Code, then rerun the first notebook cell.

## How to follow one slice

Start with your own notebook. Search for `def pipeline` to see the steps in order, then read the individual functions as you need them. The Python files in `app/study_methods/` are generated copies of the tagged notebook cells.

1. **Normalize and enhance.** `stretch` scales the grey levels using the body pixels. `enhance` applies the filter or contrast method chosen on training data.
2. **Find the target.** The liver methods grow or separate a region of similar tissue. The tumour methods first estimate the liver, then look for darker regions inside its search area. `clean` removes small specks and fills holes. The result is a mask with one true or false value per pixel.
3. **Measure and classify.** `extract` turns the predicted region into 16 numbers. Six describe shape, four describe grey levels, five describe how often neighbouring grey levels occur together, and one measures the fraction covered by suspected lesions. [classify.py](group_study/classify.py) scales these numbers using the training rows and fits the classifier.
4. **Check the result.** Dice measures overlap with the reference mask. Accuracy measures how often the tumour label is correct. A classifier can correctly predict that a tumour exists even if the mask misses its location.

For a worked example, select **Kritikaa** and **p22_s133** in the gallery. Compare the raw and final masks in step 2, then check the predicted label in step 3. The raw mask overlaps the tumour, but no region survives cleanup and rejection.

**Two different splits matter.** Each member uses 28 training slices for segmentation. Classification uses 40 training slices per member, including the 10 from the extra patient. The gallery groups refer to segmentation. Each result also shows whether the classifier trained on that slice.

## Prototype

Start the app with the app environment, then open http://127.0.0.1:8765:

```
.venv\Scripts\python.exe -B app\app.py        (Windows)
.venv/bin/python -B app/app.py                (macOS, Linux)
```

Choose a member, select gallery slices or upload up to 50 grayscale 512 × 512 8-bit PNGs (2 MB each), then click **Process**. The app loads the selected settings and fits the classifier from the pooled training rows. It calculates masks and labels live. Red marks a prediction and green marks a reference annotation. The app hides histogram equalization (HE) output.

Select a full set to reproduce the notebook's masks. Some methods use nearby slices within a pair or the extra patient group, so a single slice can give a different result. For new uploads, only names such as `p22_s133.png` identify neighbours. The app scores known images by matching their pixels. When a reference is empty, it reports false masks separately from Dice.

This is a coursework prototype. Both tumour methods fell below the project's 0.75 Dice target. See [the results and limitations](report/README.md) before using the numbers in a report.
