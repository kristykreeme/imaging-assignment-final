# LiTS images and reference masks

The repository includes 200 processed CT slices from the [LiTS Liver Tumor Segmentation Challenge](https://competitions.codalab.org/competitions/17094), 200 liver masks and 200 tumour masks. Each member’s `manifest.csv` lists the original patient and slice indices, group assignment, counts and pixel hashes.

## Folder structure

Each member has 50 slices. Keep the folders together when you clone the project or extract the ZIP.

```text
data/<member>_50/
    manifest.csv
    train/{images,liver,tumour}/
    test/{images,liver,tumour}/
    extra/{images,liver,tumour}/
```

Each directory holds matching 512 × 512 grayscale PNGs. For example, the image and both masks for slice 133 of patient 22 use the name `p22_s133.png`.

Run `python group_study/check_dataset.py` with the notebook environment to verify the input files. Each member’s `results/` folder contains the saved predictions and figures. To regenerate them, run the notebooks in the [documented order](../group_study/README.md#run-order).

## Optional rebuild from the original volumes

If you have authorised access to the LiTS files, `group_study/prepare.py` can rebuild the 160 selected slices from paired `volume-N.nii.gz` and `segmentation-N.nii.gz` files for cases 0, 1, 22 and 29 under `data/raw_volumes/`. It requires the 40 extra examples in their existing PNG folders. The [selection protocol](image_dataset/selection_protocol.json) records how the main slices were chosen.
