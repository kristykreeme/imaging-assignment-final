# Local image data

The study uses 200 slices from the [LiTS Liver Tumor Segmentation Challenge](https://competitions.codalab.org/competitions/17094). Each member’s `manifest.csv` lists the original patient and slice indices, group assignment, counts and pixel hashes. The public repository contains the manifests and numeric results. Scans, reference images, image outputs and the Word report are kept out of public Git history.

## Using the course submission

Extract the submission ZIP. It includes the following folders for each member, so no volume conversion is needed. You can also copy the four `data/*_50/` directories from that package into this checkout.

```text
data/<member>_50/
    manifest.csv
    train/{images,liver,tumour}/
    test/{images,liver,tumour}/
    extra/{images,liver,tumour}/
```

Each directory holds matching 512 × 512 grayscale PNGs. For example, the image and both masks for slice 133 of patient 22 use the name `p22_s133.png`.

Run `python group_study/check_dataset.py` with the notebook environment to verify the input files. Run all four notebooks in the [documented order](../group_study/README.md#run-order) to regenerate masks and figures for the full test suite. The submission ZIP already includes these outputs.

## Rebuilding selected slices

If you have authorised access to the LiTS files, `group_study/prepare.py` can rebuild the 160 selected slices from paired `volume-N.nii.gz` and `segmentation-N.nii.gz` files for cases 0, 1, 22 and 29 under `data/raw_volumes/`. It requires the 40 extra examples in their existing PNG folders. The [selection protocol](image_dataset/selection_protocol.json) records how the main slices were chosen.
