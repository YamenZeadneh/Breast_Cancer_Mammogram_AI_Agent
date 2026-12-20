# Dataset sources and data contract

## Sources

1. **[CBIS-DDSM](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY)** — The Cancer Imaging Archive (TCIA), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Digitized mammograms and annotation records.
2. **[CMMD](https://doi.org/10.7937/tcia.eqde-4b16)** — The Cancer Imaging Archive (TCIA), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Digital mammograms and a clinical spreadsheet with breast-side classification. See the [TCIA source](https://www.cancerimagingarchive.net/collection/cmmd/).

| Subset | Development rows | Main test rows | Total rows |
| --- | ---: | ---: | ---: |
| CBIS-DDSM | 2,394 | 593 | 2,987 |
| CMMD D1 | 1,764 | 442 | 2,206 |
| CMMD D2 | 1,224 | 304 | 1,528 |
| **Total** | **5,382** | **1,339** | **6,721** |

The additional CBIS test cohort contains 87 unique PNGs from 32 separate patients, after merging 116 records by PNG digest. It is held out from model fitting. Counts in the main table are image rows; not every row is a distinct image or patient.

## Input and output

**Inference input:** one or more distinct processed 16-bit grayscale PNG images of the same breast (usually CC and MLO). Source DICOMs are resized proportionally to fit within 1024 × 1024 and intensity-processed. IDs, view, side, split and fold are index metadata; they are not image features.

**Reference output:** CBIS pathology records and CMMD breast-side benign/malignant labels are mapped to a binary target (`malignant=1` for malignant, `0` for nonmalignant). CBIS also provides density, lesion type, counts, masks and boxes for auxiliary CV/region training; these are not inference inputs.

**Prediction output:** a shared decision score, threshold and malignant/nonmalignant decision for the supplied breast views. The score is not a probability. The current malignancy prediction command does not output BI-RADS, lesion locations or generated heatmaps.

## CBIS-DDSM files

Paths in this section are relative to the repository root. Each ID identifies an image record. All views of a patient share one partition and, for training, one of five folds.

| File | Fields or contents |
| --- | --- |
| `Datasets/Input.csv` | `ID, patient_id, view, split, fold, image, Download_Status, Rows, Columns`. DICOM path relative to `Datasets/`; original dimensions and readiness. |
| `Datasets/Output.csv` | `ID, patient_id, view, density, pathology, assessment, categories`. Source annotations, including lists of pathology/assessment/category entries. |
| `processed Dataset/cv_input.csv` | `ID, patient_id, view, laterality, projection, split, fold, image, processed_image, Rows, Columns, sha256`. The processed PNG path is relative to `processed Dataset/`, and the checksum identifies the source DICOM. |
| `processed Dataset/cv_output.csv` | `ID, patient_id, view, density, lesion_count, mass_count, calcification_count, annotated_findings`. Findings carry category lists, source mask path and hash, and original-pixel `bbox_xyxy` (right/bottom exclusive). |
| `processed Dataset/processed_output.csv` | `ID, patient_id, view, pathology, malignant`. Any `MALIGNANT` pathology makes the target 1; `BENIGN` and `BENIGN_WITHOUT_CALLBACK` alone make it 0. |
| `processed Dataset/Images/` | Processed PNG mammograms and verification receipts. |
| `processed Dataset/Heatmap/` | Source ROI masks, not model-generated heatmaps. |
| `processed Dataset/additional_test/` | Local additional CBIS test images and `cases.json`; excluded from training. |

### CMMD files (local, Git-ignored)

| File | Fields or contents |
| --- | --- |
| `Datasets/CMMD/clinical.xlsx` | Source clinical spreadsheet. Preparation reads patient ID (`ID1`), breast side (`LeftRight`) and `classification` (Benign/Malignant). |
| `Datasets/CMMD/*.zip` | Original patient DICOM archives, with checksum receipts. |
| `Datasets/CMMD/PNG/` | Processed labeled mammogram views. |
| `Datasets/CMMD/index/<patient_id>.json` | `patient_id, view, split, png, digest, malignant`. Source index is marked external; the merged manifest assigns development/test folds. |
| `processed Dataset/feature_cache/merged/manifest.json` | Joint index: `patient_id, site, split, fold, view, digest, path`. Training/evaluation joins labels separately; the cached manifest does not contain ground-truth output. |

Only labeled CMMD sides are processed; unmatched sides are omitted. Both views of a labeled breast share its reference classification. Duplicate-image patients were excluded before the fixed patient split. Source-specific IDs and hashes are checked; this does not establish person-level independence across collections.

## CBIS download and verification

Run `Datasets\Expanded.cmd` to monitor the download, or append `resume` to restart it. Closing the monitor leaves the worker running; the worker reserves 10 GiB of free space.

`Input.csv` tracks planned images with `ready`, `image_only`, `pending` or `review` status. During transfer, run `bash Model_Preparation.sh --check-tables`. After pending images are resolved, run `bash Model_Preparation.sh --check` to verify source hashes before training.

Unresolved review cases remain excluded. After source checks, `export_review_masks.py` can mark cases as `image_only` if the image is confirmed but the mask alignment remains uncertain. These entries have a null bounding box. `processed Dataset/Heatmap/Review` contains native masks and full-size candidates ending in `_full.png`. Only classification labels count for these seven entries.

CMMD preparation: `python Datasets/Sources/cmmd.py` and `python Datasets/Sources/cmmd_prepare.py`. See the [main README](../README.md#separate-cmmd-experiment) for details.

The removed external MIAS files were local and ignored by Git. If present in an older checkout, only `Datasets/Sources/local/independent/mias.zip`, `mias.part`, and `mias_png/` in the same directory can be removed; do not delete the GMIC weights (`gmic.p`) used by Transfer.
