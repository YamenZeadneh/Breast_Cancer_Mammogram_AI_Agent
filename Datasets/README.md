# Dataset scope and hardware limitations

## VinDr-Mammo

The full source contains 5,000 four-view examinations (20,000 DICOM mammograms). Its estimated image volume is approximately 350–363 GB. The project owner's current desktop computer is insufficient for the storage and computational demands of full-scale dataset processing and model training. Exact hardware specifications have not been documented.

The current development subset is limited to **100 examinations (400 mammograms)**.

| Component | Estimated size |
| --- | ---: |
| Full source images | 350–363 GB |
| 100-exam raw DICOM subset | 7–7.3 GB |
| Processed images at comparable size | another 7–7.3 GB |
| Reference heatmaps, CSVs, model weights and temporary files | variable |

Reserve at least 20 GB of free disk space as an initial planning allowance; actual requirements may be higher. These are estimates, not measured download sizes or minimum training hardware specifications.

## Download and limitations

Run from the repository root:

    python Datasets/Sources/download_vindr.py --csv-only
    python Datasets/Sources/download_vindr.py

The first command prepares metadata for up to 100 examinations, with planned image paths; the second downloads images and generates box-derived heatmaps. Both enforce a maximum of 100 examinations. Restricted data is stored locally in Datasets/VinDr/ and excluded from Git.

The existing deterministic selection uses sorted study IDs and preserves official split labels. This is a development subset, not a representative clinical sample; 100 exams are insufficient to establish diagnostic reliability or train a robust image-to-text system from scratch. Keep the official test split out of training. Actual completed counts depend on annotation validity, access and download success.

The older CBIS-DDSM subset remains separate.

Source: https://physionet.org/content/vindr-mammo/1.0.0/
See [download instructions](Sources/VINDR_DOWNLOAD.md).
