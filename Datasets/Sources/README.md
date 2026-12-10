# Download once

- [VinDr-Mammo v1.0](https://physionet.org/content/vindr-mammo/1.0.0/): register/sign DUA, then download both annotation CSVs, metadata and DICOM images into `Sources/local/VinDr_Mammo/`. 20,000 images; do not redistribute restricted data.
- [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/): download the four official case CSVs (or run `download_cbis_csvs.m`), then use NBIA Data Retriever for selected full mammograms and ROI images/masks. Save under `Sources/local/CBIS_DDSM/`. Collection is about 164 GB; select subsets first. Audit patient overlap between mass and calcification splits and verify paths/masks.
- [EMBED](https://docs.hitilab.com/docs/datasets/embed): optional external FFDM evaluation and prior exams, subject to its terms; select compatible 2D cohort and audit patient linkage.

From repo root in MATLAB: `addpath('Datasets/Sources'); prepare_vindr` after downloading VinDr. It creates local task CSVs, not train/test partitions. `download_cbis_csvs` fetches the official CSV files only; images must be downloaded separately. No MATLAB execution was performed here.
