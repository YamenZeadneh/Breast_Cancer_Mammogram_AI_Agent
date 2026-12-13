# Legacy main dataset import — metadata only

Source branch: main, commit de7291750d85c1a903d54e37289a016aaf5858c8.

- 507 source image references, 271 unique source patient identifiers.
- 273 patient/source-type groups; 12 candidate groups have one listed image for each of L-CC, R-CC, L-MLO and R-MLO within the same source type (Mass or Calc).
- 48 planned image destinations; **0 images downloaded or verified**.
- Same patient and source type are only a provisional grouping, not proof of a single exam. Verify study linkage and full four-view coverage before training. Other groups remain in the archived source CSVs.
- Input.csv and cv_input.csv contain intended relative paths, not existing files. Previous paths are 0 (unavailable in legacy data). Age is blank (not provided).
- Output.csv density maps source codes 1–4 to A–D when consistent on the side; verify historical definitions. Masses and Calcifications preserve available annotated morphology only; no bounding boxes are available. Unknown fields are blank, not negative labels. BI-RADS is blank: source assessments are lesion-level, not breast-level. Original assessments are kept in lesion_assessments.csv.
- cv_output.csv contains **metadata-derived partial descriptions**, not complete or visually verified image reports. Do not train a report generator as if they were complete. No pathology or assessment is injected into these descriptions. Heatmap descriptions and paths are blank because actual ROI masks, image geometry and alignment are unverified; some source ROI paths refer to cropped images, not masks.
- No data from the synthetic confidence/reporting examples is used.
- source_manifest.csv maps each candidate and expected destination to the original reference, ROI candidates, and explicit download/verification status. ID is a local candidate identifier; use source patient identifiers to avoid cross-pipeline leakage.
- All four primary CSVs remain provisional; training must refuse missing images, unverified exam linkage and unsupported targets. Do not treat blank labels as normal. Never use the archived sample as an independent benchmark.

## Original source / attribution

CBIS-DDSM (Sawyer-Lee et al.), TCIA: https://www.cancerimagingarchive.net/collection/cbis-ddsm/ ; DOI https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY ; CC BY 3.0 https://creativecommons.org/licenses/by/3.0/ . Legacy metadata was selected from semantic-mammo mass and calcification train_0.csv; archived metadata and original source notes under Legacy_main/ preserve lineage. Paths are intermediate source paths and must be matched against the official files. Use the TCIA NBIA Data Retriever for selected mammograms and ROI images/masks. VinDr-Mammo requires a DUA and is not included.

No images, ages, coordinates, prior exams or clinical labels have been fabricated.

## Local completion

Run [download_images.py](download_images.py) following [DOWNLOAD.md](DOWNLOAD.md). The counts above describe the initial metadata import, not subsequent local downloads.
