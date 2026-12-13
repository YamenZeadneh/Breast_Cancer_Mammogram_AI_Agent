# Local dataset download

Run from repository root:

```powershell
python -m pip install numpy pydicom pylibjpeg pylibjpeg-libjpeg opencv-python
python Datasets/Sources/download_images.py
```

Optional offline codec test: `python Datasets/Sources/download_images.py --self-test`.

The script downloads the official training annotations and only the selected 48 full mammograms and corresponding lesion ROI series. Downloads are cached under Sources/local/CBIS_DDSM. It verifies the official patient/study/series IDs, rejects ambiguous or non-binary masks and dimension/geometry mismatches, and never resizes an unaligned mask. A binary PNG marks the union of verified ROIs for that view (not a probability heatmap). If any lesion mask fails, the view's reference heatmap remains unavailable.

It updates Input.csv, Output.csv, cv_input.csv and cv_output.csv with validated local paths, available morphology, bounding boxes, age when consistent, and reversible row-run descriptions for the reference heatmaps. It does not invent missing prior images, age or breast-level BI-RADS. Source-derived mammogram descriptions are partial metadata, not full radiology reports. DICOM age is used as supplied in years; the birth-month adjustment cannot be applied without a reliable birth month.

See Sources/local/CBIS_DDSM/download_report.json for every image, mask and missing field. The script exits nonzero if images/heatmaps are missing. Even a zero exit is not proof of clinical training readiness: review exam linkage and mask alignment; do not assume unannotated lesion types are absent. Twelve cases are only a small development subset.

Official source: https://www.cancerimagingarchive.net/collection/cbis-ddsm/ (CC BY 3.0); API: https://wiki.cancerimagingarchive.net/display/Public/NBIA+Search+REST+API+Guide. Download locally; do not commit image files or cached data.

The implementation has not been tested against live TCIA downloads in this environment.
