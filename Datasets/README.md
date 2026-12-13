# Datasets

Read [research](../research/REFERENCES.md) first. Start with VinDr-Mammo for digital mammography; CBIS-DDSM is a digitized-film starter/fallback, not equivalent to modern FFDM.

| Folder | Python file |
|---|---|
| [Preprocessing](Preprocessing/) | preprocessing.py |
| [Density](Density/) | density.py |
| [Mass](Mass/) | mass_detection.py |
| [Calcification](Calcification/) | calcification.py |
| [Multi_View](Multi_View/) | compare_views.py |
| [BI_RADS](BI_RADS/) | birads.py |
| [Confidence](Confidence/) | confidence.py |
| [Reporting](Reporting/) | generate_report.py |
| [Malignancy](Malignancy/) | optional pathology-based extension |
| [Sources](Sources/) | downloads and local setup |

Each sample CSV is actual metadata unless marked synthetic. Images are not included. Do not use the sample CSVs as a training/test partition. Use one patient-disjoint split across all modules; keep test untouched. VinDr exposes exam IDs; do not claim patient-disjointness without patient linkage. Keep all downloaded/derived data local in ignored `local/` directories. Research only, not diagnosis.
