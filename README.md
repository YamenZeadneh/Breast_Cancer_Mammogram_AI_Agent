# Mammogram Analysis — Python

## Pipeline (planned)

Python, PyTorch/TorchVision, pydicom, OpenCV and scikit-learn; local execution, no paid software or API required. Research only.

```mermaid
flowchart TD
    A["Mammogram image(s)"] --> B["main.py"]
    B --> C["preprocessing.py"]
    C --> D["density.py"]
    C --> E["mass_detection.py"]
    C --> F["calcification.py"]
    C --> G["compare_views.py (optional)"]
    D --> H["birads.py"]
    E --> H
    F --> H
    G --> H
    H --> I["confidence.py"]
    I --> J["generate_report.py"]
    J --> K["Description + annotated image"]
```

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Controls the pipeline. |
| `preprocessing.py` | Loads, crops and enhances mammograms. |
| `density.py` | Classifies breast density. |
| `mass_detection.py` | Detects and localizes suspicious masses. |
| `calcification.py` | Detects and localizes calcifications. |
| `compare_views.py` | Compares views when available. |
| `birads.py` | Combines findings and estimates BI-RADS when supported. |
| `confidence.py` | Flags uncertain or incomplete results for review. |
| `generate_report.py` | Produces a research-only description and annotated image. |

[Datasets](Datasets/) · [Dependencies](requirements.txt)

