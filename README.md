# Mammogram Analysis — Python

## Pipeline (planned)

```mermaid
flowchart TD
    subgraph Training["1. Training Pipeline — train.py"]
        A["Input.csv + verified reference labels"] --> B["Match by ID and split by patient"]
        B --> C["preprocessing.py"]
        C --> D["Train density, mass, calcification and BI-RADS models"]
        D --> E["Validate and calibrate"]
        E --> F["Freeze models and evaluate on test set"]
        F --> G["Saved models (.pth) + configuration"]
    end
    subgraph Inference["2. Inference Pipeline — main.py"]
        H["New mammograms + age + optional priors"] --> I["preprocessing.py"]
        I --> J["Load trained models and predict"]
        J --> K["Density + masses + calcifications"]
        K --> L["compare_views.py"]
        L --> M["birads.py"]
        M --> N["confidence.py"]
        N --> O["generate_report.py"]
        O --> P["Predicted results CSV + Heatmap/"]
    end
    G --> J
```

## Files

| File | Purpose |
| --- | --- |
| `train.py` | Trains, validates and saves the models; evaluates on held-out patients. |
| `main.py` | Loads saved models and runs inference without retraining. |
| `preprocessing.py` | Shared image preparation for both pipelines. |
| `density.py` | Defines the breast density classifier. |
| `mass_detection.py` | Defines the mass localization model. |
| `calcification.py` | Defines the calcification localization model. |
| `compare_views.py` | Compares current views and available prior exams. |
| `birads.py` | Estimates breast-level BI-RADS where supported. |
| `confidence.py` | Flags uncertain or unsupported predictions. |
| `generate_report.py` | Exports the selected output fields and heatmaps. |

Training uses verified reference annotations in the [dataset](Datasets/), matched by ID; `Output.csv` is the reference schema, not a source of labels until populated and verified. Inference writes separate predictions rather than overwriting reference labels. Heatmaps are generated, not assumed ground truth.

Python · PyTorch · OpenCV · pydicom · [requirements.txt](requirements.txt). Research only.
