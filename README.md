# Mammogram Analysis — Python

## Pipeline (planned)

```mermaid
flowchart TD
    subgraph Training["1. Model_Preparation/"]
        A["Datasets/ — Input.csv + Output.csv + images"] --> B["main.py"]
        B --> C["dataset_processing.py"]
        C --> D["image_processing.py"]
        D --> E["processed_dataset/"]
        E --> F["computer_vision.py"]
        F --> G["processed_output.csv — descriptions + reference labels"]
        G --> H["machine_learning.py"]
        H --> I["Trained ML model + feature encoder"]
    end
    subgraph Inference["2. Model_Usage/"]
        J["New mammograms + optional priors"] --> K["main.py"]
        K --> L["Shared image_processing.py"]
        L --> M["Shared computer_vision.py"]
        M --> N["Load model and predict"]
        N --> O["Predictions.csv + generated heatmaps"]
    end
    I --> N
```

## 1. Model_Preparation/

| File | Purpose |
| --- | --- |
| `main.py` | Runs all preparation stages and creates the generated folders, CSVs and model artifacts. |
| `dataset_processing.py` | Reads Input.csv and Output.csv, matches IDs, calls image_processing.py, and writes processed_dataset/. |
| `image_processing.py` | Prepares mammograms and preserves the coordinate transformations needed for annotations. |
| `computer_vision.py` | Extracts reproducible descriptions/features from processed mammograms and writes processed_output.csv. |
| `machine_learning.py` | Encodes descriptions, trains and evaluates the ML model against verified reference labels, and saves the model and encoder. |

### Generated files

```text
processed_dataset/
├── Input.csv
├── Output.csv
├── Images/       (L-CC, R-CC, L-MLO, R-MLO)
├── Previous/     (L-CC, R-CC, L-MLO, R-MLO)
├── Heatmap/      (L-CC, R-CC, L-MLO, R-MLO)
└── processed_output.csv
```

processed_dataset mirrors Datasets, with processed mammograms, updated relative paths and aligned reference annotations/heatmaps where available. Missing previous images remain 0. Original Datasets is unchanged.

processed_output.csv keeps the Output.csv reference fields (ID, densities, masses, calcifications, BI-RADS, comparison), replacing the four heatmap path fields with L-CC_Description, R-CC_Description, L-MLO_Description and R-MLO_Description. Descriptions are derived from the processed input mammograms, not reference heatmaps.

ML uses the descriptions as features and the verified reference fields as targets, not as input features. Split by patient before fitting any learned preprocessing, CV or ML stage. Reference annotations must be available before training.

## 2. Model_Usage/

| File | Purpose |
| --- | --- |
| `main.py` | Runs the shared image processing and CV stages on new images, loads the saved model, and exports predictions separately. |

The inference path reuses the training image processing, CV extractor and saved feature encoder without retraining. Localization and heatmaps require spatial CV outputs; a textual description alone cannot produce reliable lesion coordinates. Research only.
