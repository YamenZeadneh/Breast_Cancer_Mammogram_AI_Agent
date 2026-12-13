# Mammogram Analysis — Python

## Model Preparation (planned)

```mermaid
flowchart TD
    S["Model_Preparation.sh — Orchestrator"] --> A["Read Datasets/ — Input.csv + Output.csv"]
    A --> B["Create processed_image_dataset/ structure"]
    B --> C["For each available image: image_processing.py"]
    C --> D["Save processed image and update CSV paths"]
    D --> E{"More images?"}
    E -->|Yes| C
    E -->|No| F["processed_image_dataset/"]
    F --> T["train_computer_vision.py"]
    R["Verified image descriptions — CV_Descriptions.csv (required)"] --> T
    T --> V["Trained CV model — cv_model.pth"]
    V --> G["computer_vision.py"]
    F --> G
    G --> H["processed_input.csv"]
    G --> I["processed_output.csv"]
    H --> J["machine_learning.py"]
    I --> J
    J --> K["Trained ML Model"]
    S -.-> T
    S -.-> G
    S -.-> J
```

## Model_Preparation/

| File | Purpose |
| --- | --- |
| `Model_Preparation.sh` | Creates folders, loops over images, updates CSV paths and runs the Python stages in order. |
| `image_processing.py` | Receives one image and returns its processed version and coordinate transform. |
| `train_computer_vision.py` | Trains an image-to-description model using four mammogram views and their verified descriptions; saves cv_model.pth. |
| `computer_vision.py` | Loads the trained CV model, describes the processed current/available prior images and generates processed_input.csv and processed_output.csv. |
| `machine_learning.py` | Matches both CSVs by ID, trains on input features and verified output targets, evaluates and saves the model. |

## Generated files

- `processed_image_dataset/`: mirrors Datasets/ with processed images, aligned annotations and updated paths; created by Model_Preparation.sh.
- `cv_model.pth`: trained four-view CV model (plus its required configuration/tokenizer).
- `processed_input.csv`: Input.csv with image paths replaced by descriptions/features; preserves ID, age and missing-prior value 0.
- `processed_output.csv`: Output.csv with reference heatmap paths replaced by descriptions/spatial features of verified reference heatmaps where available; these are targets, not CV inputs.
- Trained ML model and fitted feature encoder.

## CV training requirement

Each training sample pairs L-CC, R-CC, L-MLO and R-MLO with verified descriptions of the corresponding views. The proposed CV_Descriptions.csv (ID and four view descriptions) is not yet available; the current Output.csv has structured findings but no free-text image descriptions. Verified structured labels may be converted to supported template descriptions instead of collecting free-text reports. Prior exams are processed as separate view groups; absent views must remain explicitly missing.

Split by patient before fitting any model. Generate downstream ML training features using out-of-fold CV predictions (or a separate CV-training cohort); validation/test images must not be used to fit the CV model. Keep reference heatmaps and labels out of CV inputs; preserve spatial information for localization. Research only.
