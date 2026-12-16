# Mammogram Analysis — Python

## Dataset scope

Development is limited to 100 VinDr-Mammo examinations (400 mammograms) because the project owner's current desktop computer is insufficient for the full dataset. Estimated raw subset size: 7–7.3 GB. See [dataset size and hardware limitations](Datasets/README.md).

## Architecture

The active EfficientNet-B0 model processes one mammogram at a time. All views of an exam stay in the same split. The training script handles progress and evaluation. Later stages are on hold.

```mermaid
flowchart TD
    subgraph CV["Computer_Vision_Model_Preparation.sh"]
        A["Datasets / Images and Heatmap"] --> B("image_processing.py")
        B --> X["Processed mammograms"]
        B --> Y["4 reference masks per ID"]
        I["cv_input.csv"] -->|Match ID and view| T("train_computer_vision.py<br/>Training, progress and metrics")
        X -->|One image at a time| T
        D["cv_output.csv"] -->|Reference labels and boxes| T
        T --> E["computer_vision_model.pth"]
    end

    subgraph MODEL["Prepare ML tables"]
        F["Input.csv"] -->|ID, age and prior fields| PI["processed_input.csv"]
        V("computer_vision.py") -->|Images_Description| PI
        G["Output.csv"] -->|ID and reference findings| PO["processed_output.csv"]
        H("computer_vision.py - reference export") -->|Heatmaps_Description| PO
        PI -->|Features| K("train_ML.py - planned")
        PO -->|Targets| K
        K --> L["ML.pth"]
    end

    subgraph APP["Final app - planned"]
        M["User mammograms"] --> N("image_processing.py")
        N --> O("computer_vision.py")
        O --> P["Exam description"]
        P --> Q("ML.py")
        Q --> R["LLM"]
    end

    X --> V
    T -->|Three cross-fitted models for development| V
    E -->|Held-out exams| V
    D -->|Reference mask descriptions| H
    E --> O
    L --> Q

    style CV fill:#fff2cc,stroke:#d6b656,color:#000
    style MODEL fill:#ffe6cc,stroke:#ff9900,color:#000
    style APP fill:#f8cecc,stroke:#b85450,color:#000
    classDef default fill:#edf3ff,stroke:#99bbff,color:#000
    style R fill:#f1edff,stroke:#bb99ff,color:#000
```

| Script | Purpose |
| --- | --- |
| `Computer_Vision_Model_Preparation.sh` | Prepares PNGs and trains the single-view model. |
| `image_processing.py` | Processes one image or mask. |
| `train_computer_vision.py` | Trains, displays progress and computes test metrics. |
| `Model_Preparation.sh` | Calls the vision training script. Supports `--skip-processing`. |
| `computer_vision.py` | Run separately after training to regenerate both tables using three temporary models. |
| `train_ML.py` | Planned ML training. |
| `ML.py` | Planned predictions. |

| CSV file | Contents |
| --- | --- |
| `cv_input.csv` | Four image paths and four mask paths per ID. |
| `cv_output.csv` | Reference descriptions per view. |
| `Input.csv` | Mammogram paths and age. |
| `Output.csv` | Reference findings and heatmap paths. |
| `processed_input.csv` | One row per ID with age, prior fields and four views in `Images_Description` JSON. Unsupported scores are null. |
| `processed_output.csv` | One row per ID with reference results and four masks in `Heatmaps_Description` JSON. Boxes use original image coordinates. |
