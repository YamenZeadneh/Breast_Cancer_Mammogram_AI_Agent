# Mammogram Analysis — Python

## Dataset scope

Development is limited to 100 VinDr-Mammo examinations (400 mammograms) because the project owner's current desktop computer is insufficient for the full dataset. Estimated raw subset size: 7–7.3 GB. See [dataset size and hardware limitations](Datasets/README.md).

## Architecture (planned)

```mermaid
flowchart TD
    subgraph CV["Computer_Vision_Model_Preparation.sh"]
        A["cv_input.csv"] --> B("image_processing.py")
        B --> C("train_computer_vision.py")
        D["cv_output.csv"] --> C
        C --> E["computer_vision_model.pth"]
    end

    subgraph MODEL["Model_Preparation.sh"]
        F["input.csv"] --> G("image_processing.py")
        G --> H("computer_vision.py")
        I["output.csv"] --> H
        H --> J["processed_input.csv · Images_Description<br/>processed_output.csv · Heatmaps_Description"]
        J --> K("train_ML.py")
        K --> L["ML.pth"]
    end

    subgraph APP["Final_App"]
        M["User input"] --> N("image_processing.py")
        N --> O("computer_vision.py")
        O --> P["processed input"]
        P --> Q("ML.py")
        Q --> R["LLM"]
    end

    E --> H
    E --> O
    L --> Q

    style CV fill:#fff2cc,stroke:#d6b656,color:#000
    style MODEL fill:#ffe6cc,stroke:#ff9900,color:#000
    style APP fill:#f8cecc,stroke:#ff3333,color:#000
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
