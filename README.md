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
        H --> J["processed Dataset"]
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
| `Computer_Vision_Model_Preparation.sh` | Runs vision model training. |
| `image_processing.py` | Prepares images. |
| `train_computer_vision.py` | Trains the vision model. |
| `Model_Preparation.sh` | Runs the ML training pipeline. |
| `computer_vision.py` | Describes images. |
| `train_ML.py` | Trains the ML model. |
| `ML.py` | Generates predictions. |

| CSV file | Contents |
| --- | --- |
| `cv_input.csv` | Mammogram and heatmap paths. |
| `cv_output.csv` | Reference image descriptions. |
| `Input.csv` | Mammogram paths and age. |
| `Output.csv` | Reference findings and heatmap paths. |
| `processed_input.csv` | ML input features. |
| `processed_output.csv` | ML training targets. |
