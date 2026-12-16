# Mammogram Analysis — Python

## Dataset scope

Development is limited to 100 VinDr-Mammo examinations (400 mammograms) because the project owner's current desktop computer is insufficient for the full dataset. Estimated raw subset size: 7–7.3 GB. See [dataset size and hardware limitations](Datasets/README.md).

## Running preparation

Run from the project root in Bash. The default cohort uses the restored GitHub tables. Use `--cohort new` only after the separate download is complete.

```bash
bash Model_Preparation.sh --check
bash Model_Preparation.sh
bash Model_Preparation.sh --until cv
bash Model_Preparation.sh --from export
bash Model_Preparation.sh --only ml --ml-epochs 100
bash Model_Preparation.sh --skip-processing --skip-cv
```

Stages run in order. Use `--only`, `--from`, `--until`, or individual flags `--skip-processing`, `--skip-cv`, `--skip-export`, and `--skip-ml`. Combine with `--check` to validate prerequisites without training. Run the full pipeline once to create verified outputs. Earlier files without matching verification records cannot be reused. After retraining CV, regenerate the exported tables before training ML.

1. **processing** prepares all four views once per study.
2. **cv** trains EfficientNet on 45% of studies and saves `computer_vision_model.pth`.
3. **export** runs the saved model on the ML, validation and test views. Reference boxes stay in the target table.
4. **ml** trains breast-level density, BI-RADS, mass and calcification classifiers on the other 45% and saves `ML.pth`.

The two stages share 5% for validation and 5% for testing. Rounding keeps studies intact. See `processed Dataset/study_partitions.csv` for assignments. This custom research split reassigns some official test studies to training in the 100-study cohort. Metrics cannot be compared with official benchmark results. Study IDs do not establish patient independence.

## Architecture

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
| `Model_Preparation.sh` | Runs the full pipeline or selected stages. |
| `computer_vision.py` | Coordinates stages and exports four-view scores. |
| `train_ML.py` | Trains and saves ML.pth. |
| `ML.py` | Planned predictions. |

| CSV file | Contents |
| --- | --- |
| `cv_input.csv` | Four image paths and four mask paths per ID. |
| `cv_output.csv` | Reference descriptions per view. |
| `Input.csv` | Mammogram paths and age. |
| `Output.csv` | Reference findings and heatmap paths. |
| `processed_input.csv` | One row per ID with age, split and four views in `Images_Description` JSON. |
| `processed_output.csv` | One row per ID with reference results and four sets of bounding boxes in `Heatmaps_Description` JSON. Boxes use original image coordinates. |
