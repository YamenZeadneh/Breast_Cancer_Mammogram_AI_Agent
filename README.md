# Mammogram Analysis — Python

## Model Preparation (planned)

```mermaid
flowchart TD
    A["Datasets/ — Input.csv + Output.csv + images"] --> B["image_processing.py"]
    B --> C["processed_image_dataset/"]
    C --> D["computer_vision.py"]
    D --> E["processed_input.csv"]
    D --> F["processed_output.csv"]
    E --> G["machine_learning.py"]
    F --> G
    G --> H["Trained ML Model"]
    M["main.py"] -.-> B
    M -.-> D
    M -.-> G
```

## Model_Preparation/

| File | Purpose |
| --- | --- |
| `main.py` | Runs all three stages and manages generated folders and files. |
| `image_processing.py` | Reads Input.csv and Output.csv, processes their images and creates processed_image_dataset/ with updated paths. |
| `computer_vision.py` | Converts processed images into descriptions/features and generates processed_input.csv and processed_output.csv. |
| `machine_learning.py` | Matches the two CSVs by ID, trains on input features and verified output targets, evaluates and saves the model. |

## Generated files

- `processed_image_dataset/`: same structure as Datasets/ (Input.csv, Output.csv, Images/, Previous/, Heatmap/), with processed images, aligned annotations and updated paths.
- `processed_input.csv`: same fields as Input.csv, replacing current and previous image paths with descriptions/features; preserves ID, age and missing-prior value 0.
- `processed_output.csv`: same fields as Output.csv, replacing reference heatmap paths with descriptions/spatial features of the corresponding verified reference heatmaps, when available.
- Trained ML model and fitted feature encoder.

Output-side descriptions are training targets, never input features. Missing reference heatmaps stay unknown. Split by patient before fitting any learned stage; keep original Datasets/ unchanged.
