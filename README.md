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
    F --> G["computer_vision.py"]
    G --> H["processed_input.csv"]
    G --> I["processed_output.csv"]
    H --> J["machine_learning.py"]
    I --> J
    J --> K["Trained ML Model"]
    S -.-> G
    S -.-> J
```

## Model_Preparation/

| File | Purpose |
| --- | --- |
| `Model_Preparation.sh` | Creates the dataset structure, iterates over image paths, calls Python scripts, saves processed images/updated CSVs and runs the training stages in order. |
| `image_processing.py` | Receives one image and returns its processed version and coordinate transform; does not manage dataset folders or CSVs. |
| `computer_vision.py` | Reads processed_image_dataset/ and generates processed_input.csv and processed_output.csv from image descriptions/features. |
| `machine_learning.py` | Matches both CSVs by ID, trains on input features and verified output targets, evaluates and saves the model. |

## Generated files

- `processed_image_dataset/`: created by Model_Preparation.sh; mirrors Datasets/ (Input.csv, Output.csv, Images/, Previous/, Heatmap/) with processed images, aligned annotations and updated paths.
- `processed_input.csv`: same fields as Input.csv, replacing current and previous image paths with descriptions/features; preserves ID, age and missing-prior value 0.
- `processed_output.csv`: same fields as Output.csv, replacing reference heatmap paths with descriptions/spatial features of verified reference heatmaps, when available.
- Trained ML model and fitted feature encoder.

Output-side descriptions are training targets, never input features. Missing reference heatmaps stay unknown. Apply the corresponding spatial transforms to reference heatmaps and boxes without independently enhancing their intensities. Split by patient before fitting any learned stage; keep original Datasets/ unchanged.
