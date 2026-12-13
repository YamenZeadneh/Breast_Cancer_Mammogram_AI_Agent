# Mammogram Analysis — Python

## Architecture (planned)

```mermaid
flowchart TD
    subgraph P3["3. Computer_Vision_Model_Preparation/"]
        A3["cv_input.csv — ID + 8 image paths"] --> E3["Match rows by ID and pair each image with its description"]
        D3["cv_output.csv — ID + 8 descriptions"] --> E3
        E3 --> F3["Split by patient"]
        F3 --> G3["image_processing.py — one image at a time"]
        G3 --> B3["train_computer_vision.py — image to description"]
        B3 --> H3["Validate and evaluate"]
        H3 --> C3["computer_vision_model.pth"]
    end
    subgraph P1["1. Model_Preparation/"]
        S["Model_Preparation.sh"] --> A["Datasets/ — Input.csv + Output.csv"]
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
    end
    C3 --> G
    K --> P2["2. Model_Usage/ — design deferred"]
    C3 --> P2
```

## 1. Model_Preparation/

| File | Purpose |
| --- | --- |
| `Model_Preparation.sh` | Creates folders, loops over images, updates CSV paths and runs the Python stages in order; requires an already trained CV model. |
| `image_processing.py` | Receives one image and returns its processed version and coordinate transform. |
| `computer_vision.py` | Loads computer_vision_model.pth, describes the processed current/available prior images and reference heatmaps independently and generates processed_input.csv and processed_output.csv. |
| `machine_learning.py` | Matches both CSVs by ID, trains on input features and verified output targets, evaluates and saves the model. |

### Generated files

- `processed_image_dataset/`: mirrors Datasets/ with processed images, aligned annotations and updated paths; created by Model_Preparation.sh.
- `processed_input.csv`: Input.csv with image paths replaced by descriptions/features; preserves ID, age and missing-prior value 0.
- `processed_output.csv`: Output.csv with reference heatmap paths replaced by descriptions/spatial features of verified reference heatmaps where available; these are targets, not CV inputs.
- Trained ML model and fitted feature encoder.

## 2. Model_Usage/

Design deferred.

## 3. Computer_Vision_Model_Preparation/

An independent training pipeline, run before Model_Preparation when a new CV model is needed.

| File | Purpose |
| --- | --- |
| `train_computer_vision.py` | Trains an image-to-description model on mammogram images and reference heatmap images paired with their own descriptions. Uses the corresponding image preprocessing and processes each image independently or masks cross-image access to prevent target leakage. |

**Input:** [cv_input.csv](Datasets/cv_input.csv) (ID + four mammogram paths + four heatmap paths) and [cv_output.csv](Datasets/cv_output.csv) (ID + eight corresponding verified descriptions), matched by ID. Both files initially contain headers and documentation only.

**Output:** `computer_vision_model.pth` and its required configuration/tokenizer.

Each mammogram and each reference heatmap is mapped to its own description. Heatmap descriptions should encode spatial coordinates and region geometry for later rendering in Model_Usage; ordinary text alone cannot reconstruct the original heatmap exactly. Prior images may be described by the same mammogram encoder. Missing reference annotations remain unknown.

Split by patient across all pipelines before fitting any model. Generate downstream ML training features using out-of-fold CV predictions or a separate CV-training cohort. Keep validation/test patients out of CV training. Reference heatmaps may be inputs only to their own image-to-description task, never to mammogram description or downstream diagnostic input features. Preserve spatial information for localization. Research only.
