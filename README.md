# Mammogram Analysis — Python

## Architecture (planned)

```mermaid
flowchart TD
    subgraph P3["3. Computer_Vision_Model_Preparation/"]
        A3["Four mammogram views + verified descriptions"] --> B3["train_computer_vision.py"]
        B3 --> C3["computer_vision_model.pth"]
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
| `computer_vision.py` | Loads computer_vision_model.pth, describes the processed current/available prior images and generates processed_input.csv and processed_output.csv. |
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
| `train_computer_vision.py` | Trains an image-to-description model using four mammogram views (L-CC, R-CC, L-MLO, R-MLO) and their verified descriptions. Uses the same image preprocessing as the first pipeline. |

**Input:** four-view mammograms paired with verified descriptions (proposed Computer_Vision_Descriptions.csv, not yet available).

**Output:** `computer_vision_model.pth` and its required configuration/tokenizer.

The current Output.csv has structured findings but no free-text image descriptions. Verified structured labels may be converted to supported template descriptions instead of collecting free-text reports. Prior exams are processed as separate view groups; absent views remain explicitly missing.

Split by patient across all pipelines before fitting any model. Generate downstream ML training features using out-of-fold CV predictions or a separate CV-training cohort. Keep validation/test patients out of CV training and reference labels/heatmaps out of CV inputs. Preserve spatial information for localization. Research only.
