# Mammogram Analysis — Python

## Dataset scope

Development is limited to 100 VinDr-Mammo examinations (400 mammograms) because the project owner's current desktop computer is insufficient for the full dataset. Estimated raw subset size: 7–7.3 GB. See [dataset size and hardware limitations](Datasets/README.md).

## Architecture (planned)

```mermaid
flowchart TD
    subgraph P3["3. Computer_Vision_Model_Preparation/"]
        A3["cv_input.csv — ID + 8 image paths"] --> G3["image_processing.py — one image at a time"]
        G3 --> B3["train_computer_vision.py — image to description"]
        D3["cv_output.csv — ID + 8 descriptions"] --> B3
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
    subgraph P2["2. Model_Usage/"]
        U["User-friendly application — Input.csv fields"] --> UP["image_processing.py"]
        UP --> UC["computer_vision.py — image descriptions"]
        UC --> UM["ML model prediction"]
        UM --> UT["Text results — including heatmap descriptions before reconstruction"]
        UT --> UR["Heatmap Reconstruction"]
        UR --> UO["Display all Output.csv fields"]
        UT --> CP["Prior exam results if available"]
        CP --> UO
        CP --> LLM["LLM — textual analysis"]
        UT --> LLM
        U --> MH["Optional medical history — text"]
        U --> BR["Optional biopsy results — text"]
        MH --> LLM
        BR --> LLM
        LLM --> UA["Display integrated analysis to user"]
    end
    C3 --> G
    C3 --> UC
    K --> UM
```

## 1. Model_Preparation/

| File | Purpose |
| --- | --- |
| `Model_Preparation.sh` | Creates folders, loops over images, updates CSV paths and runs the Python stages in order; requires an already trained CV model. |
| `image_processing.py` | Receives one image and returns its processed version and coordinate transform. |
| `computer_vision.py` | Loads computer_vision_model.pth, describes the processed current/available prior images and reference heatmaps independently and generates processed_input.csv and processed_output.csv. |
| `machine_learning.py` | Matches both CSVs by ID, trains on input features and verified output targets (excluding Comparison, which is assembled by the application), evaluates and saves the model. |

### Generated files

- `processed_image_dataset/`: mirrors Datasets/ with processed images, aligned annotations and updated paths; created by Model_Preparation.sh.
- `processed_input.csv`: Input.csv with image paths replaced by descriptions/features; preserves ID, age and missing-prior value 0.
- `processed_output.csv`: Output.csv with reference heatmap paths replaced by descriptions/spatial features of verified reference heatmaps where available; these are targets, not CV inputs.
- Trained ML model and fitted feature encoder.

## 2. Model_Usage/

A user-friendly application that runs both trained models without retraining.

**Input form (Input.csv fields plus optional clinical text):**
- ID (automatically assigned locally).
- Four current mammograms: L-CC, R-CC, L-MLO, R-MLO.
- Four optional previous mammograms: prev_L-CC, prev_R-CC, prev_L-MLO, prev_R-MLO; missing images are represented as 0.
- Patience_Age (integer years, following the existing Input.csv convention).
- Medical_History: optional free text supplied by the user.
- Biopsy_Results: optional free text supplied by the user.

Medical_History and Biopsy_Results are application-only inputs passed to the LLM; they are not required for CV or ML training.

**Internal workflow:** preprocess each image using the shared image_processing.py; convert mammograms to descriptions using computer_vision.py and computer_vision_model.pth; use the trained ML model and fitted feature encoder to predict output fields; render heatmaps from predicted spatial descriptions, aligned with the original images. Pass ID through unchanged and age to the ML model; preserve missing-prior indicators. If previous images are provided, run the same analysis separately for the available prior exam and display its results alongside the current exam under Comparison. Do not invent missing prior views or prior age; mark unsupported outputs unavailable. No automatic change detection or temporal assessment is performed.

**Results screen (Output.csv):**
- ID
- L_Density, R_Density
- Masses, Calcifications
- L_BIRADS, R_BIRADS
- Comparison (previous exam results only, displayed alongside current results when previous images are provided; otherwise unavailable)
- L-CC_Heatmap, R-CC_Heatmap, L-MLO_Heatmap, R-MLO_Heatmap (display the generated images and retain their paths)

**LLM analysis:** send the ML results (density, masses, calcifications, BI-RADS, and the four predicted heatmap descriptions before Heatmap Reconstruction), available prior-exam results, age, and optional medical history and biopsy results as text. The LLM synthesizes an analysis for the user, distinguishes model predictions from supplied clinical findings, indicates missing information and limitations, and does not invent biopsy findings or independently diagnose cancer. Display the analysis alongside the structured results and rendered heatmaps. Keep sensitive data local or de-identified before any external processing; the LLM provider/model is not yet selected.

The interface hides internal CSV processing and model details from the user. Predictions are research-only, not a clinical diagnosis; unsupported outputs are marked unavailable. Do not overwrite reference dataset labels. GUI framework is not yet selected.

## 3. Computer_Vision_Model_Preparation/

An independent training pipeline, run before Model_Preparation when a new CV model is needed.

| File | Purpose |
| --- | --- |
| `train_computer_vision.py` | Trains an image-to-description model on mammogram images and reference heatmap images paired with their own descriptions. Uses the corresponding image preprocessing and processes each image independently or masks cross-image access to prevent target leakage. |

**Input:** [cv_input.csv](Datasets/cv_input.csv) (ID + four mammogram paths + four heatmap paths) and [cv_output.csv](Datasets/cv_output.csv) (ID + eight corresponding verified descriptions), matched by ID. Both files initially contain headers and documentation only.

**Output:** `computer_vision_model.pth` and its required configuration/tokenizer.

Each mammogram and each reference heatmap is mapped to its own description. Heatmap descriptions should encode spatial coordinates and region geometry for later rendering in Model_Usage; ordinary text alone cannot reconstruct the original heatmap exactly. Prior images may be described by the same mammogram encoder. Missing reference annotations remain unknown.

Split by patient across all pipelines before fitting any model. Generate downstream ML training features using out-of-fold CV predictions or a separate CV-training cohort. Keep validation/test patients out of CV training. Reference heatmaps may be inputs only to their own image-to-description task, never to mammogram description or downstream diagnostic input features. Preserve spatial information for localization. Research only.
