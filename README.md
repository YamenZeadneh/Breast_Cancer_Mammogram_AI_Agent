# Mammogram Analysis — Python

## Dataset scope

Development is limited to 100 VinDr-Mammo examinations (400 mammograms) because the project owner's current desktop computer is insufficient for the full dataset. Estimated raw subset size: 7–7.3 GB. See [dataset size and hardware limitations](Datasets/README.md).

## Architecture (planned)

```mermaid
flowchart TD
    subgraph CV["Computer_Vision_Model_Preparation"]
        paths["cv_input.csv"] --> prep["image_processing.py"]
        prep --> train["train_computer_vision.py"]
        labels["cv_output.csv"] -->|Match descriptions by ID and view| train
        train --> weights["computer_vision_model.pth"]
    end

    subgraph ML["Model_Preparation.sh"]
        inputs["Input.csv"] --> images["image_processing.py"]
        inputs -->|Age and missing prior indicators| features
        images --> describe["computer_vision.py"]
        describe --> features["processed_input.csv"]
        targets["Output.csv"] -->|Structured targets| outputs
        targets --> refs["image_processing.py - reference heatmaps only"]
        refs --> refcv["computer_vision.py"]
        refcv --> outputs["processed_output.csv"]
        features -->|Features| fit["machine_learning.py"]
        outputs -->|Targets only| fit
        fit --> model["Trained ML model and feature encoder"]
    end

    subgraph APP["Model_Usage - Final app"]
        user["Current and optional prior mammograms"] --> process["image_processing.py"]
        process --> vision["computer_vision.py"]
        vision --> desc["Image descriptions"]
        desc --> predict["ML prediction per exam"]
        age["Age when available"] --> predict
        predict --> results["Structured results and predicted heatmap descriptions"]
        results --> render["Heatmap reconstruction"]
        process -->|Coordinate transforms| render
        results --> llm["LLM analysis"]
        age --> llm
        context["Optional medical history and biopsy results"] --> llm
        results --> screen["Results, available prior comparison and analysis"]
        render --> screen
        llm --> screen
    end

    weights --> describe
    weights --> refcv
    weights --> vision
    model --> predict

    style CV fill:#fff2cc,stroke:#b8860b,color:#222
    style ML fill:#ffe6cc,stroke:#d98200,color:#222
    style APP fill:#f8cecc,stroke:#b85450,color:#222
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
- `processed_output.csv`: Output.csv with reference heatmap paths replaced by descriptions/spatial features of verified reference heatmaps where available; these are ML targets and must stay separate from mammogram features.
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

**Input:** [cv_input.csv](Datasets/cv_input.csv) (ID + four mammogram paths + four heatmap paths) and [cv_output.csv](Datasets/cv_output.csv) (ID + eight corresponding descriptions), matched by ID, view and image type. Both CSVs contain data.

**Output:** `computer_vision_model.pth` and its required configuration/tokenizer.

Each mammogram and each reference heatmap is mapped to its own description. Heatmap descriptions should encode spatial coordinates and region geometry for later rendering in Model_Usage; ordinary text alone cannot reconstruct the original heatmap exactly. Prior images may be described by the same mammogram encoder. Missing reference annotations remain unknown.

Split by patient across all pipelines before fitting any model. The current dataset provides study IDs without a stable patient key, so patient separation cannot be verified from these IDs alone. Generate downstream ML training features using out-of-fold CV predictions or a separate CV-training cohort. Keep validation/test patients out of CV training. Reference heatmaps may be inputs only to their own image-to-description task, never to mammogram description or downstream diagnostic input features. Preserve spatial information for localization. Research only.
