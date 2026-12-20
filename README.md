# Mammogram analysis with CBIS-DDSM and CMMD

## Dataset sources

The project uses two mammography collections hosted by **The Cancer Imaging Archive (TCIA)**:

- **[CBIS-DDSM](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY)** (Curated Breast Imaging Subset of DDSM; CC BY 3.0): digitized mammograms with pathology records, breast density, assessment categories, lesion categories, ROI masks and bounding boxes.
- **[CMMD](https://doi.org/10.7937/tcia.eqde-4b16)** (Chinese Mammography Database; CC BY 4.0): digital mammograms and side-specific clinical classification labels. The source has 5,202 DICOMs in 1,775 patient series; only labeled sides are eligible. The project uses the D1 and D2 subsets after excluding patients with duplicate images. See the [TCIA collection and duplicate notices](https://www.cancerimagingarchive.net/collection/cmmd/).

### Current dataset composition

| Cohort | Development image rows | Main test image rows | Patients in main split |
| --- | ---: | ---: | ---: |
| CBIS-DDSM | 2,394 | 593 | 1,534 |
| CMMD D1 | 1,764 | 442 | 1,023 |
| CMMD D2 | 1,224 | 304 | 748 |
| **Main total** | **5,382** | **1,339** | **3,305** |

A separate CBIS-DDSM follow-up set has **87 distinct processed images from 32 additional patients** (116 source records before deduplication); it is excluded from fitting. The current study therefore uses 6,721 main image rows plus 87 additional images. Main counts are image rows, not globally deduplicated images or independent patient observations; the main CBIS test has 589 distinct PNGs across 593 rows. Patient identifiers are source-specific. CMMD and the additional CBIS cohort are stored locally and are not bundled in Git.

## Inputs and outputs

### Model input

- One or more distinct processed **16-bit grayscale PNG mammograms of the same breast**, normally CC (craniocaudal) and MLO (mediolateral oblique). Left and right breasts are analyzed separately.
- Original DICOM images are converted to correctly oriented intensity order and resized proportionally to fit within 1024 × 1024, normalized and contrast-enhanced before inference.
- Image IDs or patient/side identifiers are optional ways to resolve the image paths. Pathology, clinical assessments, density labels and ROI annotations are not required as inference inputs.

### Ground-truth output (training and evaluation)

| Dataset | Reference labels |
| --- | --- |
| CBIS-DDSM | Per-image pathology list; **1** if any entry is malignant, otherwise **0** (benign or benign without callback). Density, mass/calcification annotations and verified lesion masks/boxes are auxiliary targets for earlier CV and region-training experiments. |
| CMMD D1/D2 | Clinical spreadsheet classification matched by patient ID and breast side; **1** malignant, **0** benign. The matching CC/MLO views share the side-level label. |

### Model output (prediction)

The current malignancy classifier outputs one decision score for the supplied views, the selected profile's threshold, and a binary decision (**Malignant** / **Nonmalignant**). Scores are uncalibrated, not probabilities. The current prediction interface does not produce a BI-RADS report, lesion coordinates, breast density predictions or diagnostic heatmaps. Masks supplied in the dataset are reference annotations, not generated model outputs.

[Data files and exact CSV/JSON fields](Datasets/README.md) · [Arabic discussion guide](README_AR.md) · [Run](#run) · [CBIS data contract](#cbis-data-contract) · [Model design](#model-design) · [Results](#results) · [Transfer experiment](#transfer-experiment)

This is a research prototype for binary malignancy classification in annotated mammograms, not a validated screening or clinical diagnostic system. Hybrid remains the default; combined CBIS and CMMD profiles are optional.

## Run

Run from the repository root in Bash. On Windows, PowerShell can launch the Bash wrapper. The local evaluation used Python 3.15.2, PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130 and an RTX 3050. These versions describe the measured environment. The requirements file does not pin a reproducible environment.

Install compatible PyTorch and TorchVision builds for your system, then install the remaining dependencies in the same environment.

```bash
python -m pip install -r requirements.txt
bash Model_Preparation.sh --processed --check
bash Model_Preparation.sh --predict 12
bash Model_Preparation.sh --evaluate
```

For prediction alone, the full dataset check is optional. The wrapper forwards arguments to `python files/computer_vision.py`. Add `--cpu` to inference commands to run without CUDA. Set `PYTHON_BIN` to select a specific interpreter.

| Task | Inputs | Effect |
| --- | --- | --- |
| `--predict 12` | Image index, matching PNGs, checkpoint and backbone weights | Resolves IDs 12 and 13, then reports one score, threshold and decision |
| `--predict PATH1 PATH2` | Processed PNGs of one breast, checkpoint and backbone weights | Uses exactly the supplied views without a label table |
| `--evaluate` | Matching processed snapshot, labels, saved weights | Evaluates the selected profile: 593 CBIS rows or 1,339 combined rows |
| `--processed` alone | Processed data and training dependencies | Retrains the earlier CV and ML pipeline and can replace its checkpoints |

```bash
bash Model_Preparation.sh --predict "processed Dataset/Images/R-CC/12.png" "processed Dataset/Images/R-MLO/13.png"
bash Model_Preparation.sh --predict 12 --profile blend
bash Model_Preparation.sh --evaluate --profile blend
```

Use processed 16-bit grayscale PNGs with the same preprocessing as the training set. In path mode, the caller must verify patient identity and side. An arbitrary screenshot or an 8-bit preview changes the intensity scale. In ID mode, the code groups available views by patient and side and checks partition consistency. A positive decision means the score meets or exceeds the profile's threshold. Raw scores are uncalibrated and cannot be interpreted as individual risk percentages.

## CBIS data contract

| Partition | Patients | Image rows | Role in hybrid and blend |
| --- | ---: | ---: | --- |
| Training | 1,093 | 2,154 | Five preassigned patient folds |
| Validation | 124 | 240 | Added to development with deterministic patient folds |
| Test | 317 | 593 | Excluded from fitting, reused for model comparisons |
| Total | 1,534 | 2,987 | Repository-specific split |

All views of a patient stay in one partition. The 1,217 development patients contribute 2,394 rows. The original validation partition no longer provides an independent estimate after refitting. The test set contains 589 distinct processed PNGs across 593 rows. Main results give each row equal weight. Repeated views from a patient are correlated.

| File | Responsibility |
| --- | --- |
| `Datasets/Input.csv` and `Output.csv` | Source image status, metadata and pathology records |
| `processed Dataset/cv_input.csv` | Image ID, patient, view, split, fold, source and processed paths, original dimensions and DICOM checksum |
| `processed Dataset/cv_output.csv` | Density, lesion counts and annotations including mask references and boxes |
| `processed Dataset/Images/` | PNGs grouped by view with JSON verification receipts |
| `processed Dataset/Heatmap/` | Source ROI masks used for annotation work. Seven images with unreliable alignment have classification labels only |
| `processed Dataset/processed_output.csv` | Binary malignancy target and pathology list. Target lookup checks patient and view against the ID |
| `processed Dataset/feature_cache/` | Regenerable tensors for training and cached comparisons |

The positive class indicates at least one malignant pathology entry for the image. Neither ROI masks nor pathology labels supply features to hybrid or blend. Source masks describe annotated lesions. They are not model-generated explanations. See [dataset operations](Datasets/README.md) for the downloader and source checks.

### From DICOM to model input

1. [cbis_pipeline.py](python%20files/cbis_pipeline.py) checks the source dimensions and grayscale interpretation. It downsizes proportionally with Lanczos to fit within 1024 × 1024 for this snapshot and reverses MONOCHROME1 intensity order.
2. [image_processing.py](python%20files/image_processing.py) normalizes the intensity range, adjusts midtones using the 5th, 50th and 99.5th percentiles, then enhances local detail. It maps 12 significant bits across a 16-bit PNG range.
3. [predict_breast.py](python%20files/predict_breast.py) resolves the requested views. [hybrid.py](python%20files/hybrid.py) verifies backbone hashes and extracts features directly from the PNGs.

## Model design

```mermaid
flowchart TD
    A["Processed views of one breast"] --> B["EfficientNet-B0 + ViT-S/14"]
    A --> C["Detail-enhanced ViT-S/14 + ViT-B/14"]
    B --> D["Reference model · 10 ridge heads"]
    B --> E["Enriched model · 22 ridge heads"]
    C --> E
    D --> F["Hybrid threshold"]
    D --> G["Mean of two scores"]
    E --> G
    G --> H["Blend threshold"]
```

### Frozen feature extractors

Sizes below are height × width. Each representation uses original and horizontally mirrored input. Mirroring creates another representation of the same image and does not increase the patient count.

| Extractor | Input | Heads |
| --- | --- | ---: |
| EfficientNet-B0 | Padded 1024 × 1024 and unpadded 768 × 384 | 4 |
| DINOv2 ViT-S/14 | 728 × 364 | 6 |
| Detail-enhanced ViT-S/14 | 840 × 420 | 6 additional |
| DINOv2 ViT-B/14 | 840 × 420 | 6 additional |

EfficientNet concatenates channel-wise spatial means, standard deviations and maxima into 3,840 values per representation. [vit_features.py](python%20files/vit_features.py) collects transformer outputs after blocks 6, 9 and 12. Each block contributes a class token and the mean, standard deviation and maximum of patch tokens. Three heads per orientation use the complete descriptor, patch summaries alone and class tokens alone. The detail branch constructs three channels from rescaled intensity and local residuals using 41 × 41 and 9 × 9 averaging windows.

### Fitting and threshold selection

1. [vit_candidate.py](python%20files/vit_candidate.py) assigns validation patients to folds using the SHA-256 digest of their patient ID modulo five. Existing training fold IDs are preserved.
2. Each fold fits feature means and standard deviations on its training rows. Standardized features are clipped to ±5, L2-normalized, averaged within patient, side and partition, then normalized again and scaled by the square root of feature dimension.
3. [breast_ensemble.py](python%20files/breast_ensemble.py) fits ridge regression to centered binary labels. Each held-out fold receives scores from heads fitted on the other four folds. Final heads use all development rows.
4. A second ridge fit combines out-of-fold scores. Negative coefficients are clipped to zero. The stacker excludes the scored fold when forming development scores, but shares first-stage predictions across fits. This is not fully nested cross-validation.
5. Hybrid maximizes `min(accuracy, sensitivity) + 0.1 × accuracy` over 161 development score quantiles from 0.25 through 0.65. Blend averages the reference and enriched scores. The saved blend folds shared weights into 22 heads. It requires positive gains in both development metrics over the reference and maximizes their product. Training stops if no threshold meets both conditions.

| Profile | Checkpoint under `processed Dataset/` | Saved threshold, rounded |
| --- | --- | ---: |
| Default hybrid | `hybrid.pth` | 0.011491 |
| Experimental blend | `blend_candidate.pth` | −0.011299 |

The implementation uses full precision from each checkpoint. Rebuilding may shift the cutoffs. Development scores also drive threshold selection, so they are optimistic estimates.

## Results

| Model on original test | TN | FP | FN | TP | Accuracy | Sensitivity | Specificity | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 244 | 105 | 52 | 192 | 73.52% | 78.69% | 69.91% | 0.812 |
| Blend | 241 | 108 | 48 | 196 | 73.69% | 80.33% | 69.05% | 0.816 |

Accuracy counts all correct decisions divided by 593. Sensitivity divides true positives by 244 malignant rows. Specificity divides true negatives by 349 nonmalignant rows. ROC AUC measures ranking across thresholds, counting tied positive-negative pairs as half a win.

Blend detected four more malignant rows and produced three more false positives, a net gain of one correct decision. Its direct PNG evaluation matched the cached confusion matrix. Several candidates were compared on this split. For fixed predictions, 10,000 paired patient bootstrap draws gave 95% intervals of −2.01 to +2.37 percentage points for accuracy change and −1.29 to +4.76 for sensitivity change. Both include zero and omit model selection uncertainty. Hybrid remains the default.

### Additional same-source evaluation

After freezing the blend, we scored 32 previously unused CBIS-DDSM patients. The additional set is separate from the main split. [check_additional.py](python%20files/check_additional.py) checks patient IDs and image hashes against the main cohort, groups 116 records by PNG digest and merges pathology entries for identical images. A single malignant entry makes the image positive.

| Unit | Model | Correct | Malignant detected | False positives | ROC AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Unique image | Hybrid | 66/87 (75.86%) | 32/40 (80%) | 13 | 0.873 |
| Unique image | Blend | 68/87 (78.16%) | 34/40 (85%) | 13 | 0.884 |
| Breast | Hybrid | 34/47 (72.34%) | 16/20 (80%) | 9 | 0.846 |
| Breast | Blend | 35/47 (74.47%) | 17/20 (85%) | 9 | 0.861 |

Breast-level evaluation groups by patient and side, uses the maximum binary label and averages scores. These are separate denominators. The sample is small and comes from the same collection. A stronger next evaluation would lock the checkpoint and threshold before testing at a different site.

## Reproduction

The standard four-stage command builds the earlier CV and ML models. To rebuild hybrid and blend, use the scripts below in order. These commands replace the corresponding local checkpoints. Preserve any checkpoint needed for an exact historical comparison.

- Hybrid needs the bundled ImageNet backbone and [ViT-S/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) in `.torch/hub/checkpoints/`. The ViT-S SHA-256 is `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`.
- Blend additionally needs [ViT-B/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) in that directory. The expected SHA-256 is `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`. This large backbone, the experimental checkpoint, additional images and caches stay local.

```bash
python "python files/vit_candidate.py"
python "python files/train_blend.py"
python "python files/compare_blend.py"
```

The comparison uses cached features for the matching snapshot. For a direct check use the evaluation commands above. If a hash or snapshot check fails, verify the images, JSON receipts, tables and matching weights before regenerating features. Do not mix checkpoints and caches from different snapshots.

With the local source metadata available, the first command below downloads and processes the additional cases. Skip it when the verified additional set is already present.

```bash
python Datasets/Sources/additional_test.py
python "python files/check_additional.py" --model hybrid.pth
python "python files/check_additional.py" --model blend_candidate.pth
```

### Earlier pipeline

```bash
bash Model_Preparation.sh --check-tables
bash Model_Preparation.sh --only ml --check
bash Model_Preparation.sh --only ml
python "python files/breast_ensemble.py" --evaluate
python "python files/audit_malignancy.py"
```

The ML stage refits the baseline and balanced heads. The baseline uses out-of-fold CV predictions for ML training. The audit checks partition overlap, downweights duplicate images and bootstraps patients. The full source pipeline supports `--delete-originals` for verified conversions. This deletes source DICOMs. Keep PNG receipts and use the processed mode when originals have been released.

## Earlier malignancy results

The previous balanced checkpoint is [breast_ensemble.pth](processed%20Dataset/breast_ensemble.pth). The model averages scores from four image representations. It uses no ROI annotations or pathology as inputs at inference. It pools all available views from the same patient and side, so a score can depend on more than one view. Metrics below count individual image labels. They do not describe patient-level outcomes.

| Test metric | Six-score baseline | Multiview ensemble |
| --- | ---: | ---: |
| Accuracy | 55.6% | **72.5%** |
| Balanced accuracy | 51.6% | **72.3%** |
| Sensitivity | 28.7% | 70.9% |
| Specificity | 74.5% | 73.6% |
| ROC AUC | 0.529 | 0.785 |
| F1 | 34.7% | 68.0% |
| Missed malignant images | 174 | 71 |
| False positives | 89 | 92 |

The ensemble classified 430 of 593 images correctly, including 173 of 244 malignant images. A 5,000-sample patient bootstrap gave a 95% accuracy interval of 67.5–77.5%. The 593 images include 589 distinct PNGs. Giving each distinct PNG equal total weight yielded 72.5% accuracy. No patient, original checksum or processed image checksum crossed partitions.

The encoder uses frozen ImageNet weights. Each view supplies 3,840 features from the spatial mean, standard deviation and maximum. Training-only standardization precedes same-breast pooling. The four representations use 1024-pixel padded images and 768 × 384 images without padding, each with and without mirroring. Model selection combines five patient-grouped out-of-fold AUCs pooled across training images with validation AUC. The threshold uses held-out training and validation scores. The score is uncalibrated.

| Development evaluation | Accuracy | Balanced accuracy | ROC AUC |
| --- | ---: | ---: | ---: |
| Training folds, out of fold | 72.3% | 72.4% | 0.797 |
| Validation | 71.7% | 72.1% | 0.835 |

The baseline and an intermediate model were evaluated on this test set before the final experiment. The intermediate model reached 67.3% accuracy. The comparison is exploratory and needs independent validation. The score is unsuitable for clinical decisions.

## Additional operating points · 17 December 2026

Use `--profile balanced` for the previous default. Two optional profiles share [development_refit.pth](processed%20Dataset/development_refit.pth). They use the original four frozen EfficientNet representations with normalization and ridge heads refitted on all 2,394 development images. The former validation patients are part of this fit. They no longer provide independent validation. A deterministic patient hash assigns those patients to folds. Test patients stay outside all fits.

| Profile | Accuracy | Balanced accuracy | Sensitivity | Specificity | Missed malignant | False positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced | 72.5% | 72.3% | 70.9% | 73.6% | 71 | 92 |
| sensitivity | 71.5% | 71.9% | 74.2% | 69.6% | 63 | 106 |
| equal-cost | 73.0% | 72.0% | 66.0% | 77.9% | 83 | 77 |

Both refit profiles have test ROC AUC 0.787. The sensitivity profile uses an out-of-fold threshold balancing sensitivity and specificity. The equal-cost profile uses the midpoint of a sigmoid fitted to out-of-fold scores. Its Brier score was 0.185 on this annotated cohort. The terminal displays raw model scores. They do not estimate individual clinical risk.

The equal-cost profile classified three more images correctly but missed twelve additional malignant images. Its paired 95% bootstrap interval for accuracy change spans −2.05 to +3.12 percentage points. The sensitivity profile detected eight more malignant images with fourteen additional false positives. Its sensitivity difference interval spans +0.74 to +6.61 points. These exploratory intervals use 5,000 patient-level resamples and do not adjust for repeated experiments.

```bash
bash Model_Preparation.sh --predict 12 --profile sensitivity
bash Model_Preparation.sh --evaluate --profile equal-cost
python "python files/compare_profiles.py"
```

Run the balanced evaluation above first to populate its feature cache. To regenerate only the optional checkpoint, run `python "python files/refit_development.py"`. The ordinary ML stage leaves this separate checkpoint unchanged.

### Other research trials

| Candidate | Test accuracy | Sensitivity | ROC AUC |
| --- | ---: | ---: | ---: |
| EfficientNet and DenseNet | 71.3% | 67.6% | 0.790 |
| Equal-weight fusion including ConvNeXt | 69.6% | 74.6% | 0.788 |
| Stacking with auxiliary spatial supervision | 71.7% | 66.0% | 0.782 |

These candidates did not improve both accuracy and sensitivity. Their code is included for research. Their weights and feature caches are local only. For the three-backbone trial run `python "python files/joint_ridge.py"` then repeat with `--evaluate`. For spatial stacking, first run `spatial_features.py` and `spatial_head.py` in the same script directory, then add `--stack` to both joint ridge commands. These experiments require extra disk space and download torchvision weights. The main inference commands require neither of those extra backbones.

## Baseline results · 16 December 2026

The patient-grouped subset has 2,987 images from 1,534 patients. Training uses 2,154 images across five folds. Validation uses 240 images. Testing uses 593 images from 317 patients. Seven images contribute classification labels only because their masks could not be registered reliably. The split is specific to this repository.

| Image-level task | Test result |
| --- | --- |
| Density | 386/593 correct · 65.1% accuracy · 66.9% balanced accuracy · 64.2% macro F1 |
| Calcification presence | 160/259 detected · 119 false positives |
| Mass presence | 209/334 detected · 101 false positives |
| Malignancy | 55.6% accuracy · 28.7% sensitivity · 74.5% specificity · 44.0% precision · 34.7% F1 · 0.529 ROC AUC |

| Actual label | Predicted nonmalignant | Predicted malignant |
| --- | ---: | ---: |
| Nonmalignant | 260 | 89 |
| Malignant | 174 | 70 |

The six-score classifier missed 174 of 244 malignant images. Always predicting nonmalignant would achieve 58.9% accuracy. The baseline took 48 min 23 s on an RTX 3050 including preprocessing. CV selected epoch 6 and ML selected epoch 11.

## Data attribution

Sawyer-Lee, R., Gimenez, F., Hoogi, A., & Rubin, D. (2016). [CBIS-DDSM](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY). The Cancer Imaging Archive. [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Changes include patient grouping, resizing, contrast processing, binary ROI conversion and verified mask alignment where available. See the [source collection](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) and [dataset paper](https://doi.org/10.1038/sdata.2017.177).

The bundled DINOv2 ViT-S/14 weights are from [Meta AI](https://github.com/facebookresearch/dinov2) under the [Apache 2.0 license](.torch/hub/checkpoints/DINOv2-LICENSE.txt).

## Paired CBIS experiment

Run `bash Model_Preparation.sh --predict 12 --profile paired` or `bash Model_Preparation.sh --evaluate --profile paired`. The local checkpoint uses both ViT backbones. Reproduction requires the cached blend features and blend checkpoint. Run `python "python files/paired_trial.py"` after the blend training script. It imports cohort ordering from `kernel_trial.py`.

The new heads use the mean feature vector of the original and horizontally mirrored input before standardization. We compared three stacking penalties and four blend proportions using patient-grouped development scores. The selected model used only the paired heads and penalty 0.04. Threshold and configuration selection both reuse these development scores.

On the original 593 CBIS test rows, paired classified 446 correctly and detected 204 of 244 malignant rows. Accuracy was 75.21%, sensitivity 83.61%, specificity 69.34% and ROC AUC 0.825. The cached confusion matrix was [[242,107],[40,204]]. Against blend, paired bootstrap 95% intervals were -0.51 to +3.64 percentage points for accuracy and +0.78 to +6.64 for sensitivity. Repeated test comparisons and model selection limit interpretation. Hybrid remains the default.

On the previously examined additional 87 images, paired achieved 67/87 correct (77.01%), 32/40 sensitivity (80%) and AUC 0.903. Blend achieved 68/87 and 34/40. The joint improvement did not replicate. These images were scored directly with the frozen threshold.

## Separate CMMD experiment

Cui C, Li L, Cai H, Fan Z, Zhang L, Dan T, Li J, Wang J (2021). [The Chinese Mammography Database (CMMD)](https://doi.org/10.7937/tcia.eqde-4b16). The Cancer Imaging Archive, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Local changes include matching side-specific clinical records, resizing, contrast processing, duplicate exclusion and patient partitioning. See the [source and duplicate notices](https://www.cancerimagingarchive.net/collection/cmmd/).

Install `requests` and the project dependencies. Run each command from the project root. Archives and derived artifacts stay under the ignored `Datasets/CMMD` directory.

```bash
python Datasets/Sources/cmmd.py
python Datasets/Sources/cmmd_prepare.py
python "python files/cmmd_features.py"
python "python files/cmmd_fit.py"
```

The source has 5,202 DICOMs in 1,775 patient series. We verified archive contents and identifiers and kept the original archives. Side-specific labels were available for 3,744 images covering 1,872 breasts. Unmatched sides were left unlabeled. Four patients with duplicate images were excluded from analysis before splitting. We restricted the first experiment to D1 to avoid a near-single-class D2 cohort. The benchmark includes 2,206 image rows. A fixed hash ordering selects every fifth patient for test. Neither CBIS checkpoints nor the primary CBIS dataset are updated by these commands.

### CMMD D1 results

The 1,764 development views were used to fit ten equally weighted ridge heads on frozen Hybrid features. Patient-grouped out-of-fold predictions determined the cutoff. Run `python "python files/cmmd_fit.py" --evaluate` to reuse the local D1 checkpoint and cache. This command compares both checkpoints on the same 442 images from 221 breasts in 205 test patients.

| Model | Accuracy | Sensitivity | Specificity | False positives | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| CBIS Hybrid transferred directly | 56.11% | 38.32% | 72.81% | 62 | 0.637 |
| D1 refit | 64.71% | 70.09% | 59.65% | 92 | 0.693 |

Both views of each breast share one label and prediction. D1 refitting detected 75 of 107 malignant breasts versus 41 before refitting, with 46 versus 31 false positives. The D1 checkpoint stays separate. These results cannot be compared directly with accuracy on the CBIS test set.

## Combined CBIS-DDSM and CMMD training

The optional `merged` profile fits one image-only classifier across both datasets. It combines shared ridge heads and a multi-task branch with shared and collection-specific coefficients. An image-only ridge classifier routes the breast to a CBIS or CMMD normalization and score offset. The final decision compares the combined margin with zero. These margins are not calibrated probabilities. All images from a patient stay in the same partition. The source identifier is used to build folds, supervise the routing head, assign weights during training and report subgroup metrics. A prediction requires only the processed images of one breast.

| Source | Development patients | Development images | Test patients | Test images |
| --- | ---: | ---: | ---: | ---: |
| CBIS-DDSM | 1,217 | 2,394 | 317 | 593 |
| CMMD D1 | 818 | 1,764 | 205 | 442 |
| CMMD D2 | 598 | 1,224 | 150 | 304 |
| Total | 2,633 | 5,382 | 672 | 1,339 |

The manifest in `processed Dataset/feature_cache/merged/manifest.json` links the existing PNGs without moving or duplicating them. CBIS preserves its assigned test set and uses training plus former validation patients for development. The separate 32-patient CBIS cohort stays outside this fit. Both CMMD subsets use only sides with a matching label. Patients with duplicate PNGs were excluded before taking every fifth patient in a deterministic hash ordering within each subset for testing. Patient IDs are source-specific. Hash checks can detect identical images but cannot prove person-level independence between collections.

### Training and evaluation

The simple pooling baseline averages ridge heads trained on both datasets with equal row weights. Alternative heads subtract the development-fold mean label within each subgroup and give D2 rows one quarter weight. D2 is almost entirely malignant. The experiments compare paired feature averages and separately encoded orientations. The stacker uses development predictions from five folds grouped by patient. The operating point rewards accuracy and sensitivity and imposes development specificity floors on CBIS and D1. The model comparison uses development scores for selection, so these scores are exploratory. The test data have been reused across project iterations.

```bash
bash Model_Preparation.sh --evaluate --profile merged
bash Model_Preparation.sh --predict 12 --profile merged
python "python files/evaluate_merged.py"
python "python files/verify_merged.py" --hash
```

The evaluation command uses cached features. Prediction reads PNGs directly. Numeric IDs refer to CBIS. For CMMD, provide a matching identifier and side in the form `CMMD/D1-NNNN/L` or `CMMD/D2-NNNN/R`. Direct paths must belong to the same patient and side. The comparison script also scores the simple pool and a reference that uses Paired for CBIS and the original D1 checkpoint for CMMD. The latter is a comparison of two separate models, not a single deployable score. Its overall AUC is omitted.

### Rebuild from existing local features

Prepare the CBIS blend features and both CMMD source indexes first. The following commands recreate the local joint model. The merged fusion checkpoint is included. Image caches, other experimental checkpoints and the ViT-B backbone are local. Download the ViT-B weights linked above for prediction. Existing checkpoints under the same experimental names are overwritten.

```bash
python "python files/cmmd_features.py"
python "python files/cmmd_features.py" --d2
python "python files/cmmd_features.py" --extra
python "python files/cmmd_features.py" --d2 --extra
python "python files/merged_data.py" --cache
python "python files/merged_data.py" --cache --extra
python "python files/train_merged.py" pool joint full
python "python files/merged_views.py"
python "python files/merged_views.py" --extra
python "python files/select_merged.py" --full --diverse --freeze
python "python files/merged_adapt.py"
python "python files/fuse_merged.py"
```

### Combined evaluation

The final profile reads `processed Dataset/merged_fused_candidate.pth`. The adaptive branch estimates feature statistics for each collection within each training fold. Its ridge kernel gives half the similarity weight to shared features and half to features from the same collection. D2 rows receive 0.35 weight in that branch. The shared branch uses 0.25 for D2 in its adjusted heads and stacker. Both use the same frozen encoders. The fusion step selects weights and offsets separately for each collection using development predictions, with sensitivity and specificity floors for CBIS and D1. The direct prediction threshold of zero applies after these offsets. The source classifier was trained only on these two datasets. Its routing on an unknown collection is unvalidated.

| Model on 1,339 test rows | Correct | Sensitivity | Specificity | False positives |
| --- | ---: | ---: | ---: | ---: |
| Simple pooling | 970 (72.44%) | 543/758 (71.64%) | 73.49% | 154 |
| Separate Paired and D1 | 966 (72.14%) | 586/758 (77.31%) | 65.40% | 201 |
| First shared stack | 958 (71.55%) | 610/758 (80.47%) | 59.90% | 233 |
| Merged fusion | 969 (72.37%) | 608/758 (80.21%) | 62.13% | 220 |

| Test subset | Separate accuracy | Merged accuracy | Separate sensitivity | Merged sensitivity |
| --- | ---: | ---: | ---: | ---: |
| CBIS | 75.21% | 74.03% | 83.61% | 83.61% |
| CMMD D1 | 64.71% | 64.25% | 70.09% | 74.77% |
| CMMD D2 | 76.97% | 80.92% | 77.33% | 81.33% |
| CMMD combined | 69.71% | 71.05% | 74.32% | 78.60% |

The gain over separate models was three additional correct image rows, with 22 additional true positives and 19 additional false positives. The accuracy gain was concentrated in D2, which had only four nonmalignant test rows. The paired patient bootstrap with 5,000 draws gave 95% intervals of -1.66 to +2.19 percentage points for accuracy change and +0.66 to +5.38 for sensitivity change against the separate models. These intervals omit repeated model comparisons. After observing the first shared stack's results, we explored an adaptive model and selected its settings from development predictions. The test comparison is exploratory. Simple pooling had one more correct row than the fusion but missed 65 additional malignant rows.

On the separate, previously examined 87-image CBIS subset, the merged model detected 34/40 positives and classified 67/87 rows correctly, versus 32/40 and 67/87 for Paired. The main test report used saved features. Direct PNG checks reproduced the decisions for one breast from each of CBIS, D1 and D2. All 6,721 PNG hashes were checked. Use `python "python files/check_additional.py" --model merged_fused_candidate.pth` for the separate cohort.

## Enhanced joint model with per-source checks

Use the `enhanced` profile to compare the fixed joint model with collection-specific refinements. `merged` still loads the original fusion. The profile uses the same CBIS and CMMD development and test partitions as the merged experiment.

```bash
bash Model_Preparation.sh --evaluate --profile enhanced
bash Model_Preparation.sh --predict 12 --profile enhanced
bash Model_Preparation.sh --predict CMMD/D1-0001/R --profile enhanced
python "python files/source_compare.py"
python "python files/verify_enhanced.py"
```

The candidate combines the frozen merged margin with ridge heads trained within each collection. The same image-only routing classifier selects the branch at inference. On CBIS the selected branch averages original and mirrored features. On CMMD it adds descriptors from the largest connected foreground region, with contrast rescaling, and absolute differences from the mean feature vector of the same breast. The foreground heuristic uses grayscale values alone and can miss tissue. The resulting score is uncalibrated.

Each collection must improve both image accuracy and sensitivity relative to the matching development predictions of Merged. The selection code rejects ties and uses a specificity floor of 53% for D1 during development. That constraint does not guarantee test specificity. All choices were fixed before evaluating this candidate. Reuse of the same test patients in previous experiments limits the strength of these comparisons.

| Test source | Model | Accuracy | Sensitivity | Specificity | ROC AUC | FN | FP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CBIS | Merged | 439/593 (74.03%) | 204/244 (83.61%) | 67.34% | 0.823 | 40 | 114 |
| CBIS | Enhanced | 452/593 (76.22%) | 210/244 (86.07%) | 69.34% | 0.846 | 34 | 107 |
| CMMD | Merged | 530/746 (71.05%) | 404/514 (78.60%) | 54.31% | 0.734 | 110 | 106 |
| CMMD | Enhanced | 542/746 (72.65%) | 428/514 (83.27%) | 49.14% | 0.750 | 86 | 118 |

CMMD D1 accuracy held at 64.25% while sensitivity rose from 74.77% to 80.37%. D2 accuracy rose from 80.92% to 84.87% and sensitivity from 81.33% to 85.33%. D2 has only four negative test images. All 12 extra correct CMMD classifications came from D2. The increase of 12 false positives occurred in D1.

When counting each breast once, CBIS accuracy rose from 74.78% to 76.85% and sensitivity from 83.57% to 86.43% (121/140 positives detected). On CMMD each breast has two views with matching labels. The percentages were unchanged by aggregation (214/257 positives detected). Breast labels use the maximum image label and predictions use the mean margin on that side.

Paired patient bootstrap 95% intervals across 5,000 draws, in percentage points, were [-0.68, 5.16] for CBIS accuracy and [-1.53, 6.77] for CBIS sensitivity. CMMD intervals were [-1.63, 4.81] for accuracy and [1.56, 7.88] for sensitivity. Only the CMMD sensitivity interval excludes zero. New independent patients are needed to test generalization.

### Rebuild the candidate

Start from the local merged training caches, including the adaptive and diverse development scores and the merged fusion checkpoint. The following commands regenerate the additional features and candidate. The local checkpoint is `processed Dataset/source_candidate.pth`. The full PNG verification command above recomputes features for the 1,339 test rows.

```bash
python "python files/focus_features.py"
python "python files/source_heads.py"
python "python files/source_heads.py" --lam 0.2
python "python files/source_heads.py" --lam 4.0
python "python files/source_heads.py" --focus
python "python files/source_select.py" --focus --multi --freeze
```

### Direct verification and additional CBIS cases

Re-encoding all 1,339 test PNGs produced zero decision differences relative to the cached evaluation. The additional 87-image CBIS cohort showed a different pattern. Both profiles correctly classified 67 images. Enhanced detected 32/40 malignant images versus 34/40 for Merged, and false positives fell from 14 to 12. The joint gains did not replicate on this small previously assessed cohort. Run `python "python files/check_additional.py" --model source_candidate.pth` to reproduce this check.

## Follow-up experiments after Enhanced

All comparisons below use the original fixed 593 CBIS and 746 CMMD test rows. The rule requires higher accuracy and sensitivity separately in both sources. Fewer false positives in both is an additional preference. Positive counts refer to images. We left Enhanced unchanged.

| Experiment | CBIS correct | CBIS TP | CBIS FP | CMMD correct | CMMD TP | CMMD FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Enhanced | 452 | 210 | 107 | 542 | 428 | 118 |
| Local contrast, layer descriptors and logistic heads | 452 | 208 | 105 | 538 | 424 | 118 |
| Regional pooling | 451 | 209 | 107 | 538 | 424 | 118 |
| Joint attention, three seeds | 451 | 209 | 107 | 538 | 428 | 122 |
| Majority-fold requirement | 451 | 209 | 107 | 538 | 428 | 122 |

The regional branch uses a 26 by 13 grid of DINOv2 features. Only the fitting folds of the CBIS development set supplied localization boxes. The joint branch combined localization and classification supervision with three random initializations. The final rule required joint gains on at least three of five development folds for each source and fewer false positives per source across the development folds. It passed development but failed on test. Repeated comparisons make these test observations exploratory. Avoid fitting thresholds to those results. A new independent cohort is needed to evaluate future changes without selection bias.

Reproduce the local comparisons after rebuilding the merged and enhanced feature caches. The following optional commands only write research artifacts. Run the precision selection variants in sequence if comparing successive trials. The reference checkpoint is `source_candidate.pth`.

```bash
python "python files/focus_features.py" --texture
python "python files/precision_heads.py"
python "python files/precision_heads.py" --layers
python "python files/precision_heads.py" --texture
python "python files/precision_select.py" --layers --texture --freeze
python "python files/region_features.py"
python "python files/train_regions.py"
python "python files/precision_select.py" --layers --texture --regions --freeze
python "python files/multi_region.py"
python "python files/multi_region.py" --cache
python "python files/stable_select.py"
python "python files/stable_select.py" --robust
python "python files/source_compare.py" robust_candidate.pth source_candidate.pth
```

## Transfer experiment

The optional local `transfer` profile keeps the Enhanced CBIS branch and the new CMMD branch. The default remains `hybrid`. This combination was chosen after inspecting multiple test results. All internal comparisons below are exploratory. Thresholds were chosen on development predictions. A fresh evaluation cohort is needed to confirm any gain.

| Source and profile | Images | Accuracy | Sensitivity | Specificity | AUC | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| CBIS Enhanced and Transfer | 593 | 76.22% | 86.07% | 69.34% | .846 | 107 | 34 |
| CMMD Enhanced | 746 | 72.65% | 83.27% | 49.14% | .750 | 118 | 86 |
| CMMD Transfer | 746 | 74.80% | 85.21% | 51.72% | .779 | 112 | 76 |
| Combined Transfer | 1,339 | 75.43% | 85.49% | 62.31% | .822 | 219 | 110 |

CMMD includes 373 breasts. False positives fell from 59 to 56 breasts and false negatives from 43 to 38. Paired patient bootstrap 95% intervals in percentage points include zero for accuracy (-0.007 to +4.53) and sensitivity (-0.41 to +4.60). All six fewer false-positive images were in D1. D2 had just four negative images.

```bash
bash Model_Preparation.sh --evaluate --profile transfer
bash Model_Preparation.sh --predict 12 --profile transfer
bash Model_Preparation.sh --predict CMMD/D1-0001/R --profile transfer
python "python files/verify_merged.py" --transfer
```

We fine-tuned the last ViT-S/14 transformer block and final normalization for five epochs on five patient folds and refit on all development images. A second run upweighted training false positives by 1.65 and false negatives by 1.45 after epochs 1 and 3. Standalone out-of-fold AUCs (CBIS, CMMD) were .799 and .707 for plain tuning, .796 and .697 for reweighting. The ensemble also uses frozen global and local [GMIC](https://github.com/nyukat/GMIC) sample model 1 features with custom resizing and crop selection. These results measure the ensemble, not individual contributions.

The joint transfer candidate missed one extra malignant CBIS image with unchanged FP. A three-class patch classifier used verified development boxes with consistent image pathology on 2,376 CBIS images. Its fusion reduced development errors but yielded 111 FP and 37 FN on CBIS test, so neither new CBIS branch was retained.

### Reproduce from the existing Enhanced, region and multi-region caches

The scripts require local checkpoints, processed images and the exact development snapshot. Review the original providers' terms before downloading. The Transfer checkpoint is included. Fetch GMIC from the provider and install the ViT-B weights before prediction. CMMD images, additional CBIS images and feature caches stay local.

```bash
python Datasets/Sources/research_assets.py
python "python files/tune_cache.py"
python "python files/finetune_last.py" --plain
python "python files/finetune_last.py"
python "python files/mammo_transfer.py"
python "python files/transfer_train.py" --cache
python "python files/stable_select.py" --transfer --robust
python "python files/train_regions.py" --lesion
python "python files/stable_select.py" --transfer --robust --lesion
python "python files/stable_select.py" --compose
python "python files/source_compare.py" transfer_candidate.pth source_candidate.pth
```

### Historical external check (removed dataset)

MIAS was used only in an earlier external evaluation; it is no longer part of the active project dataset or download/evaluation workflow and is excluded from all current counts above. The results below are retained to document the observed generalization failure.

[Full MIAS v1.21](https://www.repository.cam.ac.uk/handle/1810/250394) was excluded from fitting and threshold selection. There were 322 single-view images from 161 pairs, including 52 malignant, 63 benign and 207 normal images. No processed PNG hashes matched the project cohort. Cross-dataset identity cannot be checked with a shared patient key. Orientation was inferred from film layout and side.

Enhanced and final Transfer both detected 52/52 malignant images but flagged 260/270 negatives (19.25% accuracy, 3.70% specificity, .602 AUC). On the 115 abnormal images alone they flagged 60/63 benign images (47.83% accuracy, .535 AUC). The intermediate joint transfer model flagged 258/270 negatives overall and 59/63 benign images. These results show poor external discrimination and excessive false alarms. Do not use these models for clinical decisions.
