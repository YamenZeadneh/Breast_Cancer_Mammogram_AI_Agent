# Mammogram analysis with CBIS-DDSM

[دليل المناقشة بالعربية](README_AR.md) · [Run](#run) · [Data contract](#data-contract) · [Model design](#model-design) · [Results](#results) · [Reproduction](#reproduction) · [Earlier experiments](#earlier-malignancy-results)

This repository studies binary malignancy classification in annotated mammograms. The default **hybrid** model and experimental **blend** model produce a shared score for the supplied views of one breast. The main evaluation compares that score with each image's pathology label. The data consist of annotated cases, so these measurements cannot establish performance in screening or clinical care.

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
| `--evaluate` | Matching processed snapshot, labels, saved weights | Runs inference on the 593 test rows and reports the confusion matrix |
| `--processed` alone | Processed data and training dependencies | Retrains the earlier CV and ML pipeline and can replace its checkpoints |

```bash
bash Model_Preparation.sh --predict "processed Dataset/Images/R-CC/12.png" "processed Dataset/Images/R-MLO/13.png"
bash Model_Preparation.sh --predict 12 --profile blend
bash Model_Preparation.sh --evaluate --profile blend
```

Use processed 16-bit grayscale PNGs with the same preprocessing as the training set. In path mode, the caller must verify patient identity and side. An arbitrary screenshot or an 8-bit preview changes the intensity scale. In ID mode, the code groups available views by patient and side and checks partition consistency. A positive decision means the score meets or exceeds the profile's threshold. Raw scores are uncalibrated and cannot be interpreted as individual risk percentages.

## Data contract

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
