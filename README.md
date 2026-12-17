# Mammogram analysis with CBIS-DDSM

This research project classifies breast density, annotated findings and malignancy in individual mammograms. The cohort contains annotated cases. These results do not establish performance in screening or clinical care.

## Pipeline

```mermaid
flowchart TD
    A["Processed mammograms"] --> B["EfficientNet-B0 + DINOv2 ViT-S/14"]
    B --> C["Original and mirrored views<br/>Multiple image sizes"]
    C --> D["Pool views of the same breast"]
    D --> E["Ten ridge heads + weighted score"]
    E --> F["hybrid.pth"]
    A --> G["CV model + out-of-fold scores"]
    G --> H["ML.pth · baseline"]
    style A fill:#fff2cc,stroke:#d6b656,color:#000
    style F fill:#d9ead3,stroke:#6aa84f,color:#000
    style H fill:#ffe6cc,stroke:#ff9900,color:#000
```

## Hybrid malignancy classifier

The default for `--predict` and `--evaluate` is **hybrid**. It combines frozen EfficientNet-B0 and [DINOv2 ViT-S/14 weights](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth). It uses only processed views of the same breast at inference. Ten linear ridge heads use 2,394 development images. Their nonnegative score weights and a single operating threshold come from patient-grouped development predictions. The test set was reused across experiments. These comparisons are exploratory.

| Profile | Correct / 593 | Detected / 244 | Accuracy | Sensitivity | Specificity | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hybrid | 436 | 192 | 73.5% | 78.7% | 69.9% | 0.812 |
| balanced | 430 | 173 | 72.5% | 70.9% | 73.6% | 0.785 |
| sensitivity | 424 | 181 | 71.5% | 74.2% | 69.6% | 0.787 |
| equal-cost | 433 | 161 | 73.0% | 66.0% | 77.9% | 0.787 |

The hybrid model missed 52 malignant images and produced 105 false positives. Against balanced, paired 95% bootstrap intervals across 317 patients span −3.35 to +5.22 percentage points for accuracy and +1.70 to +14.01 points for sensitivity. The observed accuracy gain may reflect sampling noise. Independent validation is needed.

Run `bash Model_Preparation.sh --evaluate` to score test PNGs directly. The separate command `python "python files/vit_candidate.py"` rebuilds the hybrid checkpoint and feature caches. Use `python "python files/compare_vit.py"` after that to reproduce the paired comparison. Keep the DINOv2 weights in `.torch/hub/checkpoints/dinov2_vits14_pretrain.pth` (SHA256 b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9). The original four-stage training command still builds the earlier baseline and balanced heads separately.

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

Run the standard evaluation first to populate the feature cache. To regenerate only the optional checkpoint, run `python "python files/refit_development.py"`. The ordinary ML stage leaves this separate checkpoint unchanged.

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

## Run

Install matching PyTorch and TorchVision builds and the dependencies in requirements.txt. Run from the project root. Use the Python interpreter that has those dependencies installed.

### Quick start with processed images

| Goal | Command | Writes model weights |
| --- | --- | --- |
| Score image 12 and its matching views | `bash Model_Preparation.sh --predict 12` | No |
| Evaluate the saved ensemble | `bash Model_Preparation.sh --evaluate` | No |
| Check processed files before training | `bash Model_Preparation.sh --processed --check` | No |
| Retrain from existing PNGs | `bash Model_Preparation.sh --processed` | Yes |

The terminal shows the selected device, inputs, decision score and threshold. Evaluation shows validation and test metrics with the test confusion matrix. The hybrid evaluation reads PNGs directly. Training prints one summary per fold. Add `--cpu` to run without CUDA.

ID mode looks up the patient and side in `processed Dataset/cv_input.csv`. ID 12 selects the right CC and MLO views numbered 12 and 13. To supply your own processed grayscale PNGs from **one breast of one patient**, pass paths directly. This mode needs neither labels nor DICOMs.

```bash
bash Model_Preparation.sh --predict "processed Dataset/Images/R-CC/12.png" "processed Dataset/Images/R-MLO/13.png"
```

The model predicts malignant when its score meets or exceeds the saved threshold. The score is uncalibrated and should never be read as a percentage risk.

### Reproduce the previous balanced evaluation

```bash
python "python files/breast_ensemble.py" --evaluate
python "python files/audit_malignancy.py"
```

The first command rebuilds the local feature cache on demand. The second checks for split overlap, downweights duplicate images and bootstraps patients. Hardware and floating-point precision can cause small score differences.

### Train on Windows

```bash
bash Model_Preparation.sh --check-tables
bash Model_Preparation.sh --only ml --check
bash Model_Preparation.sh --only ml
```

The last command refits the baseline and the ensemble, replacing both heads. Use --from cv to retrain the earlier stages too. [Dataset instructions](Datasets/README.md) describe the tables and masks. Original DICOMs and scratch feature caches are excluded. The ImageNet backbone is bundled in .torch/hub/checkpoints. The full pipeline supports --delete-originals for verified conversions. Keep the PNG receipts if you release a DICOM.

## Data attribution

Sawyer-Lee, R., Gimenez, F., Hoogi, A., & Rubin, D. (2016). [CBIS-DDSM](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY). The Cancer Imaging Archive. [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Changes include patient grouping, resizing, contrast processing, binary ROI conversion and verified mask alignment where available. See the [source collection](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) and [dataset paper](https://doi.org/10.1038/sdata.2017.177).

The bundled DINOv2 ViT-S/14 weights are from [Meta AI](https://github.com/facebookresearch/dinov2) under the [Apache 2.0 license](.torch/hub/checkpoints/DINOv2-LICENSE.txt).
