# Mammogram analysis with CBIS-DDSM

This research project classifies breast density, annotated findings and malignancy in individual mammograms. The cohort contains annotated cases. These results do not establish performance in screening or clinical care.

## Pipeline

```mermaid
flowchart TD
    subgraph CV["Computer vision"]
        A["CBIS-DDSM images + annotations"] --> B("Image processing")
        B --> C["PNG images + ROI targets"]
        C --> D("Train EfficientNet-B0")
    end
    subgraph ML["Malignancy classification"]
        D --> E["Out-of-fold scores for training<br/>Final CV scores for validation and test"]
        E --> F("Train linear classifier")
        G["Pathology labels"] --> F
        F --> H["ML.pth"]
    end
    style CV fill:#fff2cc,stroke:#d6b656,color:#000
    style ML fill:#ffe6cc,stroke:#ff9900,color:#000
    classDef default fill:#edf3ff,stroke:#99bbff,color:#000
```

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

Install a compatible PyTorch and TorchVision pair and the packages in requirements.txt. Run from the project root in Bash on Windows.

```bash
bash Model_Preparation.sh --check-tables
bash Model_Preparation.sh --only cv --check
bash Model_Preparation.sh --from cv
```

The first two commands check the snapshot. The third retrains from processed images and replaces the saved models. Use --only ml to refit from the exported features. The [dataset guide](Datasets/README.md) describes the four tables, masks and original downloads. The repository includes processed PNGs, checksums, assignments, exported scores and weights. Original DICOMs and local caches are excluded.

## Data attribution

Sawyer-Lee, R., Gimenez, F., Hoogi, A., & Rubin, D. (2016). [CBIS-DDSM](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY). The Cancer Imaging Archive. [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Changes include patient grouping, resizing, contrast processing, binary ROI conversion and verified mask alignment where available. See the [source collection](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) and [dataset paper](https://doi.org/10.1038/sdata.2017.177).
