# CBIS-DDSM local dataset

Source: Lee et al., [CBIS-DDSM, TCIA](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY), CC BY 3.0.
Local derivatives include a patient-grouped subset, ROI masks and bounding boxes.

Run Datasets\Expanded.cmd to monitor the download or append resume to restart it.
Closing the monitor leaves the worker running. The worker reserves 10 GiB of free space.

Each ID identifies one image. All views of a patient share one partition and, for
training, one of five folds. The baseline uses out-of-fold CV predictions for ML training. The primary ensemble pools frozen ImageNet features for views of the same breast. Feature normalization uses training patients only.

- Input.csv tracks all planned images with ready, image_only, pending or review status.
- Output.csv lists the corresponding pathology, assessment, categories and density.
- processed Dataset/cv_input.csv lists ready and image_only images. The DICOM path is
  relative to Datasets. The PNG path is relative to processed Dataset and is
  produced by the processing stage. The checksum refers to the DICOM.
- processed Dataset/cv_output.csv pairs each verified ID with density and lesion
  counts. Each annotated finding includes a category, mask path relative to
  processed Dataset, mask checksum and original pixel box with exclusive right/bottom edges.
  CV localization uses the boxes as targets. Pathology is the downstream ML target.

The worker refreshes these files in batches. Run bash Model_Preparation.sh --check-tables
during transfer to check the published snapshot. Once pending images are resolved,
run bash Model_Preparation.sh --check to verify source hashes before training.
Unresolved review cases remain excluded. After source checks, export_review_masks.py can mark cases as image_only when an independent crop confirms the image but the mask alignment remains uncertain. These entries have a null bounding box. processed Dataset/Heatmap/Review contains native masks and full-size candidates ending in _full.png. Only classification labels count for these entries in training and evaluation.
