# VinDr-Mammo (local restricted data)

Official source: https://physionet.org/content/vindr-mammo/1.0.0/

After registering and signing the DUA, run on your own computer:

    python -m pip install numpy opencv-python pydicom
    python Datasets/Sources/download_vindr.py --limit 20

For the project subset (100 exams maximum, 400 mammograms):

    python Datasets/Sources/download_vindr.py

To prepare the four CSV tables without downloading the images:

    python Datasets/Sources/download_vindr.py --csv-only

The 100-exam limit applies to both modes. See [dataset size and limitations](../README.md).

The program prompts for your PhysioNet credentials locally and downloads original DICOMs and official CSVs with SHA256 checks. Already downloaded images with valid checksums are reused. Allow substantial local disk space and bandwidth. Each successful complete four-view exam is converted to the existing four CSV schemas in Datasets/VinDr/, separate from CBIS-DDSM. Point the preparation pipeline to that local directory; do not mix sources by ID. A split/limit run rebuilds the CSVs for the selected cohort; cached images remain. Official splits are recorded in splits.csv; keep the test split out of all training stages. Do not assume patient-level independence from study IDs alone.

Heatmaps are binary unions of annotated bounding boxes, not radiologist pixel masks or probability maps. Their descriptions retain the original dimensions and boxes. Mammogram descriptions are structured annotation-derived text, not full radiology reports. Previous exams are not available as linked studies; age is read from DICOM when consistent and not fabricated. No biopsy results or medical history are invented. Review missing fields and errors in Sources/download_report.json under the local dataset folder.

Never commit or share Datasets/VinDr/ or its derived records; access is restricted by the PhysioNet DUA. The script and instructions only are committed. The authenticated download has not been tested against the live service here; if the service requires a different authentication flow, use the official download instructions. Do not send credentials in chat.
