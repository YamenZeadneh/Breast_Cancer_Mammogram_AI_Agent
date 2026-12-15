# Preparing the local subset

Use your authorized PhysioNet account after accepting the VinDr-Mammo agreement. From the project directory run

    python -m pip install physionet==0.11.0 numpy opencv-python pydicom
    physionet login --base-url https://www.physionet.org
    python Datasets/Sources/download_vindr.py

Rerunning reuses verified downloads. The default selects 100 studies. The optional --csv-only mode prepares the tables and annotation masks with planned DICOM paths. Check Sources/local/VinDr/download_report.json for completion status. Keep the four local tables, images, masks and source metadata private.

See [dataset notes](../README.md).
