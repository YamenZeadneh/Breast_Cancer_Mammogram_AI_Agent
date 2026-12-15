# Local mammography dataset

The active cohort consists of 100 distinct VinDr-Mammo study IDs, numbered 1 through 100 in sorted study order. The released annotations identify examinations. A stable patient key is unavailable, so the number of distinct people cannot be independently verified. The old 12 CBIS-DDSM records are excluded. Their source files and examples are unrelated to these IDs.

Each row of Input.csv, Output.csv, cv_input.csv and cv_output.csv uses the same ID. Resolve paths relative to Datasets. Each study has four views (L-CC, R-CC, L-MLO, R-MLO). Images/<view>/<ID>.dcm holds original DICOM files. Heatmap/<view>/<ID>.png holds binary masks generated from annotation boxes. Empty masks indicate no box in the source. Descriptions are generated from annotations. Previous images are unavailable (0), comparison is unavailable and missing ages remain blank.

The restricted source metadata, official splits and preparation report live under Sources/local/VinDr. Exclude test studies from training. Keep all local data out of Git. A CSV row can exist before its DICOM files finish downloading. Check the files before training.

The full source contains 5,000 studies. The desktop development limit is 100 studies (400 images). Allow roughly 7 GB for source images and additional space for processing. This subset is for development only.

See [download instructions](Sources/VINDR_DOWNLOAD.md) and [PhysioNet](https://physionet.org/content/vindr-mammo/1.0.0/).
