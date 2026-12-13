# Confidence — confidence.py

No separate medical training dataset. Generate predictions and reference labels on a held-out validation partition of each task, then calibrate and select abstention thresholds; evaluate once on untouched test data. `synthetic_test_cases.csv` is artificial logic-test input only, never calibration evidence. Thresholds are illustrative. [Calibration paper](https://proceedings.mlr.press/v70/guo17a.html).
