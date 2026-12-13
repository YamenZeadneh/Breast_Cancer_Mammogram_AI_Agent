# Reporting — generate_report.py

No extra training dataset is needed for a template-based description. Use validated density/lesion/view/assessment outputs and uncertainty status to generate a draft; missing fields stay unknown, no autonomous recommendations. `synthetic_test_cases.csv` is artificial test input with expected behavior, not real reports or training labels. [ACR reporting](https://accreditationsupport.acr.org/support/solutions/articles/11000046162-reporting-mammography). Free-text model training would require separate authorized image-report pairs.
