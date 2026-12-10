# Mammogram Analysis — MATLAB

## Pipeline (planned)

```mermaid
flowchart TD
    A["Mammogram image(s)"] --> B["main.m"]
    B --> C["preprocessing.m"]
    C --> D["density.m"]
    C --> E["mass_detection.m"]
    C --> F["calcification.m"]
    C --> G["compare_views.m (optional)"]
    D --> H["birads.m"]
    E --> H
    F --> H
    G --> H
    H --> I["confidence.m"]
    I --> J["generate_report.m"]
    J --> K["Description + annotated image"]
```

## Files

| File | Purpose |
| --- | --- |
| `main.m` | Controls the pipeline. |
| `preprocessing.m` | Loads, crops and enhances mammograms. |
| `density.m` | Classifies breast density. |
| `mass_detection.m` | Detects and localizes suspicious masses. |
| `calcification.m` | Detects and localizes calcifications. |
| `compare_views.m` | Compares views when available. |
| `birads.m` | Combines findings and estimates BI-RADS when supported. |
| `confidence.m` | Flags uncertain or incomplete results for review. |
| `generate_report.m` | Produces a research-only description and annotated image. |
