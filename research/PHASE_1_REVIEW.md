# Phase 1 — Evidence review and reading log

2026-12-08. Focused initial review of public primary-source pages, release documentation and accessible abstracts; not a systematic review or completed full-text appraisal of every P1 reference. Links verified at the level indicated. No datasets downloaded, experiments performed or medical claims established.

## Clinical study guide

| Topic | Engineering interpretation |
|---|---|
| Screening vs diagnostic mammography | Screening is routine detection in asymptomatic populations; diagnostic work-up investigates findings/symptoms or recalls. Initial system uses 2D screening-style views, not a diagnostic work-up substitute. |
| CC (craniocaudal) and MLO (mediolateral oblique) | Complementary projections of the same breast; MLO includes additional upper/axillary tissue. Group L-CC/L-MLO and R-CC/R-MLO; preserve laterality, view and coordinate mapping. Do not assume pixelwise correspondence. |
| Density | A predominantly fatty, B scattered fibroglandular, C heterogeneously dense, D extremely dense. Density can obscure lesions and is a separate breast-level label, not a malignancy classification. |
| Mass | Space-occupying mammographic finding; radiologist considers shape, margins, density and multiple views. MVP predicts annotated boxes, not unsupported descriptors. |
| Calcifications | Small mineral deposits; morphology/distribution matter. A detector may flag suspicious calcification regions; not every calcification is malignant; tiny signals can be lost by downsampling. |
| BI-RADS | 1 negative, 2 benign, 3 probably benign, 4 suspicious, 5 highly concerning for malignancy; 0 incomplete work-up, 6 known biopsy-confirmed malignancy. Clinical assessment is distinct from histopathology and model confidence. |

Read the official [ACR v2025 page](https://www.acr.org/clinical-resources/clinical-tools-and-reference/reporting-and-data-systems/bi-rads) and its mammography lexicon summary / quick reference; compare [ACR reporting guidance](https://accreditationsupport.acr.org/support/solutions/articles/11000046162-reporting-mammography) (older public guidance). Full v2025 manual and textbooks not accessed; exact updated lexicon and management rules require further reading and specialist review. Preserve original dataset lexicon versions rather than silently relabeling to v2025.

## Evidence-to-design matrix

| Verified source | Evidence / design implication | Caveat |
|---|---|---|
| [VinDr-Mammo paper, Nguyen et al., 2023](https://doi.org/10.1038/s41597-023-02100-7) and [release](https://www.physionet.org/content/vindr-mammo/1.0.0/) | 5,000 four-view FFDM exams; expert double reading with arbitration; breast density/assessment and finding boxes. First dataset for density, detection and assessment. Official 4,000/1,000 exam split. | Released labels are assessments, not a verified cancer outcome column. Benign boxes not exhaustive; cross-view lesion links unavailable; verify patient identity/splits and access before use. |
| [CBIS-DDSM, TCIA](https://www.cancerimagingarchive.net/collection/cbis-ddsm/) | Pathology-associated mass and calcification annotations, useful for lesion-level malignancy experiments. | Scanned film; enriched case spectrum. Does not establish FFDM screening performance. |
| [EMBED, Jeong et al., 2023](https://doi.org/10.1148/ryai.220047), [official data structure](https://docs.hitilab.com/docs/datasets/embed/structure), [open data](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/) | Rich linked clinical and image metadata, candidate FFDM outcome cohort. | Access/subset and linkage must be audited; procedure rows may duplicate findings; negative follow-up and pretraining overlap must be verified. |
| [ConvNeXt, Liu et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html) | General-purpose convolutional backbone candidate. Start with simple single-view baselines before multi-view fusion. | Not mammography-specific evidence or guarantee of superior performance. |
| [Mammo-CLIP, Ghosh et al., MICCAI 2024](https://papers.miccai.org/miccai-2024/488-Paper0926.html) | Mammography image–report pretraining motivates transfer-learning comparison. | Verify pretrained data, downstream splits, license and possible overlap before evaluation. No need for an LLM to infer lesions directly. |
| [MASAI, Lång et al., 2023](https://pubmed.ncbi.nlm.nih.gov/37541274/) | Randomized trial of AI-supported screening reading; workflow comparison, not merely image-level accuracy. | Specific population, device, clinical workflow; early clinical safety analysis is not equivalent to project validation. |
| [PRAIM, Eisemann et al., 2025](https://doi.org/10.1038/s41591-024-03408-6) | Real-world observational study of AI-supported double reading. Supports studying human-in-the-loop workflow. | Observational and device/population-specific; cannot transfer clinical results to this prototype. |
| [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | Probability calibration; compare temperature scaling on held-out validation. | Calibration may deteriorate under domain shift; no test-set fitting. |
| [Geifman & El-Yaniv, ICML 2019](https://proceedings.mlr.press/v97/geifman19a.html) | Selective prediction motivates explicit rejection and reporting of risk–coverage. | Confidence alone is not adequate to detect all out-of-distribution inputs. |
| [CLAIM 2024](https://doi.org/10.1148/ryai.240300) | Document reference standard, participant partitioning, preprocessing, evaluation and reproducibility. | Reporting checklist is not clinical authorization. |
| [DICOM PS3.15 Annex E](https://dicom.nema.org/Medical/dicom/current/output/html/part15.html) | Define confidentiality profile, UID remapping, graphics/pixel identifier screening; header removal alone is insufficient. | De-identification does not override data-use terms or institutional approvals. |
| [Yi et al., Radiology 2025](https://doi.org/10.1148/radiol.241516) | Limit generative drafting to validated facts, verify claims and preserve human review. | An LLM cannot independently establish mammographic accuracy; evaluate report fidelity separately. |

## Remaining reading and verification

- Public ACR v2025 mammography lexicon and positioning guidance reviewed: see [detailed review](ACR_V2025_MAMMOGRAPHY_REVIEW.md). Full paid illustrated manual, positioning textbook and individual specialist feedback remain pending.
- McKinney, MASAI follow-up and Kelly metadata verified; accessible abstracts and indexed passages appraised. Full text access remains incomplete; see [core evidence appraisal](CORE_PAPER_APPRAISAL.md).
- Core evidence appraisal records cohort, outcome, split and limitations where retrievable; STARD-AI, TRIPOD+AI, pydicom and LangGraph links checked. For abstract-only entries, obtain full text before relying on detailed methods or using as external comparators.
- Verify dataset terms and actual schemas in Phase 3, and establish patient linkage and eligibility. No statement of authorized access yet.
- Original proposal content reconciled: [traceability](../docs/requirements/PROPOSAL_TRACEABILITY.md). Supervisor/clinical feedback remains outstanding. These notes are a technical starting point, not study material replacing official standards.

Update 2026-12-08: completed review of the official public Appendix B (pp. 173–176), mammography-specific update summary, quick reference, positioning collaborative and accreditation guidance. See linked detailed review for design constraints and verification cases; no specialist sign-off obtained.

Phase 1 follow-up: [core appraisal](CORE_PAPER_APPRAISAL.md) and [evaluation protocol](../docs/requirements/EVALUATION_PROTOCOL.md) complete as engineering planning artifacts. VinDr-Mammo includes both screening and diagnostic exams; its official split is by exam, not proven patient-disjoint. Some Mammo-CLIP variants pretrained on VinDr; verify checkpoint provenance before evaluation.
