# Phase 1 — Research requirements and acceptance plan

Status: initial engineering baseline, 2026-12-08. Academic prototype only; no clinical validation, regulatory clearance or actual benchmark results. Based on the repository README and verified public sources; the original proposal content has now been recovered and reconciled; see the traceability matrix below. Clinical and supervisor review remain necessary before clinical interpretation or a scope change.

## 1. Intended use and stakeholders

Retrospective, local-first research on authorized de-identified bilateral 2D full-field digital mammography (FFDM). VinDr-Mammo includes screening and diagnostic exams; do not assume all exams are screening. The system demonstrates a computer-aided second-reader-style workflow: specialized image models produce structured results; a researcher/reviewer inspects the evidence and an agent drafts an explicitly nonclinical report. The researcher manages experiments and imports studies; an authorized reviewer inspects/edits/rejects drafts; a radiologist is the required clinical subject-matter reviewer for future clinical validation, not a presumed participant in this project. Maintainer manages versions and access.

Non-goals: autonomous diagnosis, patient-facing advice, screening deployment or triage decisions, treatment selection, estimates of future cancer risk, ultrasound/MRI/DBT interpretation, patient record integration outside a sandbox, real patient identifiers, or claims of clinical safety/effectiveness. No use in patient care. The student's section number 103 is not a network port. 

## 2. Inputs, outputs and reference standards

| ID | Task/unit | Target and reference standard | Initial data and boundary |
|---|---|---|---|
| T1 | Breast-level density | A–D; radiologist-assigned density, not a percentage threshold | VinDr-Mammo; both views of one breast contribute to one target |
| T2 | Image-level localization | Mass and suspicious calcification bounding boxes; expert annotation with arbitration | VinDr-Mammo; benign findings not exhaustively marked; unmatched boxes are not necessarily true negatives |
| T3 | Malignancy classification | Pathology-confirmed benign vs malignant lesion for initial conditional experiment; no inference of biopsy status from pixels | CBIS-DDSM as separate digitized-film lesion cohort; not a screening-level probability. Later breast/exam-level FFDM model requires pathology linkage and adequate negative follow-up with prespecified horizon |
| T4 | Breast-level assessment | Dataset BI-RADS 1–5, radiologist assessment | VinDr-Mammo; research label prediction only, not final clinical assessment |
| T5 | Draft report | Structured evidence and reviewer-approved edits; independent factuality rubric | Synthetic/authorized de-identified evidence; no clinical recommendations generated independently |

Do not convert BI-RADS 4/5 to malignant or 1/2 to pathology-negative. Keep label provenance, dataset/version, unit, annotation source, unknown/missing state and historical lexicon version. No category 0 or 6 prediction from VinDr; reviewer-confirmed category 0 requires a documented reason (additional imaging or prior comparison), category 6 documented pathology. Technical failure produces a separate abstention state, not category 0. Do not aggregate lesion probability into a breast/exam cancer score without independent validation. If only lesion-level evidence exists, label it accordingly. No conflation of confidence and malignancy probability. T3/T4 may abstain if no eligible model.

## 3. Functional requirements and tests

All tests below are planned; none are implemented yet. Must = MVP; Should = later full prototype.

| ID | Priority | Requirement | Acceptance evidence |
|---|---|---|---|
| FR-01 | Must | Import authorized de-identified DICOM study and group L/R CC/MLO | Fixture with four views yields correct grouping; malformed, duplicate, unsupported and incomplete cases explicitly flagged |
| FR-02 | Must | Render mammograms and retain original-coordinate transforms | MONOCHROME1/2 and high-bit-depth fixtures; forward/inverse box mapping within one original pixel for invertible test transforms |
| FR-03 | Must | Execute independently versioned density and lesion tools | Valid output schema and laterality; unsupported model/input yields explicit unavailable state, never invented finding |
| FR-04 | Must | Preserve evidence ID, image/view/laterality, label unit, reference standard, model/preprocessing versions and uncertainty status | Each finding resolves to an authorized image and model version; reject missing/dangling/mismatched IDs |
| FR-05 | Must | Gate outputs before drafting; abstain on failures or validation policy | Inject missing views, failed tools, contradictory laterality, invalid box, nonfinite probability and low confidence; no unsupported report assertions |
| FR-06 | Must | Draft structured research report with findings and limitations from validated results | Template baseline plus optional LLM comparison; each claim has evidence; unknown stays unknown; no treatment or follow-up advice |
| FR-07 | Must | Human review, edit/reject/approve, export research-only artifact | Unreviewed draft cannot be labeled reviewed; revision history, reviewer ID and timestamp preserved; exported file displays research disclaimer |
| FR-08 | Must | Desktop workflow for import, visual evidence, draft and review | End-to-end demo on authorized data; model failures shown to user without false reassurance |
| FR-09 | Should | Pathology-linked malignancy experiment and BI-RADS research prediction | Cohort audit, leakage checks and task-specific evaluation; unsupported tasks explicitly unavailable |
| FR-10 | Should | Android APK, chat, prior comparison, DICOMweb sandbox | Separately tested features; chat only retrieves permitted evidence, not diagnosis; missing priors handled |

## 4. Nonfunctional requirements

| ID | Requirement | Acceptance |
|---|---|---|
| NFR-01 Privacy | Local-first research processing; no identifiers, restricted images, weights, or credentials in Git; no external transfer without explicit authorization and data-use agreement | Synthetic identifier fixtures test header/private tags, UID consistency, overlays, burned-in text and logs; block uncertain de-identification; inspect git history and outbound payloads |
| NFR-02 Security | Restrict local file access; secrets outside source; validate upload type/size; deny traversal; no agent write privileges or arbitrary tool execution | Negative API/agent tests, no secret values in logs; human approval for review actions |
| NFR-03 Reliability | Explicit typed errors, no silent failures; atomic report revision; idempotent request policy | Fault injection for decoding, unavailable model and LLM timeout; persisted structured results available when drafting fails |
| NFR-04 Reproducibility | Record dataset manifest hash, split seed, transform/config, code commit, checkpoint hash, environment and hardware | Repeat evaluation with same artifacts; results match within documented tolerance |
| NFR-05 Performance | Measure end-to-end time and peak RAM/VRAM for batch=1 on named CPU/GPU | Record median/p95 and failures; provisional engineering goal p95 <=120 s on agreed demo hardware, revise before test freeze if infeasible; not a clinical requirement |
| NFR-06 Usability | Explicit laterality, view, model status and uncertainty; no misleading normal message | Scripted review cases including incomplete input and unavailable model |
| NFR-07 Evaluation | Patient-disjoint development and test where patient IDs available; no test tuning; disclose unavailable identifiers or external data | Manifest overlap check, split audit, frozen evaluation protocol; unresolved leakage prevents generalization claim |

## 5. Evaluation and release gates

- Density: breast-level macro-F1, balanced accuracy, quadratic weighted kappa, confusion matrix, patient-cluster bootstrap confidence intervals.
- Localization: image-level FROC sensitivity at 0.25, 0.5, 1, 2 and 4 false positives/image, with class-specific one-to-one matching (initial IoU >=0.5; freeze before evaluation and report small-lesion limitations). Unmarked benign lesions may bias false-positive estimates; disclose.
- Malignancy: ROC-AUC, PR-AUC, sensitivity/specificity at validation-selected threshold, Brier score and calibration curve, prevalence and patient-cluster confidence intervals. Separate lesion-enriched cohort from any screening cohort. No unbiopsied negatives assumed.
- Assessment: ordinal weighted kappa, macro-F1, confusion matrix, class prevalence, report uncertainty and misclassification extremes.
- Abstention: risk–coverage curve, coverage and error among accepted cases; thresholds on validation only; separate failed input from uncertain model.
- Report: evidence support per assertion, laterality accuracy, unsupported assertion and critical omission rates; independently review drafts against approved facts. Template baseline, not LLM-as-sole-judge. Engineering gate: zero unsupported clinical claims and zero laterality errors in the fixed safety regression suite; this does not establish population-wide safety.
- Model targets: report against simple baselines, not unsupported arbitrary clinical AUC/sensitivity claims. Exploratory numeric targets and a sample-size planning method are specified in the linked evaluation protocol; confirm feasible cohort counts and hardware before final test freeze. Report uncertainty even if results are weak.
- Use official VinDr test split unless leakage checks justify documented change; create validation from training only. Patient IDs may not be available in released schema; do not assert patient-disjointness without evidence. Never tune on test. External validation needs same target definitions, provenance and no train/pretrain overlap.
- MVP exit: FR-01–08 and NFR safety tests pass on authorized fixtures; density and localization evaluated on frozen cohort, documented baseline and limitations; demonstration remains research-only. If a required model cannot be evaluated, MVP is incomplete rather than substituting fake scores.

## 6. MVP and subsequent scope

MVP: offline desktop, DICOM FFDM import, four-view grouping, density + mass/calcification localization, evidence-linked structured report/template, abstention and human review. LLM integration for the full project follows the deterministic template and safety checks; remote services require authorization and compatible data-use terms. Template-only is an interim MVP fallback, not a replacement for the full-project LLM deliverable. This is a development milestone, not the complete project. Full project retains pathology-linked malignancy, BI-RADS research model, FastAPI, Android, evidence chat, prior comparison and PACS sandbox. No removal of planned deliverables without explicit scope approval. Malignancy experiment is central to the full project and must not be represented by BI-RADS alone.

## 7. Traceability

Clinical terminology: [ACR BI-RADS](https://www.acr.org/clinical-resources/clinical-tools-and-reference/reporting-and-data-systems/bi-rads), [ACR reporting](https://accreditationsupport.acr.org/support/solutions/articles/11000046162-reporting-mammography).
Labels: [VinDr release schema](https://www.physionet.org/content/vindr-mammo/1.0.0/), [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/), [EMBED](https://docs.hitilab.com/docs/datasets/embed).
Privacy: [DICOM PS3.15 Annex E](https://dicom.nema.org/Medical/dicom/current/output/html/part15.html).
Evaluation: [CLAIM 2024](https://doi.org/10.1148/ryai.240300), [calibration](https://proceedings.mlr.press/v70/guo17a.html), [selective prediction](https://proceedings.mlr.press/v97/geifman19a.html).
Reporting: [Radiology LLM best practices](https://doi.org/10.1148/radiol.241516).
See [research review](../../research/PHASE_1_REVIEW.md) and [architecture decisions](../decisions/PHASE_1_DECISIONS.md).

## 8. ACR v2025 review addendum (2026-12-08)

See [ACR v2025 mammography lexicon and positioning review](../../research/ACR_V2025_MAMMOGRAPHY_REVIEW.md) for primary-source traceability and planned CL-01–CL-12 verification cases. Distinguish clinical category 0 reasons from technical failure; never invent category 4 subtypes, descriptor attributes, cross-view matches or anatomical location. Keep raw historical labels and versioned mappings. A single-view FFDM mass candidate is not clinical confirmation. Keep human QC observations separate from deterministic integrity checks; physical PNL measurements require trustworthy calibration. Report structure adds indication, prior comparison and technique; management remains reviewer-controlled and research-only. Full manual access, specialist review and software permissions remain pending. No implementation or clinical validation is claimed.

## 9. Phase 1 evaluation and original proposal reconciliation

- [Evaluation protocol v0.1](EVALUATION_PROTOCOL.md): research targets, baseline comparisons, cohort and sample-size planning, confidence intervals, latency, safety gates and pre-test freeze rules.
- [Original proposal traceability](PROPOSAL_TRACEABILITY.md): all retrieved proposal requirements mapped to phases, with explicit correction of the port-103 assumption.
- [Core evidence appraisal](../../research/CORE_PAPER_APPRAISAL.md): verified citation metadata, observed access limits and implications for design.

Retain explicit Findings, Impression, BI-RADS assessment and Recommended Follow-up fields in the research draft; follow-up remains reviewer-controlled and defaults to not provided. Full-project requirements include a simulated worklist, evidence-linked chat, desktop and Android clients, configurable FastAPI server on the PC and authorized local Wi-Fi demo, plus constrained LangGraph/GPT or Claude drafting. No autonomous recommendations or patient-facing clinical use. No supervisor or specialist feedback has been obtained. Current targets are design assumptions, not validated performance.
