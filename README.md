# Breast Cancer Mammogram AI Agent

## 1. Work Plan — Progress Checklist

> **Working rule:** Keep completed tasks in the checklist. Mark a task `[x]` only when its implementation or research deliverable is verified; leave unfinished tasks `[ ]`. Keep all phases and update the checklist whenever work is completed. Record partial progress in sub-tasks or linked documentation; update affected diagrams and documentation in the same change. New tasks may be added as research progresses.

### Phase 1 — Requirements and research

**Status: Engineering planning baseline complete; external/full-text review gates remain open.** All feasible planning artifacts are delivered. Do not mark external approvals, unavailable full texts or later empirical checks as completed.

- [x] Define the intended users, research scope, intended use and explicit non-goals.
- [ ] Complete clinical terminology and specialist review.
  - [x] Document clinical terminology in the [evidence review](research/PHASE_1_REVIEW.md).
  - [x] Review public ACR v2025 mammography lexicon and positioning guidance: [review and verification plan](research/ACR_V2025_MAMMOGRAPHY_REVIEW.md).
  - [ ] Obtain access to the full illustrated ACR manual and clinical textbooks; obtain specialist feedback when available.
- [ ] Complete core literature review.
  - [x] Document the initial evidence-to-design review.
  - [x] Verify core research citations, including McKinney, MASAI 2026 and Kelly 2026; appraise accessible evidence and record source access levels in the [core paper appraisal](research/CORE_PAPER_APPRAISAL.md).
  - [ ] Complete full-text appraisal of remaining abstract-only papers, including blocked clinical articles; obtain access before relying on detailed methods.
- [x] Define independent target labels for density, lesion localization, malignancy and BI-RADS assessment; specify the reference standard for each.
- [x] Specify functional requirements, privacy requirements, exploratory performance targets, sample-size planning method and acceptance criteria.
  - [x] Document functional/privacy requirements and planned verification cases.
  - [x] Establish numerical exploratory targets, baseline comparisons, precision calculations, and freeze rules: [evaluation protocol](docs/requirements/EVALUATION_PROTOCOL.md).
  - [ ] Confirm actual cohort counts, attainable precision and hardware-specific performance target after dataset/hardware audit (Phases 2, 3 and 6; empirical gate, not yet measurable).
- [x] Decide which tasks belong in the initial minimum viable prototype (MVP) and which remain optional or later full-project deliverables.
- [x] Audit the preliminary architecture and record major decisions and unresolved risks in `docs/`.
- [ ] Reconcile requirements with the original proposal and obtain supervisor feedback.
  - [x] Reconcile the retrieved original proposal content and map its requirements: [traceability matrix](docs/requirements/PROPOSAL_TRACEABILITY.md).
  - [ ] Obtain and record supervisor feedback; no separate rubric or approval has been received.

### Phase 2 — Development environment and repository

- [ ] Select a supported Python version and reproducible dependency-management method.
- [ ] Create the package directories, configuration templates and project dependency manifest.
- [ ] Configure linting, formatting, unit tests and continuous integration.
- [ ] Extend .gitignore to exclude patient data, derived sensitive artifacts, model weights, credentials and local environments.
- [ ] Configure local CPU/GPU execution, experiment logging and reproducible random seeds.
- [ ] Document setup, development commands and the contribution workflow.

### Phase 3 — Dataset acquisition and audit

- [ ] Review access conditions, licenses and data-use agreements for VinDr-Mammo, CBIS-DDSM and EMBED.
- [ ] Obtain authorized access to the initial datasets and document acquisition instructions without committing images.
- [ ] Inspect dataset metadata, label distributions, image dimensions, modality, manufacturers, screening/diagnostic indication and available pathology/follow-up labels.
- [ ] Build a canonical data manifest with pseudonymous patient, study, image, view and laterality identifiers.
- [ ] Check for missing views, duplicate images, inconsistent labels and correlated studies.
- [ ] Define compatible cohorts for each task; do not treat BI-RADS as biopsy-confirmed malignancy.
- [ ] Create patient-level train/validation/test splits, check overlap and freeze the test manifest.
- [ ] Define a data dictionary, label mapping and dataset versioning scheme.

### Phase 4 — DICOM and image preprocessing

- [ ] Implement DICOM reading and validation using pydicom, including supported transfer syntaxes and pixel depth.
- [ ] Implement de-identification checks, private-tag policy, UID handling and burned-in identifier screening.
- [ ] Handle photometric interpretation, orientation, laterality, display transforms and missing metadata.
- [ ] Group bilateral CC/MLO views into a study; flag incomplete or inconsistent exams.
- [ ] Implement human quality-review flags and deterministic view integrity checks per the [ACR review](research/ACR_V2025_MAMMOGRAPHY_REVIEW.md); preserve original geometry, and do not infer PNL without reliable calibration.
- [ ] Implement breast-region cropping and coordinate mapping between original and processed images.
- [ ] Compare raw/normalized baselines with optional CLAHE and pectoral muscle masking; retain methods only if supported by validation.
- [ ] Implement PyTorch datasets, loaders, class imbalance handling and label-preserving augmentation.
- [ ] Test pixel fidelity, view grouping, annotation transforms and failure handling on authorized data.

### Phase 5 — Specialized vision models

- [ ] Establish simple reproducible baselines for each task.
- [ ] Train and evaluate a breast density classifier.
- [ ] Train and evaluate a mass/calcification detector using annotated boxes.
- [ ] Train a pathology-linked malignancy model using appropriate labels and cohorts.
- [ ] Compare single-view classification with bilateral four-view fusion (ConvNeXt candidate).
- [ ] Evaluate a YOLO-based detector against the chosen localization baseline.
- [ ] Investigate Mammo-CLIP transfer learning; verify checkpoint-specific training provenance (UPMC-only versus UPMC + VinDr), licensing and paired-report availability; exclude unverifiable overlaps.
- [ ] Define BI-RADS assessment logic/model with supported labels and explicit limitations.
- [ ] Investigate optional prior-study comparison using matched side and view; handle missing priors.
- [ ] Save reproducible checkpoints, training configurations, metrics and model version metadata outside Git as appropriate.
- [ ] Define stable inference interfaces and structured outputs for the selected models.

### Phase 6 — Model validation and uncertainty

- [ ] Define task-specific metrics and evaluation units (image, breast, study, patient or lesion).
- [ ] Report malignancy ROC-AUC, PR-AUC, sensitivity, specificity and uncertainty intervals.
- [ ] Report density/BI-RADS confusion matrices and appropriate ordinal/classification metrics.
- [ ] Evaluate lesion localization using FROC and prespecified matching rules.
- [ ] Fit probability calibration on validation data and assess reliability and calibration error.
- [ ] Select abstention thresholds on validation data; report coverage and selective risk.
- [ ] Freeze model versions, preprocessing and thresholds before final test evaluation.
- [ ] Evaluate subgroup and vendor performance where labels and sample sizes permit.
- [ ] Perform independent external evaluation on a compatible cohort if authorized access is available.
- [ ] Analyze false negatives, false positives, failure modes and distribution shift; document limitations.

### Phase 7 — AI agent and report generation

- [ ] Define typed tool input/output contracts for density, localization, malignancy, prior comparison and assessment.
- [ ] Implement a LangGraph state and routing workflow for specialized model calls.
- [ ] Handle missing inputs, tool failures, invalid results and low-confidence cases.
- [ ] Validate structured findings and evidence references before report generation.
- [ ] Evaluate GPT/Claude or another suitable LLM for drafting from approved, de-identified structured findings.
- [ ] Define a draft report schema: indication, comparison, technique, density, Findings, Impression, BI-RADS assessment, reviewer-controlled Recommended Follow-up, limitations and review status.
- [ ] Preserve unknown values and prevent unsupported clinical details, findings or recommendations.
- [ ] Enforce reviewer confirmation for BI-RADS 0/6; never infer known biopsy-proven malignancy from image prediction alone.
- [ ] Implement human-review, revision, rejection and sign-off states for the research demonstration.
- [ ] Test report factuality, laterality consistency, prompt injection resistance and privacy boundaries.

### Phase 8 — Backend and data management

- [ ] Finalize the internal domain schema and API contracts.
- [ ] Implement FastAPI health, study ingestion, analysis, results, overlays and review endpoints.
- [ ] Implement input validation, upload limits, processing status and structured error responses.
- [ ] Select and implement local research metadata storage; keep large imaging artifacts separate.
- [ ] Add access controls appropriate to the demo, secure secrets, audit events and safe logging.
- [ ] Document OpenAPI examples and test endpoint behavior and model-service integration.

### Phase 9 — Desktop and mobile clients

- [ ] Create Kivy desktop screens for study import, worklist, view selection, overlays and analysis status.
- [ ] Implement draft report display, reviewer actions and evidence-linked chat.
- [ ] Handle missing views, uncertain findings, failed analysis and unreviewed drafts in the interface.
- [ ] Implement a configurable API client shared by desktop and mobile.
- [ ] Package an Android APK with Buildozer and verify it on a physical device against the configurable PC API over authorized local Wi-Fi.
- [ ] Test desktop/mobile usability, error handling and consistent results.

### Phase 10 — Medical imaging integration

- [ ] Configure a local Docker-based Orthanc PACS sandbox.
- [ ] Implement and test DICOMweb study query, retrieval and storage (QIDO-RS, WADO-RS, STOW-RS).
- [ ] Verify study/image identifiers, laterality and overlay coordinate alignment in a DICOM viewer.
- [ ] Test round-trip interoperability using authorized de-identified examples.
- [ ] Document integration scope, deployment assumptions and privacy limitations.

### Phase 11 — Final verification and delivery

- [ ] Run unit, integration and end-to-end tests across the research workflow.
- [ ] Test incomplete, malformed, unsupported and low-confidence cases.
- [ ] Record processing time and resource usage on the intended hardware.
- [ ] Complete the scientific evaluation report using CLAIM and relevant diagnostic/prediction reporting guidance.
- [ ] Document reproducibility, model cards, dataset provenance, limitations and known failure modes.
- [ ] Prepare source code, setup guide, API examples, sample draft reports, evaluation results, Docker configuration and Android APK.
- [ ] Verify all deliverables and prepare an end-to-end academic demonstration.

---

## 2. Project Overview

**Status:** Phase 1 engineering planning baseline complete; external/full-text review gates remain open. Implementation and model validation are pending.

**Phase 1 follow-up:** [Core paper appraisal](research/CORE_PAPER_APPRAISAL.md) · [Evaluation protocol](docs/requirements/EVALUATION_PROTOCOL.md) · [Proposal traceability](docs/requirements/PROPOSAL_TRACEABILITY.md).

**Phase 1 deliverables:** [Requirements, target labels and MVP](docs/requirements/PHASE_1_REQUIREMENTS.md) · [Evidence review](research/PHASE_1_REVIEW.md) · [Architecture decisions and risks](docs/decisions/PHASE_1_DECISIONS.md). The desktop-first MVP includes density and lesion localization with a template-based research report; pathology-linked malignancy, BI-RADS research prediction, Android and PACS remain full-project deliverables.

An independent academic Medical AI research prototype for analyzing screening mammograms. Specialized computer-vision models extract evidence, and an AI agent orchestrates the analysis and drafts a structured report for human review.

The system is not a clinically validated diagnostic device and must not be used for autonomous diagnosis or patient management.

### Scope

| Input | Intended output |
| --- | --- |
| De-identified bilateral CC and MLO mammograms (DICOM) | Study-level structured findings and confidence information |
| Optional matched prior exams | Prior-study comparison when supported |
| Optional verified clinical intake fields | Context for assessment/reporting; missing values remain unknown |
| Specialized vision-model results | Breast density, lesion boxes, malignancy estimate and draft BI-RADS assessment |
| Reviewer decisions | Reviewed research report with audit history |

BI-RADS and malignancy are distinct targets. Draft assessment categories 1–5 are proposed only where supported by the implemented task; categories 0 and 6 require appropriate reviewer confirmation; category 0 distinguishes additional imaging from prior comparison, and category 6 requires documented biopsy evidence. Low-confidence or incomplete cases are routed for review. The LLM must not independently diagnose a mammogram or invent image findings.

## 3. Proposed System Architecture

All diagrams, module names and interface contracts below are **initial designs**, not claims of existing implementation. Decisions will be revised based on experiments and requirements.

```mermaid
flowchart TB
    Desktop["Desktop client (Kivy)"]
    Mobile["Android client (Kivy)"]
    Reviewer["Human reviewer"]
    API["FastAPI backend"]
    Ingest["Authorized input and privacy validation"]
    Preprocess["DICOM preprocessing"]
    Agent["LangGraph orchestration"]
    Density["Density model"]
    Lesion["Lesion detector"]
    Cancer["Malignancy model"]
    Prior["Prior-study comparison"]
    Assessment["Assessment and uncertainty policy"]
    Validation["Structured evidence validator"]
    Template["Deterministic report template"]
    LLM["Optional LLM drafting"]
    Review["Draft and review service"]
    Store[("Research metadata and artifacts")]
    PACS["Orthanc PACS sandbox"]
    Desktop --> API
    Mobile --> API
    Reviewer --> Desktop
    API --> Ingest
    PACS <--> Ingest
    Ingest --> Preprocess
    Preprocess --> Agent
    Agent --> Density
    Agent --> Lesion
    Agent --> Cancer
    Agent --> Prior
    Density --> Assessment
    Lesion --> Assessment
    Cancer --> Assessment
    Prior --> Assessment
    Assessment --> Validation
    Validation --> Template
    Template --> Review
    Template --> LLM
    Validation --> Review
    LLM --> Review
    Review <--> Store
    Review --> API
```

The evidence validator gates template drafting and optional LLM drafting. The review service also accepts structured results when text generation fails or an abstention requires human review. Any generated or revised draft must pass evidence consistency checks before approval; technical failures are not BI-RADS 0.

## 4. Data Flow and AI Workflow

### 4.1 Training and evaluation pipeline

```mermaid
flowchart TD
    Sources["Authorized research datasets"] --> Audit["Audit metadata and reference labels"]
    Audit --> Split["Patient-level split and overlap checks"]
    Split --> Train["Training cohort"]
    Split --> Val["Validation cohort"]
    Split --> Test["Frozen internal test cohort"]
    Train --> Prep["Versioned preprocessing and training-only augmentation"]
    Prep --> Fit["Train baseline and candidate models"]
    Fit --> Tune["Select model and calibrate thresholds"]
    Val --> Tune
    Tune --> Freeze["Freeze model, transforms and thresholds"]
    Freeze --> Evaluate["Independent evaluation"]
    Test --> Evaluate
    External["Compatible external cohort if accessible"] --> Evaluate
    Evaluate --> Report["Metrics, error analysis and limitations"]
```

### 4.2 Inference and report generation

```mermaid
flowchart TD
    Start["Import de-identified study"] --> Check{"Input valid and supported?"}
    Check -->|No| Reject["Return error or request review"]
    Check -->|Yes| Prepare["Decode and normalize views"]
    Prepare --> Run["Call relevant vision tools"]
    Run --> Evidence["Collect structured findings and evidence"]
    Evidence --> Gate{"Complete enough, valid and confident?"}
    Gate -->|No| Abstain["Record abstention and reason"]
    Gate -->|Yes| Draft["Generate deterministic template; optional LLM draft"]
    Draft --> Verify{"Report consistent with evidence?"}
    Verify -->|No| Abstain
    Verify -->|Yes| Review["Pending human review"]
    Abstain --> Review
    Review --> Decision{"Reviewer decision"}
    Decision -->|Revise| Review
    Decision -->|Reject| Rejected["Rejected"]
    Decision -->|Approve| Approved["Reviewed research report"]
```

## 5. UML — Preliminary Design

### 5.1 Use-case view

```mermaid
flowchart LR
    Researcher["Researcher"]
    Reviewer["Reviewer"]
    subgraph System["Mammogram AI research system"]
        Import(["Import and inspect study"])
        Analyze(["Run analysis"])
        Inspect(["Inspect findings and overlays"])
        Chat(["Ask evidence-linked questions"])
        Review(["Review, revise or reject draft"])
        Export(["Export research report"])
        Train(["Train and evaluate models"])
    end
    Researcher --- Import
    Researcher --- Analyze
    Researcher --- Train
    Reviewer --- Inspect
    Reviewer --- Chat
    Reviewer --- Review
    Reviewer --- Export
    Analyze -.-> Inspect
```

### 5.2 Class diagram

```mermaid
classDiagram
    class Study {
        +study_id: str
        +patient_key: str
        +status: str
        +validate_views()
    }
    class MammogramImage {
        +image_id: str
        +laterality: str
        +view: str
        +artifact_ref: str
    }
    class DicomProcessor {
        +validate()
        +deidentify()
        +preprocess()
    }
    class VisionTool {
        <<interface>>
        +predict(study) ToolResult
    }
    class DensityTool
    class LesionTool
    class MalignancyTool
    class PriorComparisonTool
    class ToolResult {
        +model_version: str
        +target_unit: str
        +target_ref: str
        +reference_standard: str
        +calibration_version: str
        +failure_code: str
        +status: str
    }
    class Finding {
        +finding_id: str
        +finding_type: str
        +image_id: str
        +evidence_ref: str
    }
    class AgentWorkflow {
        +run(study) AnalysisResult
    }
    class AnalysisResult {
        +analysis_id: str
        +assessment: str
        +abstained: bool
    }
    class ReportDraft {
        +report_id: str
        +findings: str
        +impression: str
        +review_status: str
    }
    class ReviewDecision {
        +decision: str
        +reviewer_key: str
        +timestamp: datetime
    }
    Study "1" *-- "1..*" MammogramImage
    DicomProcessor ..> Study
    VisionTool <|.. DensityTool
    VisionTool <|.. LesionTool
    VisionTool <|.. MalignancyTool
    VisionTool <|.. PriorComparisonTool
    VisionTool ..> ToolResult
    AgentWorkflow ..> VisionTool
    AgentWorkflow ..> AnalysisResult
    Study "1" --> "0..*" AnalysisResult
    AnalysisResult "1" *-- "0..*" ToolResult
    ToolResult "1" *-- "0..*" Finding
    Finding --> MammogramImage
    AnalysisResult "1" --> "0..*" ReportDraft
    ReportDraft "1" --> "0..*" ReviewDecision
```

### 5.3 Sequence diagram

```mermaid
sequenceDiagram
    actor User as Researcher or reviewer
    participant UI as Client
    participant API as FastAPI
    participant D as DICOM processor
    participant A as Agent
    participant M as Vision tools
    participant L as Report generator
    participant S as Storage
    User->>UI: Import study
    UI->>API: Submit study
    API->>D: Validate and preprocess
    alt Unsupported or invalid input
        D-->>API: Input/privacy validation failure
        API-->>UI: Error or review required
    else Valid input
        D-->>API: Prepared study
        API->>S: Save study metadata
        API->>A: Analyze study
        A->>M: Execute applicable model tools
        M-->>A: Structured results and evidence
        A->>A: Validate evidence and uncertainty
        alt Abstention or tool failure
            A->>S: Save available results and review flag
        else Validated evidence
            A->>L: Template draft from validated facts; optional LLM
            L-->>A: Draft report
            A->>A: Check report consistency
            A->>S: Save results and pending draft or review flag
        end
        A-->>API: Analysis status and result reference
        API-->>UI: Findings, overlays and review status
        User->>UI: Review or revise results
        UI->>API: Submit review decision
        API->>S: Record decision and audit event
        API-->>UI: Updated review status
    end
```

## 6. Logical Data Model — ERD

Storage engine, field types and migrations remain undecided. Image files and model weights are separate artifacts, not database blobs by default.

```mermaid
erDiagram
    PATIENT ||--o{ STUDY : has
    STUDY ||--|{ IMAGE : contains
    STUDY ||--o{ ANALYSIS : receives
    ANALYSIS ||--o{ TOOL_RESULT : contains
    MODEL_VERSION ||--o{ TOOL_RESULT : produces
    TOOL_RESULT ||--o{ FINDING : describes
    IMAGE ||--o{ FINDING : localizes
    ANALYSIS ||--o{ REPORT : drafts
    REPORT ||--o{ REVIEW : receives

    PATIENT {
        string patient_key PK
    }
    STUDY {
        string study_id PK
        string patient_key FK
        string status
    }
    IMAGE {
        string image_id PK
        string study_id FK
        string laterality
        string view
        string artifact_ref
    }
    ANALYSIS {
        string analysis_id PK
        string study_id FK
        string pipeline_version
        boolean abstained
        string status
    }
    MODEL_VERSION {
        string model_version_id PK
        string task
        string checkpoint_ref
    }
    TOOL_RESULT {
        string result_id PK
        string analysis_id FK
        string model_version_id FK
        string target_unit
        string target_ref
        string reference_standard
        string calibration_version
        string failure_code
        string status
    }
    FINDING {
        string finding_id PK
        string result_id FK
        string image_id FK
        string finding_type
        string evidence_ref
    }
    REPORT {
        string report_id PK
        string analysis_id FK
        string assessment
        string content_ref
        int revision
        string status
    }
    REVIEW {
        string review_id PK
        string report_id FK
        string reviewer_key
        string decision
        datetime timestamp
    }
```

This initial schema treats FINDING as an image-localized finding. Study/breast-level scores belong to structured TOOL_RESULT outputs. Pseudonymous identifiers are still subject to applicable data-use and privacy requirements.

## 7. Proposed Repository Structure

README, .gitignore, research bibliography and Phase 1 documentation are present. Implementation paths below are planned.

```text
Breast_Cancer_Mammogram_AI_Agent/
|-- README.md
|-- .gitignore
|-- research/
|   |-- REFERENCES.md
|   |-- PHASE_1_REVIEW.md
|   |-- ACR_V2025_MAMMOGRAPHY_REVIEW.md
|   `-- CORE_PAPER_APPRAISAL.md
|-- docs/
|   |-- requirements/
|   |   |-- PHASE_1_REQUIREMENTS.md
|   |   |-- EVALUATION_PROTOCOL.md
|   |   `-- PROPOSAL_TRACEABILITY.md
|   |-- architecture/ (planned)
|   `-- decisions/
|       `-- PHASE_1_DECISIONS.md
|-- configs/
|-- src/
|   `-- mammogram_ai/
|       |-- domain/
|       |-- data/
|       |-- preprocessing/
|       |-- models/
|       |-- training/
|       |-- evaluation/
|       |-- agent/
|       |-- reporting/
|       |-- api/
|       |-- storage/
|       `-- pacs/
|-- apps/
|   `-- kivy_client/
|-- scripts/
|-- notebooks/
|-- tests/
|   |-- unit/
|   |-- integration/
|   `-- end_to_end/
|-- deploy/
|-- .github/workflows/
`-- pyproject.toml
```

Local-only dataset directories, checkpoints, credentials and sensitive output artifacts must not be tracked by Git. The exact package layout can change before implementation.

## 8. Proposed Technology Stack

| Layer | Candidate | Status |
| --- | --- | --- |
| Programming | Python | Planned |
| DICOM | pydicom | Planned |
| ML framework | PyTorch | Planned |
| Classification | ConvNeXt / simpler baselines | Evaluate |
| Detection | YOLO / detector baseline | Evaluate |
| Transfer learning | Mammo-CLIP | Evaluate |
| Agent orchestration | LangGraph | Planned |
| Report drafting | Deterministic template; GPT or Claude integration | Template-first MVP; full-project LLM integration pending authorization/evaluation |
| Backend | FastAPI | Planned |
| Desktop and Android UI | Kivy / Buildozer | Planned |
| PACS integration | Orthanc / DICOMweb | Planned |
| Deployment | Docker | Planned |
| Metadata storage | To be selected | Undecided |

## 9. Proposed API Surface

These are draft contracts, not available endpoints. Review security, resource ownership, schema and synchronous/asynchronous processing choices before implementation.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | /health | Service readiness |
| POST | /studies | Import a validated de-identified study |
| GET | /studies/{study_id} | Retrieve study metadata and processing status |
| POST | /studies/{study_id}/analyses | Request an analysis |
| GET | /analyses/{analysis_id} | Retrieve structured results and status |
| GET | /analyses/{analysis_id}/overlays | Retrieve image-linked evidence |
| GET | /analyses/{analysis_id}/reports | Retrieve drafts and review state |
| POST | /reports/{report_id}/reviews | Record an authorized reviewer decision |

The service host and port will be configurable. Student section number 103 imposes no networking or port requirement.

## 10. Research, Evaluation and Safety

- [Research library and reading order](research/REFERENCES.md).
- Use authorized datasets and preserve data provenance, label definitions and patient-level splits.
- Do not report clinical performance before actual validation. Report per-task results, uncertainty, failure cases and limitations.
- Use calibrated abstention and explicit review states; never present a draft as a finalized clinical diagnosis.
- Do not send identifiable patient data or restricted images to external LLM services.
- Evaluate the LLM separately for evidence fidelity, omissions, laterality and unsupported statements.
- Keep the system modular so experiments can replace models without rewriting clients or agent logic.

## 11. Setup and Project Status

Installation and run commands will be added once the environment and executable entry points exist. No working application, trained weights, benchmark results or clinical approvals are claimed at this stage.

This README is the project's living planning and architecture document. Major changes should be reflected in the progress checklist, relevant diagrams, and Git history.
