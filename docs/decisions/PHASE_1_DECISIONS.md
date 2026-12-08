# Phase 1 — Architecture audit and decisions

2026-12-08. Accepted as provisional engineering baseline pending data audit and supervisor feedback. See [requirements](../requirements/PHASE_1_REQUIREMENTS.md) and [evidence review](../../research/PHASE_1_REVIEW.md). No implemented system is implied.

| ADR | Decision | Rationale / alternatives |
|---|---|---|
| 001 | Modular specialized vision tools, deterministic typed contracts and evidence validator; LLM optional and outside prediction path | Direct general-purpose VLM diagnosis not validated; template-first supports reproducibility. Compare LangGraph against straightforward deterministic orchestration; avoid unnecessary autonomous agents. |
| 002 | Separate breast assessment, density, image localization and pathology-linked malignancy outputs | Reference standards and units differ. Do not reuse suspicious labels as cancer truth. |
| 003 | FFDM four-view primary workflow; CBIS-DDSM separate lesion experiment; EMBED candidate outcome cohort | Avoid mixing digitized film/FFDM and lesion-level/screening-level endpoints. |
| 004 | Local-first data; no remote LLM unless terms and policy explicitly permit payload | Restrict outbound structured allowlisted facts; do not upload images/identifiers. Template or local inference is fallback. |
| 005 | Evidence validation and abstention are deterministic gates; human reviewer controls report status | No model can auto-approve or prescribe. Error/unknown separate from BI-RADS 0; category 6 requires documented pathology. |
| 006 | Baseline before complexity | Compare simple classifier/detector, then ConvNeXt, multi-view fusion and Mammo-CLIP where feasible. No architecture locked before experiments. |
| 007 | Desktop-first MVP; retain API, mobile and PACS as later full-project milestones | Scope bounded for early testing; not deletion of full deliverables. |
| 008 | Versioned artifacts and review history | Stable IDs, transforms and checksums; store binary artifacts outside Git. Decide storage engine later. |

## Audit of README diagrams

- Current architecture routes evidence through validation, but should include explicit privacy/input authorization gate and a deterministic draft template before optional LLM. Agent must not have broad file/network access.
- Current data model links FINDING to IMAGE, appropriate for boxes; breast-level scores and lesion-level pathology must use explicit unit/entity identifiers and label provenance in TOOL_RESULT. Add structured target scope, calibration version and failure code; avoid a single generic confidence field.
- Add study/breast/lesion outcome relation in later domain schema only where actual label linkage is available. Do not require cross-view lesion correspondence absent source annotation.
- Review states must distinguish technical failure, model abstention, pending review, revised, rejected and approved research report. Clinical sign-off is out of scope.
- Ensure reviewer edits invalidate prior approval and create a new revision; preserve prior versions. API and class diagrams are proposals, not implementation.
- Before training, freeze evaluation cohorts and assess pretrained overlap; before reporting, use deterministic consistency checks with human review.

## Open risk register

| Risk | Impact | Mitigation / closure condition |
|---|---|---|
| R1: no reliable FFDM pathology linkage or adequate negatives | High | Audit EMBED/other authorized cohort; restrict T3 to lesion experiment if necessary; no screening cancer claim |
| R2: patient split cannot be verified | High | Request/inspect IDs, document unit; report unresolved leakage and restrict conclusions |
| R3: small lesions erased by resizing | High | Compare high-resolution/tiled baselines, preserve coordinates and evaluate calcifications separately |
| R4: domain shift, vendor and population imbalance | High | Stratify metrics, external compatible cohort if permitted, calibration/coverage evaluation |
| R5: unauthorized or identifying data | High | Access checks, de-identification and payload gate; fail closed, no sensitive artifacts in Git |
| R6: hallucination, incorrect laterality or missed findings | High | Structured evidence, template, deterministic checks and independent review; no patient-facing use |
| R7: no specialist or supervisor review | High | Record review as pending; no clinical validation claims |
| R8: compute/data budget unavailable | Medium | Measure on actual hardware; baseline small models; defer complexity rather than fabricate performance |
| R9: model pretraining overlap | High | Verify pretraining provenance, exclude overlapping cohorts or disclose invalid independent-test claim |
| R10: independent supervisor feedback unavailable | Medium | Original proposal content reconciled; obtain supervisor feedback before claiming approval |

## Next phase handoff

Phase 2 can prepare local environment and synthetic fixtures once research scope is accepted; no authorized image acquisition until Phase 3. Remaining research reading, exact lexicon review, supervisor confirmation and scientific target finalization must not be represented as completed. Numeric performance thresholds, compute hardware, dataset-specific label mapping and external LLM selection remain provisional.

## Phase 1 follow-up — 2026-12-08

ADR-009: Original proposal traceability is documented in [PROPOSAL_TRACEABILITY.md](../requirements/PROPOSAL_TRACEABILITY.md); 103 is a student section number, not a mandatory port. Retain all full-project deliverables, including Android, local Wi-Fi demonstration and LLM integration. ADR-010: [Evaluation protocol](../requirements/EVALUATION_PROTOCOL.md) sets exploratory numeric design goals and precision rules; final cohort/hardware feasibility is a later gate and no clinical performance is asserted. ADR-011: Prefer UPMC-only Mammo-CLIP pretraining for VinDr comparisons only when provenance and licensing verify independence; otherwise exclude checkpoint. ADR-012: VinDr contains screening and diagnostic exams; stratify by indication if known and avoid screening-only generalization.
