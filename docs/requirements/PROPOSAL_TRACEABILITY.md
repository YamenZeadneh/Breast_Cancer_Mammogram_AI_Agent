# Original proposal traceability — Phase 1

2026-12-08. Reconciled with retrieved content of the original uploaded proposal (Breast_Cancer_Mammogram_AI_Agent_probosal.docx). No separate instructor rubric or approval was retrieved. This matrix is a requirements reconciliation, not evidence of implementation. User's later explicit clarification overrides the proposal's networking context: 103 is a section number, not a required TCP port; project independent of networking course. Do not publish personal details from the proposal.

| ID | Original proposal requirement | Design disposition / delivery phase |
|---|---|---|
| P01 | De-identified four-view DICOM; optional priors/intake; incomplete views flagged | FR-01/02/05, Phase 3–4; optional priors later, unknown fields preserved |
| P02 | Remove identifiers and burned-in text; verify data-use terms | NFR-01, Phase 3–4; fail closed, local-first |
| P03 | Findings, confidence, density, lesion boxes/Grad-CAM | T1/T2/T3, FR-03/04, Phase 5–6; Grad-CAM optional separately labeled attribution, not box substitute |
| P04 | Draft Findings, Impression, BI-RADS, Recommended Follow-up | FR-06/07, Phase 7; retain Findings/Impression and reviewer-controlled recommended follow-up field; default not provided, never autonomous management |
| P05 | BI-RADS 1–5, 0/6 reviewer confirmation, calibrated abstention and radiologist final sign-off | T4 and CL-06–08, Phase 6–7; research reviewer status not clinical sign-off; actual clinical interpretation remains radiologist responsibility and outside prototype |
| P06 | Kivy desktop upload/overlays/chat/simulated worklist/sign-off | FR-08/10, Phase 9; desktop-first initial MVP, retain chat, worklist and sign-off simulation for full project |
| P07 | FastAPI backend, GPT/Claude drafting approved de-identified tool outputs | FR-06/10, Phase 7–8; deterministic template first, compare LLMs if authorized; required LLM integration for full project subject to privacy/availability, fallback template not a substitute for full-project requirement |
| P08 | Android APK via Buildozer, calls PC over Wi-Fi | FR-10, Phase 9; configurable host/port, local network demonstration with authorization/security; no mandated port or course networking requirement |
| P09 | VinDr-Mammo, CBIS-DDSM, patient-level split | T1–4, NFR-07, Phase 3; EMBED optional compatible additional cohort, not replacement for required datasets |
| P10 | pydicom/native bit depth, breast crop, MLO pectoral removal, CLAHE | Phase 4; implement crop/coordinate mapping; compare pectoral removal and CLAHE as ablations, not apply automatically if detrimental |
| P11 | ConvNeXt/YOLO options, LangGraph tools | Phase 5/7; evaluate candidate backbones/detectors and implement constrained LangGraph orchestration after simple baselines |
| P12 | ROC-AUC, sensitivity, specificity, calibration, abstention coverage and lesion FROC | Evaluation protocol, Phase 6; separate endpoints, uncertainty intervals, frozen thresholds |
| P13 | Standalone academic project | All phases; no networking-course requirement; no port 103 constraint |

## Decisions requiring human feedback

- Initial development MVP is deliberately smaller than final project; all P01–P12 remain planned except the explicitly corrected networking port. Full project includes malignancy and BI-RADS research tasks, LLM drafting, desktop and Android, evidence chat and API. Prior comparison depends on valid matched priors. PACS sandbox is an additional planned feature, not a substituted proposal requirement.
- Safety scope is retrospective research, not clinical use. Final clinical management and sign-off remain outside the software. Any scope/requirements changes require supervisor confirmation. No contact/feedback/approval obtained from supervisor or specialists; review remains open.
- Provide the matrix and [requirements](PHASE_1_REQUIREMENTS.md) to supervisor; record approval/change requests with date, role, document revision and disposition. Do not represent a draft matrix as instructor acceptance.
