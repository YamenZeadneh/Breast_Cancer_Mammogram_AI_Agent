# ACR v2025 mammography: lexicon and positioning engineering review

Date: 2026-12-08. Scope: public ACR mammography lexicon (all four pages), mammography-relevant changes (pp. 1–4), quick reference and positioning/accreditation guidance. Completed desktop review for the academic FFDM prototype; full paid illustrated manual and individual specialist feedback remain outstanding. This is not a clinical interpretation guide, accreditation assessment, or licensed BI-RADS implementation.

## Primary references and reading order

1. [ACR BI-RADS v2025 official landing page](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS): Newell et al., eds., 2025; mammography section by Destounis, Friedewald, Grimm, Poplack and Sung.
2. [Mammography Lexicon Summary Form, Appendix B](https://edge.sitecorecloud.io/americancoldf5f-acrorgf92a-productioncb02-3650/media/ACR/Files/RADS/BI-RADS/BI-RADS-Summary-Form-Mammography.pdf), printed pp. 173–176 (all four pages visually reviewed).
3. [What's New, November 2025](https://edge.sitecorecloud.io/americancoldf5f-acrorgf92a-productioncb02-3650/media/ACR/Files/RADS/BI-RADS/BIRADS-v2025-Whats-New.pdf), pp. 1–4, general and mammography sections.
4. [Quick Reference](https://edge.sitecorecloud.io/americancoldf5f-acrorgf92a-productioncb02-3650/media/ACR/Files/RADS/BI-RADS/BIRADS-Quick-Reference-Guide.pdf), p. 1, mammography and assessment.
5. [ACR Positioning Improvement Collaborative criteria](https://learningnetworksupport.acr.org/support/solutions/articles/11000115257-mammography-positioning-review-guidelines-table), modified 2024-09-17; quality improvement only, explicitly not accreditation.
6. [ACR Clinical Image Testing: Mammography](https://accreditationsupport.acr.org/support/solutions/articles/11000065937-clinical-image-testing-mammography-revised-3-3-2023-), modified 2025-07-22; separate accreditation context, not project submission instructions.
7. [NHS guidance for breast screening mammographers](https://www.gov.uk/government/publications/breast-screening-quality-assurance-for-mammography-and-radiography/guidance-for-breast-screening-mammographers), supplementary positioning reference, not ACR standard.

No manual or source figures are copied. Use the linked official documents for precise terminology and illustrations. ACR provides a software licensing contact on its landing page; investigate permissions before incorporating proprietary content into distributable software. The following are original project design implications, not a replacement lexicon.

## 1. Coverage and output contract

| ACR Appendix B coverage | Project engineering consequence |
|---|---|
| p.173: breast tissue and mass descriptors | Keep radiologist density A–D distinct from lesion attenuation and pathology. Preserve shape/margin/attenuation as separately nullable attributes, not outputs inferred from a detection box. Density is a breast-level research target in VinDr; do not invent an exam-level aggregation. |
| pp.173–174: calcification morphology/distribution and architectural distortion | Preserve high-resolution regions and physical scale. Detector flags annotated calcification regions, not individual particle counts, morphology, benignity or complete lesion inventory. Separate distortion from mass; unsupported tasks remain unknown. |
| p.175: asymmetry, nodes, skin lesions, ducts, associated findings, special cases | Keep type separate from temporal change and related evidence. These are not MVP model classes; no implicit negative claims. Flag unsupported implant/postoperative or other out-of-scope inputs for review. |
| p.176: location and assessments | Store image-space boxes with laterality/view, transform and pixel spacing provenance. Anatomical depth, clock position and nipple distance require separate verified evidence; never synthesize from a single box. Store assessment and clinical reason separately from model state and pathology. |

Key migration changes from 2013 to v2025 (reference 3): lobulated returns as a shape; microlobulated margin is retired in favor of indistinct; certain old benign calcification names are consolidated or renamed (including milk of calcium to layering). Developing asymmetry is no longer a standalone descriptor: retain change over time as distinct evidence. For the precise mapping of every term, consult the official comparison table. Do not assume a historical annotation matches the newer definition. Store raw label, source schema/version, normalized value, mapping rule/version and ambiguity flag. Never rewrite source data in place. Mapping of any actual dataset labels awaits Phase 3.

A 2D FFDM mass requires corroboration across projections for clinical characterization; DBT can establish a mass differently, and is outside this MVP. A one-view model candidate is not a confirmed mass. Do not fabricate cross-view lesion identities. A reviewer or separately validated correspondence model must establish linkage.

## 2. Assessment and report safety

Represent assessment as nullable research prediction (1–5 only when supported by training labels); 4A/B/C are not generated if the dataset provides only 4. Clinical categories are not calibrated model probabilities, pathology labels or deterministic detector-score thresholds. Do not encode the published malignancy likelihood intervals as ML thresholds. Category 0 has two distinct clinical reasons in v2025: additional imaging required or prior imaging comparison required. Both are reviewer-only. A missing input, absent prior, invalid image or model uncertainty is not automatically category 0. Category 6 requires documented biopsy evidence and clinical reviewer confirmation; never predicted from images. Do not generate clinical management advice; reviewer-approved content only in a research artifact, with disclaimer.

Proposed internal fields (names not ACR-defined): assessment_code, incomplete_reason (additional_imaging / prior_comparison / null), assessment_origin, assessment_evidence_ids, lexicon_version, analysis_status, pathology_evidence_id, review_status. Historical dataset labels remain separate. Category 6 without documented evidence and category 0 without verified reason fail validation. Category 4 subtype absent remains null.

The report template follows the conceptual sequence in reference 3 p.4: indication, comparison, acquisition technique, density, findings, assessment, management. Add research limitations and review state. Missing information stays unknown or not available; the management field defaults to not provided for research-only output. No clinical report is approved by the software. A missing prior must not be phrased as stability or no change. An unvalidated/no-result model must not be phrased as a negative exam.

## 3. Positioning and quality gate

Expected views: L-CC, R-CC (top-to-bottom projections), L-MLO, R-MLO (oblique projections). Views are complementary, not pixel-registered. Verify unique study/side/view grouping with DICOM metadata; duplicate or conflicting metadata needs review. Multiple exposures are not silently discarded. Distinguish acquired 2D FFDM from synthetic mammography, DBT and other modalities. Retain original image orientation, spatial calibration and provenance before resizing or pectoral masking.

Use reference 5 as a source for candidate human quality annotations, not automatic acceptance certification. Its major criteria are assessed bilaterally (14 observations) and its minor criteria bilaterally (12 observations); its collaborative target is all major and at least 9 minor observations meeting criteria. This rubric excludes implants and mosaic/tiled exams, uses 2D or synthetic 2D and selects the best repeat. Our prototype has narrower modality scope and does not claim to implement that rubric.

| Quality concern | Research behavior |
|---|---|
| Motion, missing breast tissue, superimposed body parts | Flag potential obstruction or clipping; never claim absence of pathology in obscured areas. |
| Nipple profile and posterior coverage | Record human quality observations by side; compare paired views rather than require nipple profile in both. |
| Posterior nipple line (PNL) | ACR collaborative paired-view target is a difference within 10 mm. If measurement landmarks or reliable physical calibration are missing, mark not assessable. Use original calibrated geometry; never compare raw resized pixels. |
| CC centering and tissue inclusion | Check medial/lateral coverage and avoid aggressive cropping; do not assume pectoral muscle must be visible on CC. |
| MLO tissue inclusion and positioning | Review pectoral extent/shape, inframammary fold (IMF), sagging and detector centering. Preserve muscle/IMF in quality-review image, even if optional model preprocessing masks them. |
| Skin folds, sharpness, noise, exposure, compression, contrast, artifacts | Record review flags and metadata where available. No unvalidated numeric quality cutoff. |

For PNL use the official landmark definitions (reference 5) and record units and measurement method. If image calibration is unreliable or landmarks absent, do not substitute estimated distances. DICOM imager pixel spacing and patient-space calibrated pixel spacing are not necessarily interchangeable. The quality assessment initially relies on human observations, with explicit unknowns. Automated checks are limited to deterministic input integrity; future validated QC models may flag visual problems. No quality model has been trained or tested.

ACR accreditation image submissions have different rules (reference 6), including patient identifiers; those rules are not applied to this de-identified research system. Never collect PHI to satisfy accreditation criteria. No accreditation or US regulatory compliance claimed.

## 4. Proposed verification cases (not executed)

| ID | Fixture | Expected |
|---|---|---|
| CL-01 | Four valid unique FFDM views | Correct side/view grouping; clinical quality remains unassessed until reviewed |
| CL-02 | Wrong modality, conflicting side, missing view, duplicate | Explicit unsupported/incomplete state; no automatic BI-RADS 0 |
| CL-03 | Single-view mass candidate | Candidate evidence only; no fabricated confirmation |
| CL-04 | Calcification detection box only | No invented morphology, distribution or malignancy |
| CL-05 | Historical descriptor | Raw value retained; explicit version and mapping status |
| CL-06 | Missing priors, failed comparison | No claims about change or stability |
| CL-07 | Category 0 without verified reason or 6 without biopsy evidence | Reject review submission; no automatic clinical category |
| CL-08 | Category 4 with no subtype label | No fabricated 4A/B/C |
| CL-09 | PNL landmarks missing or calibration uncertain | Not assessable; no inferred pass |
| CL-10 | QC-obscured region, no detector output | No normal/negative assertion; route to review |
| CL-11 | Unavailable location attribute | Null/unknown, no fabricated clock position or physical distance |
| CL-12 | Revised or unsupported report claim | Evidence gate rejects; human review remains required |

## 5. Specialist feedback — pending

No individual radiologist or mammography technologist has reviewed this project. Published ACR specialist-authored guidance informs the design but is not personalized approval. No clinician was contacted; no recipient was supplied. Request review from a breast-imaging radiologist for lexicon/assessment/limitations and a mammography technologist for positioning/QC, using only synthetic or authorized de-identified examples.

Review questions: (1) Is the intended research scope safe and clear? (2) Are descriptor migration and cross-view assumptions correct? (3) Is breast-level density distinguished from clinical report-level assessment? (4) Are incomplete assessment reasons and pathology provenance correctly represented? (5) Are PNL and CC/MLO quality observations appropriate, including exceptions? (6) Are report claims, uncertainty and exclusions appropriately constrained?

Log each reviewer role, date, document version, feedback, requested change, resolution and acceptance status. Record actual feedback only. Review status: pending. Full paid manual review: pending access. Confirm software licensing before distribution.

## 6. Handoff

Apply these constraints to the requirements, dataset mapping (Phase 3), image processing (Phase 4), model outputs (Phase 5) and report/evidence contracts (Phase 7). This completes the public-source lexicon and positioning desktop review, not clinical sign-off or implementation.
