# Research Library — Breast Cancer Mammogram AI Agent

**Scope:** Academic research prototype for four-view screening mammography (bilateral CC/MLO), lesion localization, density and malignancy estimation, BI-RADS draft reporting, calibrated abstention and radiologist review. This is not a clinically validated diagnostic system. The project is independent of the networking course; 103 is a section number, not a TCP port.

**Compiled:** 2026-12-08. This bibliography reconstructs the available Deep Research report and its source links; it is not a byte-for-byte copy of its unavailable Markdown attachment. Access conditions may change. Follow the publisher's license and dataset agreement. No copyrighted books, patient images or restricted data are mirrored here.

## Reading order

1. Clinical terminology and mammography: ACR BI-RADS, Breast Imaging, Fundamentals of Mammography.
2. Data and labels: VinDr-Mammo, CBIS-DDSM, EMBED, DICOM PS3.15 and pydicom.
3. Vision: ConvNeXt, Mammo-CLIP, multi-view modeling, lesion detection.
4. Evaluation: CLAIM, STARD-AI, TRIPOD+AI, calibration, selective prediction, external validation.
5. Clinical evidence: McKinney, MASAI, PRAIM and multicenter studies.
6. Reporting and workflow: RSNA safety guidance, LangGraph and DICOMweb.

Priority: **P1** = core reading; **P2** = implementation or validation depth; **P3** = supplementary. Publisher pages provide authoritative bibliographic metadata and full author lists. “Open” refers to accessible text, not unrestricted redistribution; “publisher” means full-text access may require a subscription.

## 1. Clinical standards and textbooks

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P1 | American College of Radiology. [BI-RADS v2025 Manual](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/BI-RADS) (2025). | Official standard; manual may require purchase | Assessment categories, density, lesion descriptors and standardized reporting. |
| P1 | ACR. [Reporting: Mammography](https://accreditationsupport.acr.org/support/solutions/articles/11000046162-reporting-mammography). | Official guidance; open | Report elements and interpreting physician responsibilities. |
| P1 | Bonnie N. Joe and Amie Y. Lee. [Breast Imaging: The Core Requisites](https://shop.elsevier.com/books/breast-imaging/joe/978-0-323-75849-9), 4th ed., Elsevier, 2022. | Textbook; paid/library | Clinical mammographic interpretation, findings and differential diagnosis. |
| P1 | Sue Williams, Kathryn Taylor and Stella Campbell. [Fundamentals of Mammography](https://shop.elsevier.com/books/fundamentals-of-mammography/williams/978-0-7020-8107-1), 3rd ed., Elsevier, 2021. | Textbook; paid/library | Image acquisition, CC/MLO positioning, quality and artifacts. |
| P2 | Debra Ikeda and Kanae Kawai Miyake. [Breast Imaging: The Requisites](https://shop.elsevier.com/books/breast-imaging-the-requisites/ikeda/978-0-323-32904-0), 3rd ed., Elsevier, 2016. | Textbook; paid/library | Additional cases; use current ACR terminology over older editions. |
| P2 | [Understanding BI-RADS Category 3](https://doi.org/10.1148/rg.240169). RadioGraphics, 2024. | Peer-reviewed review; publisher | Appropriate category 3 use and follow-up context. |
| P2 | European Commission. [European guidelines on breast cancer screening and diagnosis](https://cancer-screening-and-care.jrc.ec.europa.eu/el/ecibc/european-breast-cancer-guidelines?topic=64&usertype=60). | Official guidance; open | Clinical screening workflows and AI evidence. |

## 2. Datasets and ground truth

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P1 | Nguyen et al. (2023). [VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography](https://doi.org/10.1038/s41597-023-02100-7). Scientific Data. | Peer-reviewed; open | 5,000 four-view exams, breast-level BI-RADS/density, lesion annotations, split design. |
| P1 | [VinDr-Mammo on PhysioNet](https://www.physionet.org/content/vindr-mammo/1.0.0/), dataset DOI [10.13026/br2v-7517](https://doi.org/10.13026/br2v-7517). | Official dataset; credentialed/restricted | Obtain access and accept the data-use agreement; inspect CSV schemas and annotation definitions. |
| P1 | [CBIS-DDSM — Curated Breast Imaging Subset of Digital Database for Screening Mammography](https://www.cancerimagingarchive.net/collection/cbis-ddsm/), dataset DOI [10.7937/K9/TCIA.2016.7O02S9CY](https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY). | Official dataset; CC BY 3.0 per collection | Pathology-linked mass/calcification labels, image and ROI identifiers; digitized film domain differs from FFDM. |
| P1 | Jeong et al. (2023). [The EMory BrEast imaging Dataset (EMBED): A Racially Diverse, Granular Dataset of 3.4 Million Screening and Diagnostic Mammographic Images](https://doi.org/10.1148/ryai.220047). Radiology: Artificial Intelligence. | Peer-reviewed; [open article](https://pmc.ncbi.nlm.nih.gov/articles/PMC9885379/) | External testing, metadata, patient groups and modalities. |
| P1 | [EMBED official documentation](https://docs.hitilab.com/docs/datasets/embed) and [AWS Open Data Registry](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/). | Official dataset documentation; public subset under custom terms | Access, licensing, metadata linkage and compatible FFDM cohorts. |
| P2 | [Generalisable deep learning method for mammographic density prediction across imaging techniques and self-reported race](https://doi.org/10.1038/s43856-024-00446-6). Communications Medicine, 2024. | Peer-reviewed; open | Density prediction and robustness across imaging technique and demographic groups. |

**Label policy:** BI-RADS is a radiologist assessment, not a pathology outcome. Never turn suspicious BI-RADS values into biopsy-confirmed malignant labels. Record the reference standard and follow-up horizon. CBIS-DDSM is lesion-enriched digitized film; its prevalence is not representative of routine screening. Split by patient, including both breasts, all views, repeated studies and derived images. External testing requires compatible outcome definitions and no overlap with training/pretraining data.

## 3. Image processing and medical imaging standards

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P1 | DICOM Standards Committee. [PS3.15: Security and System Management Profiles](https://dicom.nema.org/Medical/dicom/current/output/html/part15.html), especially Annex E. | Official standard; open | De-identification, private attributes, UID handling, burned-in identifiers. |
| P1 | pydicom developers. [Pixel Data: Introduction and accessing](https://pydicom.github.io/pydicom/stable/tutorials/pixel_data/introduction.html). | Official documentation; open | Pixel decoding, transfer syntax, bit depth and pixel arrays. |
| P1 | pydicom developers. [Working with Pixel Data](https://pydicom.github.io/pydicom/stable/guides/user/working_with_pixel_data.html). | Official documentation; open | Modality/VOI transformations and display handling. |
| P2 | Geoff Dougherty. [Digital Image Processing for Medical Applications](https://www.cambridge.org/nr/titles/digital-image-processing-medical-applications). Cambridge University Press. | Textbook; paid/library | Contrast, filtering, segmentation, image quality and medical applications. |
| P2 | Ehsan Samei and Elizabeth A. Krupinski (eds.). [The Handbook of Medical Image Perception and Techniques](https://www.cambridge.org/core/books/handbook-of-medical-image-perception-and-techniques/D25C3FA40B8BC2521301F9DBA119F747), 2nd ed., Cambridge University Press. | Academic book; paid/library | Perception, observer studies and image-quality evaluation. |

**Implementation checks:** preserve high-bit-depth data until an explicit transform, handle MONOCHROME1/2 correctly, retain laterality and view metadata, compare preprocessing variants (including CLAHE and pectoral masking) with an unmodified baseline, and preserve annotation coordinates after transformations.

## 4. Deep learning and mammography architectures

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P1 | Liu et al. (2022). [A ConvNet for the 2020s](https://openaccess.thecvf.com/content/CVPR2022/html/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.html). CVPR. | Peer-reviewed; open | ConvNeXt backbone design and transfer learning. |
| P1 | Ghosh et al. (2024). [Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography](https://papers.miccai.org/miccai-2024/488-Paper0926.html). MICCAI; [DOI](https://doi.org/10.1007/978-3-031-72390-2_59). | Peer-reviewed; open conference version | Mammography-specific image-text pretraining, downstream adaptation, evaluation and leakage checks. |
| P2 | Chen et al. (2026). [Leveraging pretrained vision-language model for enhanced breast cancer diagnosis with multi-view mammography](https://doi.org/10.1002/mp.70261). Medical Physics. | Peer-reviewed; publisher | Multi-view fusion and vision-language transfer. |
| P2 | [Mammo-AGE: deep learning estimation of breast age from mammograms](https://doi.org/10.1038/s41467-025-65923-5). Nature Communications, 2025. | Peer-reviewed; open | Auxiliary representations and downstream tasks; distinguish age/risk from present malignancy. |
| P2 | [Artificial Intelligence in Breast Cancer Early Detection and Diagnosis](https://doi.org/10.1007/978-3-030-59208-0). Springer, 2021. | Academic book; publisher | Domain-specific AI methods and background. |
| P2 | [Artificial Intelligence and Imaging for Diagnostic and Treatment Challenges in Breast Care](https://doi.org/10.1007/978-3-031-77789-9). Springer, 2025. | Refereed workshop proceedings; publisher | Breast-specific imaging research and experimental approaches. |
| P3 | [Deep Learning for Computational Imaging](https://doi.org/10.1093/oso/9780198947172.001.0001). Oxford University Press, 2025. | Academic book; publisher | Computational imaging foundations and learned image representations. |
| P3 | [Artificial Intelligence and Data Analytics in Medical Imaging](https://www.routledge.com/Artificial-Intelligence-and-Data-Analytics-in-Medical-Imaging/whscheck/p/book/9781032492209). Routledge. | Edited academic book; publisher | Medical AI development and analysis. |

Model selection is experimental: compare single-view baselines with multi-view fusion, use lesion annotations for detector training, and test pretrained models on independent data. Do not assume an architecture is superior solely because it is recent.

## 5. Clinical evidence and external validation

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P1 | McKinney et al. (2020). [International evaluation of an AI system for breast cancer screening](https://doi.org/10.1038/s41586-019-1799-6). Nature. | Peer-reviewed; publisher | International evaluation, reference standards and reader comparisons. |
| P1 | Lång et al. (2023). [Artificial intelligence-supported screen reading versus standard double reading in the MASAI trial](https://pubmed.ncbi.nlm.nih.gov/37541274/). Lancet Oncology. | Peer-reviewed randomized trial; publisher | Clinical workflow, workload and study design. |
| P1 | [Interval cancer, sensitivity, and specificity comparing AI-supported mammography screening with standard double reading without AI in the MASAI study](https://pubmed.ncbi.nlm.nih.gov/41620232/). The Lancet, 2026. | Peer-reviewed randomized trial; publisher | Interval cancers, sensitivity and specificity in follow-up. |
| P1 | Eisemann et al. (2025). [Nationwide real-world implementation of AI for cancer detection in population-based mammography screening](https://doi.org/10.1038/s41591-024-03408-6). Nature Medicine. | Peer-reviewed; open | PRAIM real-world evaluation and workflow limitations. |
| P1 | Kelly et al. (2026). [Diagnostic accuracy, fairness and clinical implementation of AI for breast cancer screening: results of multicenter retrospective and prospective technical feasibility studies](https://doi.org/10.1038/s43018-026-01127-0). Nature Cancer. | Peer-reviewed; open | Multicenter validation, subgroup analysis and prospective technical feasibility. |
| P2 | [Independent External Validation of Artificial Intelligence Algorithms for Automated Interpretation of Screening Mammography: A Systematic Review](https://www.sciencedirect.com/science/article/pii/S1546144021010231). JACR, 2022. | Peer-reviewed review; publisher | Evidence quality and external validation gaps. |
| P2 | [Breast cancer detection accuracy of AI in an entire screening population: a retrospective, multicentre study](https://pubmed.ncbi.nlm.nih.gov/38124111/). 2023 online publication. | Peer-reviewed; publisher | Screening population evaluation. |
| P2 | [Artificial intelligence (AI) for breast cancer screening: BreastScreen population-based cohort study of cancer detection](https://pubmed.ncbi.nlm.nih.gov/36863255/). EBioMedicine, 2023. | Peer-reviewed; publisher | Population-level performance and reference standard. |
| P2 | [External Testing of a Commercial AI Algorithm for Breast Cancer Detection at Screening Mammography](https://pubmed.ncbi.nlm.nih.gov/40072215/). Radiology: Artificial Intelligence, 2025. | Peer-reviewed; publisher | Independent performance testing. |

## 6. Calibration, abstention, bias and explainability

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P1 | Guo, Pleiss, Sun and Weinberger (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). ICML. | Peer-reviewed; open | Reliability diagrams, calibration error and temperature scaling. |
| P1 | Geifman and El-Yaniv (2019). [SelectiveNet: A Deep Neural Network with an Integrated Reject Option](https://proceedings.mlr.press/v97/geifman19a.html). ICML. | Peer-reviewed; open | Selective risk and coverage, abstention. |
| P1 | Schurz et al. (2025). [Simulating mismatch between calibration and target population in AI for mammography the retrospective VAIB study](https://doi.org/10.1038/s41746-025-01623-0). npj Digital Medicine. | Peer-reviewed; open | Calibration mismatch, threshold validity and population shifts. |
| P2 | [AI performance varies considerably across mammography devices: a multi-site and multi-vendor retrospective study](https://pubmed.ncbi.nlm.nih.gov/42645664/). Insights into Imaging, 2026. | Peer-reviewed; publisher | Vendor-specific performance and threshold transfer. |
| P2 | [Subgroup evaluation to understand performance gaps in deep learning-based classification of regions of interest on mammography](https://pubmed.ncbi.nlm.nih.gov/40198652/). PLOS Digital Health, 2025. | Peer-reviewed; open | Subgroup evaluation and limitations of ROI-only models. |
| P1 | [Quantitative evaluation of Saliency-Based Explainable artificial intelligence (XAI) methods in Deep Learning-Based mammogram analysis](https://pubmed.ncbi.nlm.nih.gov/38364587/). European Journal of Radiology, 2024. | Peer-reviewed; publisher | Quantitative lesion-localization assessment of saliency maps. |
| P2 | [Explainable Artificial Intelligence in Mammography: A Systematic Review of Methods, Evaluation Practices, and Clinical Readiness](https://pubmed.ncbi.nlm.nih.gov/42122114/). Diagnostics, 2026. | Peer-reviewed review; open | XAI evidence and validation limitations. |
| P2 | [Inflation of test accuracy due to data leakage in deep learning-based classification of OCT images](https://doi.org/10.1038/s41597-022-01618-6). Scientific Data, 2022. | Peer-reviewed; open; related modality | Transferable lessons on correlated images and split leakage. |

Grad-CAM is an explanatory overlay, not a validated detector. Report lesion localization separately using annotated boxes and FROC. Report ROC-AUC, PR-AUC where appropriate, sensitivity, specificity, confidence intervals, calibration and risk-coverage. Fit calibration/thresholds on validation data only; freeze before testing.

## 7. Research reporting standards

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P1 | CLAIM 2024 Update Panel. [Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update](https://doi.org/10.1148/ryai.240300). Radiology: Artificial Intelligence, 2024. | Consensus guideline; open | Reproducible dataset, model, training and evaluation reporting. |
| P1 | Collins et al. (2024). [TRIPOD+AI statement](https://doi.org/10.1136/bmj-2023-078378). BMJ. | Consensus guideline; open | Prediction model development and validation reporting. |
| P1 | Sounderajah et al. (2025). [The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence](https://doi.org/10.1038/s41591-025-03953-8). Nature Medicine. | Consensus guideline; open | Diagnostic accuracy, reference standards and participant selection. |

## 8. AI agent, radiology reporting and privacy

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P1 | [Best Practices for the Safe Use of Large Language Models and Other Generative AI in Radiology](https://doi.org/10.1148/radiol.241516). Radiology, 2025. | Peer-reviewed guidance; publisher | Hallucinations, reproducibility, verification and human review. |
| P2 | [Clinical Validation of a Generative Artificial Intelligence Model for Chest Radiograph Reporting: A Multicohort Study](https://doi.org/10.1148/radiol.250568). Radiology, 2025. | Peer-reviewed; publisher; related modality | Report acceptability evaluation; do not transfer performance claims to mammography. |
| P2 | [Generating patient-friendly radiology reports with a local large language model: expert evaluation of quality and readability](https://pubmed.ncbi.nlm.nih.gov/42957801/). European Radiology, 2026. | Peer-reviewed; publisher | Local processing and expert review; patient-facing simplification is a distinct task. |
| P2 | [GPT-4.1 and Llama 3.3 70 fail to detect clinically relevant errors in radiology reports in zero-shot evaluation](https://pubmed.ncbi.nlm.nih.gov/42319406/). European Radiology, 2026. | Peer-reviewed; publisher | Limits of LLM-based self-checking. |
| P1 | LangChain developers. [LangGraph workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents). | Official developer docs; open | State, routing, deterministic checks and human approval. |
| P1 | HHS. [Guidance Regarding Methods for De-identification of PHI](https://www.hhs.gov/hipaa/for-professionals/special-topics/de-identification/index.html). | Official US guidance; open | De-identification concepts; legal applicability depends on context. |
| P2 | [Disparate privacy risks from medical AI](https://doi.org/10.1038/s41586-026-10688-0). Nature, 2026. | Peer-reviewed; open | Model privacy and disparate risks. |

Agent outputs must be traceable to validated structured findings. Reject unsupported lesions, incorrect laterality, unverified clinical history and incompatible assessment/recommendation combinations. Do not send identifiable patient data to external LLM services. Keep reviewer confirmation and sign-off separate from model-generated drafts.

## 9. PACS and implementation documentation

| Priority | Reference | Access / type | What to study |
|---|---|---|---|
| P2 | DICOM Standards Committee. [PS3.18 Web Services](https://dicom.nema.org/medical/dicom/2026b/output/chtml/part18/chapter_10.html). | Official standard; open | QIDO-RS, WADO-RS and STOW-RS for imaging interoperability. |
| P2 | Orthanc developers. [DICOMweb plugin](https://orthanc.uclouvain.be/book/plugins/dicomweb.html). | Official developer docs; open | Lab PACS integration. |

## 10. Before training

- [ ] Read current ACR terminology and establish task-specific labels.
- [ ] Review dataset agreements, patient-level split and image modality.
- [ ] Establish baselines and explicit test metrics using CLAIM and STARD-AI.
- [ ] Preserve DICOM metadata needed for laterality and image references without identifiers.
- [ ] Plan separate validation of density, pathology-linked malignancy, localization and report factuality.
- [ ] Document abstention, external validation limits and human oversight.

This is a curated reading library, not a systematic review, a clinical protocol or a claim of model performance.

## Phase 1 citation audit — 2026-12-08

See [core paper appraisal and source access log](CORE_PAPER_APPRAISAL.md) and [ACR review](ACR_V2025_MAMMOGRAPHY_REVIEW.md). The audit distinguishes full article inspection, abstracts/indexed passages, official documentation, and unavailable paid texts; no complete full-text review of all references is claimed. Add [MASAI 2025 screening performance](https://doi.org/10.1016/S2589-7500(24)00267-X), [Buderer sample-size planning](https://pubmed.ncbi.nlm.nih.gov/8870764/), and [Riley external validation sample size](https://www.bmj.com/content/384/bmj-2023-074821) for evaluation planning. See [protocol](../docs/requirements/EVALUATION_PROTOCOL.md). VinDr includes screening and diagnostic exams and its exam-level split does not independently prove patient disjointness. Some Mammo-CLIP variants include VinDr in pretraining; verify provenance before testing.
