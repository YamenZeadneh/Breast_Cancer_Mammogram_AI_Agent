# Mammogram Research Studio

Local desktop application using the existing trained classifier. It is a research
prototype, not a clinical diagnostic tool. No new classifier is trained by the
application, and model assets are not replaced.

## Start

From the project root, using the same Python environment that runs the model:

```powershell
cd D:\Breast_Cancer_Mammogram_AI_Agent
git pull
python -m Application
```

Use your installed Python executable if `python` is not on PATH. On Linux, use
`python3 -m Application` if applicable. Tkinter is included in standard Windows
Python installations that include Tcl/Tk; on Linux install the distribution's
Tkinter package if needed. Check with `python -m tkinter`.

Install the project dependencies using the compatible PyTorch/TorchVision pair
already documented in the main README. The app adds no Python packages. The
default profile is **Transfer** (latest combined model). It requires the
corresponding checkpoint, EfficientNet, both DINOv2 backbones, and GMIC model
weights in their existing project paths. See the main README's Transfer and
Reproduction sections. If these local assets or memory are unavailable, select
**Hybrid** (lighter, different model) or CPU mode. The app does not install
dependencies or download weights automatically.

## Predict and test

1. Select left (L) or right (R). The model expects **one breast at a time**.
2. Browse for a CC DICOM and/or an MLO DICOM. Only genuine grayscale DICOM
   mammograms are accepted, not JPEG, PNG, or screenshots.
3. Confirm both views belong to the same breast and examination. The app checks
   available DICOM laterality, view metadata, patient IDs and duplicate pixels,
   but cannot verify identity when tags are missing. Use de-identified data.
4. Select a model profile. Leave CPU unchecked to allow CUDA where available.
5. To evaluate a known case, enable **Test model** before analyzing.
6. Click **Analyze breast**. The result is the actual saved classifier's binary
   decision, score, threshold and the magnitude of its margin from that threshold.
7. In Test mode, enter the **verified reference label** (Malignant or
   Nonmalignant) only after inference and click **Compare with reference**.
   Reference labels are never passed to the image model or used for training.
8. **Session evaluation** shows TP, TN, FP, FN, accuracy, sensitivity, and
   specificity by model profile. Undefined rates display a dash. Each comparison
   is one provided breast image set; the exact same set of processed pixels with
   the same profile cannot be added twice. Different view sets can still overlap
   patients: manually select independent reference cases for meaningful evaluation.

The score threshold rule is identical to the existing CLI: score at or above
threshold means Malignant, otherwise Nonmalignant. Distance to threshold is
**not a probability of correctness or cancer risk**. The present saved Transfer
(and other offered) profiles do not provide validated per-case calibrated
confidence. The app reports that limitation and does not manufacture percentages.
A separate independent calibration cohort is required for a defensible
probability estimate. Session test labels do not fit thresholds or calibrators.

Raw DICOMs use the same grayscale polarity, proportional Lanczos resizing to
1024 × 1024 maximum, and existing intensity enhancement as the CBIS-DDSM/CMMD
preprocessing. Intermediate 16-bit PNGs are created under
`Application/.runtime/` on the project drive and removed after inference.
Original files are never changed. Temp directories may remain after abrupt
termination: close the application and remove only that ignored runtime folder
if necessary. No exam records or identifiers are saved by the application.
Session counts are lost when the app closes or resets.

## Local assistant (optional)

Install [Ollama](https://ollama.com/download) and start it locally. Do not
enable remote or cloud models. On Windows choose a models directory on D:
**before** starting/restarting Ollama if space on C: is constrained (see the
[Ollama local FAQ](https://docs.ollama.com/faq)).

For example in PowerShell, after quitting the Ollama tray application:

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "D:\OllamaModels", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_NO_CLOUD", "1", "User")
```

Restart Ollama, then:

```powershell
ollama pull deepseek-r1:1.5b
```

The 1.5B model is the default lower-resource option; the 7B/8B models can be
selected after separately pulling them. On Linux, start `ollama serve` if not
already running. The app uses only the loopback
[Ollama chat API](https://docs.ollama.com/api/chat), blocks redirects and
bypasses proxies. It sends the question, derived model values and session counts
only, not DICOM data, file paths or patient identifiers. Do not type patient
information into questions. Model weights must be downloaded separately.

**Local assistant** explains the existing result or app usage. It cannot view
images, diagnose or change predictions. Its generated explanations can be
wrong; rely on numerical app output, not the LLM for clinical interpretation.
Classifier inference and the LLM operate separately to reduce concurrent GPU
memory use; the app remains responsive during either task.

## Code and tests

| File | Responsibility |
|---|---|
| `desktop.py` | Tkinter screens, case entry, result and evaluation displays |
| `core.py` | Input contract, prediction result, comparison, session metrics, local Ollama client |
| `worker.py` | DICOM validation and preprocessing, calls existing `predict_breast.score` in isolated subprocess |
| `test_application.py` | Unit tests with synthetic/fake cases and mock model/LLM; optional actual synthetic DICOM conversion |

```bash
python -m unittest Application.test_application -v
```

A real end-to-end smoke test still needs the original local trained files,
DICOM cases, an available display, and an installed Ollama instance. Use
de-identified cases and verify scores against the existing model runner on the
same processed views.
