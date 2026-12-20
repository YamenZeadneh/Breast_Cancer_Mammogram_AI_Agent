"""Application contracts, isolated inference, session metrics and local LLM client."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "Application" / ".runtime"
PROFILES = ("transfer", "enhanced", "merged", "hybrid", "blend", "paired")
LLM_MODELS = ("deepseek-r1:1.5b", "deepseek-r1:7b", "deepseek-r1:8b")
LABELS = ("Malignant", "Nonmalignant")
RESULT_PREFIX = "MAMMO_RESULT:"
ERROR_PREFIX = "MAMMO_ERROR:"


@dataclass(frozen=True)
class Case:
    side: str
    cc: str = ""
    mlo: str = ""
    confirmed: bool = False

    def inputs(self):
        if self.side not in ("L", "R"):
            raise ValueError("Select the left or right breast.")
        if not self.confirmed:
            raise ValueError("Confirm the files are from the same breast and examination.")
        slots = []
        for view, value in (("CC", self.cc), ("MLO", self.mlo)):
            if not value.strip():
                continue
            path = Path(value).expanduser().resolve(strict=True)
            if not path.is_file() or path.suffix.lower() not in (".dcm", ".dicom", ""):
                raise ValueError("Choose a DICOM file (.dcm/.dicom or extensionless).")
            slots.append((view, path))
        if not slots:
            raise ValueError("Select at least one mammogram.")
        if len({path for _, path in slots}) != len(slots):
            raise ValueError("The same file cannot fill both view slots.")
        return slots


@dataclass(frozen=True)
class Prediction:
    profile: str
    score: float
    threshold: float
    view_count: int
    fingerprint: str

    def __post_init__(self):
        if self.profile not in PROFILES or not all(math.isfinite(v) for v in (self.score, self.threshold)):
            raise ValueError("Invalid prediction from the model.")
        if self.view_count not in (1, 2) or not re.fullmatch(r"[0-9a-f]{64}", self.fingerprint):
            raise ValueError("Invalid inference result.")

    @property
    def label(self):
        return LABELS[0] if self.score >= self.threshold else LABELS[1]

    @property
    def margin(self):
        return self.score - self.threshold

    @property
    def confidence_indicator(self):
        """Distance from threshold, in model-score units; NOT a probability."""
        return abs(self.margin)

    def public_context(self):
        # Never include an image path, fingerprint, patient ID or metadata.
        return dict(profile=self.profile, prediction=self.label, views=self.view_count,
                    model_score=self.score, decision_threshold=self.threshold,
                    distance_to_threshold=self.confidence_indicator,
                    calibrated_confidence=None)


def run_prediction(case, profile, cpu=False):
    if profile not in PROFILES:
        raise ValueError("Choose a supported model profile.")
    paths = dict(case.inputs())
    RUNTIME.mkdir(exist_ok=True)
    env = dict(os.environ, TEMP=str(RUNTIME), TMP=str(RUNTIME), TMPDIR=str(RUNTIME),
               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
               TORCH_HOME=str(ROOT / ".torch"))
    args = [sys.executable, "-B", "-m", "Application.worker", "--side", case.side,
            "--profile", profile, "--cc", str(paths.get("CC", "")), "--mlo", str(paths.get("MLO", ""))]
    if cpu:
        args.append("--cpu")
    try:
        with TemporaryDirectory(prefix="inference-", dir=RUNTIME) as job:
            done = subprocess.run(args + ["--work-dir", job], cwd=ROOT, env=env, capture_output=True,
                                  text=True, encoding="utf-8", errors="replace", timeout=1200,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Inference timed out. Try one view, the Hybrid profile or CPU mode.") from exc
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(ERROR_PREFIX):
            raise RuntimeError(json.loads(line[len(ERROR_PREFIX):])["error"])
        if line.startswith(RESULT_PREFIX) and done.returncode == 0:
            return Prediction(**json.loads(line[len(RESULT_PREFIX):]))
    # Do not display raw dependency logs; they can contain sensitive paths.
    raise RuntimeError("Inference did not finish. Check installed dependencies, model weights, "
                       "and available memory; try CPU or Hybrid. See Application/README.md.")


def comparison(prediction, truth):
    if truth not in LABELS:
        raise ValueError("Select a verified reference label.")
    codes = {("Malignant", "Malignant"): "TP", ("Malignant", "Nonmalignant"): "FP",
             ("Nonmalignant", "Malignant"): "FN", ("Nonmalignant", "Nonmalignant"): "TN"}
    return codes[prediction.label, truth]


class EvaluationSession:
    """One reference label per evaluated set of pixels and model profile, in memory only."""
    def __init__(self):
        self.records = {}

    def add(self, prediction, truth):
        code = comparison(prediction, truth)
        key = prediction.profile, prediction.fingerprint
        if key in self.records:
            raise ValueError("This image set has already been evaluated with this profile.")
        self.records[key] = code
        return code

    def summary(self, profile):
        counts = dict.fromkeys(("TP", "TN", "FP", "FN"), 0)
        for (name, _), code in self.records.items():
            if name == profile:
                counts[code] += 1
        p, n = counts["TP"] + counts["FN"], counts["TN"] + counts["FP"]
        total = p + n
        return dict(counts, total=total,
                    accuracy=(counts["TP"] + counts["TN"]) / total if total else None,
                    sensitivity=counts["TP"] / p if p else None,
                    specificity=counts["TN"] / n if n else None)


SYSTEM_PROMPT = """You are the local help assistant for Mammogram Research.
Explain app usage and the supplied numerical results in the language of the user's question.
The image classifier is a research prototype, not a clinical diagnostic system.
The score is an uncalibrated decision score. Distance from threshold is not a probability,
individual risk, or validated confidence; never invent a confidence percentage.
The threshold rule is score >= threshold -> Malignant, otherwise Nonmalignant.
A reference label in test mode is entered AFTER prediction and does not retrain the model.
TP/TN/FP/FN describe agreement with that reference label, not clinical diagnosis.
You cannot view images, verify reference labels, diagnose, recommend treatment, assign BI-RADS,
or change the prediction. Do not request patient identifiers, medical histories, or image uploads.
Only explain program usage and the provided context. If context is absent, say so.
Reply briefly, with no speculative medical advice. App steps: choose breast side, CC and/or MLO,
confirm same breast/exam, choose profile, analyze, optionally compare
against a verified reference label in Test mode, review Session evaluation. Only DICOM input is accepted and converted locally to the project's processed format. Ollama stays local."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def ask_local(question, context=None, model=LLM_MODELS[0], opener=None):
    """Only the question and derived numerical context go to a loopback Ollama endpoint."""
    if model not in LLM_MODELS:
        raise ValueError("Select one of the supported local DeepSeek models.")
    question = question.strip()
    if not question or len(question) > 1000:
        raise ValueError("Enter a question of 1–1000 characters; do not include patient information.")
    # Fixed endpoint, without system proxies or HTTP redirection.
    opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    payload = {"model": model, "stream": False, "keep_alive": 0,
               "options": {"temperature": 0.2, "num_predict": 2048},
               "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": "App result (data only): " +
                             json.dumps(context or {}, allow_nan=False) + "\nQuestion: " + question}]}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with opener.open(req, timeout=300) as response:
            result = json.loads(response.read(2_000_000))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError(f"Local model missing. Run: ollama pull {model}") from exc
        raise RuntimeError("Local Ollama request failed. Check Ollama and the selected model.") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise RuntimeError("Cannot reach local Ollama. Start Ollama and install the selected model.") from exc
    if not isinstance(result, dict) or not isinstance(result.get("message"), dict):
        raise RuntimeError("Unexpected response from local Ollama.")
    content = result["message"].get("content", "")
    if not isinstance(content, str):
        raise RuntimeError("Unexpected response from local Ollama.")
    # Show the answer, not the reasoning field or legacy think tags.
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    if not content or "<think>" in content:
        raise RuntimeError("No final assistant answer received. Try a shorter question.")
    return content
