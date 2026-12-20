"""Isolated model worker. Shares the existing inference and preprocessing code."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

from .core import (Case, Prediction, PROFILES, ROOT, RUNTIME, RESULT_PREFIX, ERROR_PREFIX)

MODEL_SOURCE = ROOT / "python files"
sys.path.insert(0, str(MODEL_SOURCE))


def png_pixels(path):
    """Reject screenshots, ordinary PNGs and incorrectly shaped inputs."""
    from PIL import Image
    import numpy as np

    with path.open("rb") as f:
        header = f.read(29)
    if (len(header) != 29 or header[:8] != b"\x89PNG\r\n\x1a\n"
            or header[12:16] != b"IHDR" or header[24:26] != b"\x10\x00"):
        raise ValueError("PNG input must be a project-preprocessed 16-bit grayscale image.")
    w, h = struct.unpack(">II", header[16:24])
    if not (1 <= w <= 1024 and 1 <= h <= 1024):
        raise ValueError("Processed PNG must fit within 1024 × 1024 pixels.")
    with Image.open(path) as image:
        pixels = np.asarray(image)
    if pixels.ndim != 2 or pixels.shape != (h, w) or pixels.min() == pixels.max():
        raise ValueError("Empty or invalid grayscale PNG.")
    digest = hashlib.sha256()
    digest.update(struct.pack(">II", w, h))
    digest.update(pixels.astype("<u2", copy=False).tobytes())
    return digest.hexdigest()


def dicom_to_png(path, output, side, view):
    """Match CBIS-DDSM/CMMD 1024px Lanczos + intensity preprocessing."""
    import pydicom
    import numpy as np
    from PIL import Image
    from image_processing import prepare_image

    ds = pydicom.dcmread(path)
    modality = str(ds.get("Modality", "")).upper()
    if modality and modality != "MG":
        raise ValueError("DICOM must contain a mammogram (MG).")
    photo = str(ds.get("PhotometricInterpretation", ""))
    if photo not in ("MONOCHROME1", "MONOCHROME2"):
        raise ValueError("Expected a grayscale mammogram DICOM.")
    actual_side = str(ds.get("ImageLaterality") or ds.get("Laterality") or "").upper()
    if actual_side and actual_side != side:
        raise ValueError("DICOM laterality does not match the selected breast.")
    actual_view = str(ds.get("ViewPosition", "")).strip().upper()
    if not actual_view and ds.get("ViewCodeSequence"):
        meaning = str(ds.ViewCodeSequence[0].get("CodeMeaning", "")).lower().replace("-", "").replace(" ", "")
        actual_view = {"craniocaudal": "CC", "mediolateraloblique": "MLO"}.get(meaning, "")
    if actual_view and actual_view != view:
        raise ValueError("DICOM view does not match its CC/MLO slot.")
    if (int(ds.get("NumberOfFrames", 1)) != 1 or int(ds.get("SamplesPerPixel", 1)) != 1
            or int(ds.Rows) * int(ds.Columns) > 50_000_000):
        raise ValueError("Only single-frame, grayscale mammograms up to 50 million pixels are supported.")
    pixels = ds.pixel_array
    if pixels.ndim != 2:
        raise ValueError("Expected one grayscale mammogram.")
    image = Image.fromarray(pixels).convert("F")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    x = np.asarray(image)
    os.environ["MAMMO_DEVICE"] = "cpu"
    prepared = prepare_image(-x if photo == "MONOCHROME1" else x)
    prepared.save(output, format="PNG", compress_level=2)
    # Only compare IDs internally. Never return or persist them.
    return str(ds.get("PatientID", "")).strip()


def prepare_case(case, directory):
    slots = case.inputs()
    paths, hashes, patient_ids = [], [], set()
    for view, path in slots:
        target = directory / f"{case.side}-{view}.png"
        patient = dicom_to_png(path, target, case.side, view)
        if patient:
            patient_ids.add(patient)
        digest = png_pixels(target)
        if digest in hashes:
            raise ValueError("Duplicate image pixels detected across the view slots.")
        hashes.append(digest)
        paths.append(target)
    if len(patient_ids) > 1:
        raise ValueError("Selected DICOMs have different patient IDs.")
    # Pixel-set key (independent of input file names or order); never transmitted to LLM.
    fingerprint = hashlib.sha256("".join(sorted(hashes)).encode()).hexdigest()
    return paths, fingerprint


def predict(case, profile, cpu=False, scorer=None, work_dir=None):
    RUNTIME.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="case-", dir=work_dir or RUNTIME) as folder:
        paths, fingerprint = prepare_case(case, Path(folder))
        if scorer is None:
            import torch
            torch.set_num_threads(min(4, os.cpu_count() or 1))
            from predict_breast import score
            scorer = score
        value, cutoff = scorer(paths, cpu, profile)
        return Prediction(profile, float(value), float(cutoff), len(paths), fingerprint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", required=True, choices=("L", "R"))
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--cc", default="")
    parser.add_argument("--mlo", default="")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    try:
        result = predict(Case(args.side, args.cc, args.mlo, True), args.profile, args.cpu, work_dir=args.work_dir)
        print(RESULT_PREFIX + json.dumps(result.__dict__, allow_nan=False), flush=True)
    except FileNotFoundError:
        print(ERROR_PREFIX + json.dumps({"error": "Input or model asset missing. Check Application/README.md for the required weights."}), flush=True)
        return 1
    except ImportError:
        print(ERROR_PREFIX + json.dumps({"error": "Missing dependency. Install matching PyTorch/TorchVision and requirements.txt."}), flush=True)
        return 1
    except ValueError as exc:
        # Avoid echoing untrusted input paths or identifiers from model/DICOM dependency errors.
        msg = str(exc)
        allowed_prefixes = ("PNG input", "Processed PNG", "Empty or invalid", "DICOM must",
                            "Expected a grayscale", "DICOM laterality", "DICOM view", "Only single-frame",
                            "Expected one grayscale", "Duplicate image", "Selected DICOMs", "Unexpected weights",
                            "Invalid prediction", "Select ", "Confirm ", "Choose ", "The same file")
        safe = msg if msg.startswith(allowed_prefixes) else "Invalid input or incompatible model assets. Verify the selected files and weights."
        print(ERROR_PREFIX + json.dumps({"error": safe}), flush=True)
        return 1
    except Exception:
        print(ERROR_PREFIX + json.dumps({"error": "Inference failed. Verify assets, DICOM decoder and available RAM/VRAM; try Hybrid or CPU."}), flush=True)
        return 1
    # Same workaround as the project's Windows runner, after files and output are closed.
    if sys.platform == "win32" and sys.version_info[:2] == (3, 15):
        import torch
        if torch.__version__.startswith("2.14.1"):
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
