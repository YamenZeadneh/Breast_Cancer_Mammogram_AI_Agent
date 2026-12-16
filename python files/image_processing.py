import os
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pydicom
from scipy.ndimage import gaussian_filter
from PIL import Image
from PIL.PngImagePlugin import PngInfo

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Datasets"
OUTPUT = ROOT / "processed Dataset"


SPACING_MM = 0.085


def check_acquisition(ds, fields):
    """Use DICOM as the authority and fill missing spacing from verified metadata."""
    if (int(fields["Rows"]),int(fields["Columns"])) != (ds.Rows,ds.Columns):
        raise ValueError("CSV dimensions disagree with DICOM")
    if fields["Photometric"] != ds.PhotometricInterpretation:
        raise ValueError("CSV photometric interpretation disagrees with DICOM")
    for column,tag in (("PixelSpacing","PixelSpacing"),("DetectorSpacing","ImagerPixelSpacing")):
        if not fields[column]:
            continue
        spacing = np.asarray(json.loads(fields[column]),dtype=float)
        if spacing.shape!=(2,) or not np.isfinite(spacing).all() or min(spacing)<=0:
            raise ValueError(f"Invalid {column}")
        actual = ds.get(tag)
        if actual is None or len(actual)==0:
            setattr(ds,tag,spacing.tolist())
        elif not np.allclose(np.asarray(actual,dtype=float),spacing,atol=0.0001):
            raise ValueError(f"CSV and DICOM disagree on {column}")


def output_size(ds):
    spacing = ds.get("PixelSpacing") or ds.get("ImagerPixelSpacing")
    if not spacing or min(spacing) <= 0:
        raise ValueError("Missing or invalid DICOM pixel spacing")
    dy, dx = map(float, spacing)
    return round(ds.Columns * dx / SPACING_MM), round(ds.Rows * dy / SPACING_MM)


def _cuda_detail(tone, valid, torch):
    # Filter tone and coverage together. Match scipy's half-sample reflection.
    # Only filter the foreground plus the largest kernel radius on each side.
    def bounds(occupied):
        indices = np.flatnonzero(occupied)
        return slice(max(0, indices[0] - 24), indices[-1] + 25)

    roi = bounds(valid.any(axis=1)), bounds(valid.any(axis=0))
    data = torch.from_numpy(np.stack((tone[roi], valid[roi]))).to("cuda")

    def smooth(sigma):
        radius = round(4 * sigma)
        weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
        current = data
        for axis in (1, 2):
            front = current.narrow(axis, 0, radius).flip([axis])
            back = current.narrow(axis, current.size(axis) - radius, radius).flip([axis])
            padded = torch.cat((front, current, back), dim=axis)
            current = torch.zeros_like(current)
            for i, coefficient in enumerate(weights / weights.sum()):
                current.add_(padded.narrow(axis, i, current.size(axis)), alpha=float(coefficient))
        return current[0] / current[1].clamp_min_(1e-6)

    detail = smooth(0.9) - smooth(6)
    result = np.zeros_like(tone)
    result[roi] = (data[0] + 0.14 * torch.tanh(detail * 7)).clamp_(0, 1).cpu().numpy()
    return result


def enhance_details(x, background):
    """Expand midtones and boost local detail without sharpening the padding."""
    valid = ~background
    low, mid, high = np.percentile(x[valid], [5, 50, 99.5])
    span = max(float(high - low), 0.04)
    tone = (0.5 + 0.31 * np.arctan((x - float(mid)) * (3.5 / span))).astype(np.float32)
    tone[background] = 0
    device = os.environ.get("MAMMO_DEVICE", "auto")
    if device != "cpu" and min(x.shape) >= 24:
        try:
            import torch
            if torch.cuda.is_available():
                result = _cuda_detail(tone, valid, torch)
                result[background] = 0
                return result
            if device == "cuda":
                raise RuntimeError("CUDA unavailable")
        except (ImportError, OSError, RuntimeError) as error:
            if device == "cuda":
                raise
            warnings.warn(f"CUDA unavailable, using CPU: {error}")
    weight = valid.astype(np.float32)

    def smooth(radius):
        coverage = gaussian_filter(weight, radius)
        return gaussian_filter(tone, radius) / np.maximum(coverage, 1e-6)

    detail = smooth(0.9) - smooth(6)
    result = np.clip(tone + 0.14 * np.tanh(detail * 7), 0, 1)
    result[background] = 0
    return result


def prepare_image(pixels, ds=None):
    x = pixels.astype(np.float32)
    padding = ds.get("PixelPaddingValue") if ds is not None else None
    if padding is not None:
        lo, hi = sorted((padding, ds.get("PixelPaddingRangeLimit", padding)))
        x[(x >= lo) & (x <= hi)] = np.nan
    if np.isnan(x).all():
        raise ValueError("Only padding found")
    low, high = np.nanmin(x), np.nanmax(x)
    if high <= low:
        raise ValueError("No contrast in image")
    x = (x - low) / (high - low)
    if ds is not None and ds.PhotometricInterpretation == "MONOCHROME1":
        x = 1 - x
    background = np.isnan(x)
    x[background] = 0
    if ds is not None and output_size(ds) != x.shape[::-1]:
        size = output_size(ds)
        x = np.array(Image.fromarray(x).resize(size, Image.Resampling.BILINEAR))
        mask = Image.fromarray(background).resize(size, Image.Resampling.NEAREST)
        background = np.asarray(mask)
    x = enhance_details(x, background)
    # Store 12 significant bits across the full PNG display range.
    codes = np.rint(x * 4095).astype(np.uint16)
    return Image.fromarray((codes << 4) | (codes >> 8))


def process_image(image_path):
    path = Path(image_path)
    # Masks already live at their final destination. Never overwrite a source ROI.
    if path.parts and path.parts[0].lower() in ("datasets","processed dataset"):
        path = ROOT / path
    elif path.parts and path.parts[0].lower() == "heatmap":
        path = OUTPUT / path
    source = (DATA / path).resolve()
    if source.is_relative_to(OUTPUT / "Heatmap"):
        with Image.open(source) as mask:
            mask.verify()
        return source
    kind, *parts = source.relative_to(DATA).parts
    relative = Path(*parts)
    info = PngInfo()
    if kind.lower() == "images":
        folder = "Images"
        info.add(b"sBIT", bytes([12]))
        if source.suffix.lower() == ".dcm":
            ds = pydicom.dcmread(source)
            result = prepare_image(ds.pixel_array, ds)
        else:
            # Raster inputs have no DICOM spacing. Keep their native dimensions.
            with Image.open(source) as image:
                result = prepare_image(np.asarray(image.convert("F")))
    else:
        raise ValueError("Expected a file under Datasets/Images or processed Dataset/Heatmap")

    target = (OUTPUT / folder / relative.with_suffix(".png")).resolve()
    if not target.is_relative_to(OUTPUT):
        raise ValueError("Invalid output path")
    target.parent.mkdir(parents=True, exist_ok=True)
    result.save(target, pnginfo=info, compress_level=1)
    return target


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: image_processing.py IMAGE")
    print(process_image(sys.argv[1]))
