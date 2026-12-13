"""Populate the existing 12-case CBIS-DDSM dataset locally.

Downloads official annotation CSVs and DICOM series, rejects ambiguous images,
builds binary reference heatmaps, updates all four CSVs, and reports gaps.
No images or inferred clinical labels are substituted for missing references.
Source: https://doi.org/10.7937/K9/TCIA.2016.7O02S9CY (CC BY 3.0).
"""
import argparse
import csv
import json
import re
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pydicom

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "Sources"
CACHE = SOURCES / "local" / "CBIS_DDSM"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
ANNOTATIONS = "https://www.cancerimagingarchive.net/wp-content/uploads/"
VIEWS = ("L-CC", "R-CC", "L-MLO", "R-MLO")
TABLES = ("Input.csv", "Output.csv", "cv_input.csv", "cv_output.csv")
UID = re.compile(r"\d+(?:\.\d+)+")


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def safe_path(relative):
    p = (ROOT / relative).resolve()
    if ROOT.resolve() not in p.parents:
        raise ValueError("Invalid dataset path")
    return p


def fetch(url, target, refresh=False):
    if target.exists() and not refresh:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "CBIS-DDSM research downloader"}), timeout=120) as response:
                with temp.open("wb") as f:
                    shutil.copyfileobj(response, f)
            if not temp.stat().st_size:
                raise ValueError("Empty response")
            temp.replace(target)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        lines = f.readlines()
    comments = [line.rstrip("\r\n") for line in lines if line.startswith("#")]
    reader = csv.DictReader(line for line in lines if not line.startswith("#"))
    rows = list(reader)
    if not reader.fieldnames or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Invalid CSV: {path}")
    return reader.fieldnames, comments, rows


def save_csv(path, fields, rows, comments=()):
    temp = path.with_suffix(path.suffix + ".part")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for comment in comments:
            f.write(comment + "\n")
        writer.writerows(rows)
    temp.replace(path)


def official_rows(category):
    name = ("mass" if category == "Mass" else "calc") + "_case_description_train_set.csv"
    path = CACHE / name
    fetch(ANNOTATIONS + name, path)
    fields, _, rows = read_csv(path)
    required = {"patient_id", "left or right breast", "image view", "abnormality id",
                "image file path", "cropped image file path", "ROI mask file path"}
    if not rows or not required.issubset(fields):
        raise ValueError(f"Invalid official annotations: {path}; remove invalid cache and retry")
    return rows


def series_ref(path):
    parts = str(path).strip().replace("\\", "/").strip("/").split("/")
    if len(parts) < 4 or not UID.fullmatch(parts[-3]) or not UID.fullmatch(parts[-2]):
        raise ValueError(f"Cannot extract official DICOM UIDs: {path}")
    return parts[-4], parts[-3], parts[-2]


def read_series(ref):
    patient, study, uid = ref
    path = CACHE / "series" / (uid + ".zip")
    fetch(API + "getImage?" + urlencode({"SeriesInstanceUID": uid}), path)
    images = []
    try:
        with zipfile.ZipFile(path) as z:
            for member in z.infolist():
                if member.is_dir():
                    continue
                if not member.filename.lower().endswith(".dcm"):
                    continue
                import io
                ds = pydicom.dcmread(io.BytesIO(z.read(member)))
                if (str(ds.get("PatientID", "")), str(ds.get("StudyInstanceUID", "")),
                        str(ds.get("SeriesInstanceUID", ""))) != ref:
                    raise ValueError("DICOM patient/study/series identity mismatch")
                if "PixelData" not in ds or not ds.get("Rows") or not ds.get("Columns"):
                    raise ValueError("Missing DICOM pixels")
                images.append(ds)
    except zipfile.BadZipFile:
        path.unlink(missing_ok=True)
        raise ValueError("Invalid ZIP from TCIA; rerun to retry")
    if not images:
        raise ValueError(f"No DICOM objects in series {uid}")
    return images


def pixels(ds):
    array = ds.pixel_array
    if array.ndim != 2:
        raise ValueError("Expected one grayscale image")
    return array


def check_geometry(full, mask):
    if (int(full.Rows), int(full.Columns)) != (int(mask.Rows), int(mask.Columns)):
        return False
    for tag in ("ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing",
                "ImagerPixelSpacing"):
        a, b = full.get(tag), mask.get(tag)
        if a is not None and b is not None:
            if not np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                               rtol=1e-5, atol=1e-4):
                return False
    a, b = full.get("FrameOfReferenceUID"), mask.get("FrameOfReferenceUID")
    if a and b and str(a) != str(b):
        return False
    return True


def binary_mask(full, candidate):
    if not check_geometry(full, candidate):
        return None
    a = pixels(candidate)
    # Cropped images and ordinary grayscale mammograms are not binary masks.
    values = np.unique(a)
    if len(values) != 2 or values[0] != 0 or values[1] <= 0:
        return None
    result = a != 0
    if not result.any() or result.all():
        return None
    return result


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def encode_mask(mask):
    """Lossless spatial text: per-row foreground runs [y, x_start, x_end_exclusive]."""
    runs = []
    for y, row in enumerate(mask):
        if not row.any():
            continue
        edges = np.flatnonzero(np.diff(np.r_[False, row, False].astype(np.int8)))
        runs.extend([int(y), int(x0), int(x1)] for x0, x1 in zip(edges[::2], edges[1::2]))
    return {"encoding": "row_runs_v1", "height": int(mask.shape[0]),
            "width": int(mask.shape[1]), "bbox_xyxy": bbox(mask),
            "foreground_runs": runs}


def decode_mask(description):
    result = np.zeros((description["height"], description["width"]), dtype=bool)
    for y, x0, x1 in description["foreground_runs"]:
        result[y, x0:x1] = True
    return result


def lesion_mask(full, annotation, full_patient):
    lesion_id = str(annotation["abnormality id"]).strip()
    expected = full_patient + "_" + lesion_id
    refs = set()
    for field in ("ROI mask file path", "cropped image file path"):
        ref = series_ref(annotation[field])
        if ref[0] != expected:
            raise ValueError(f"ROI patient/view/lesion ID mismatch: {ref[0]}")
        refs.add(ref)
    masks = []
    errors = []
    # Official paths for crop and ROI may be interchanged; inspect both.
    for ref in sorted(refs):
        try:
            for ds in read_series(ref):
                mask = binary_mask(full, ds)
                if mask is not None:
                    masks.append((mask, str(ds.SOPInstanceUID)))
        except Exception as exc:
            errors.append(str(exc))
    if not masks:
        raise ValueError("No full-size binary ROI found; " + "; ".join(errors))
    first, sop = masks[0]
    if any(not np.array_equal(first, other) for other, _ in masks[1:]):
        raise ValueError("Conflicting full-size masks for one lesion")
    return first, sop


def age_years(ds):
    age = str(ds.get("PatientAge", "")).strip()
    if re.fullmatch(r"\d{3}Y", age) and 0 < int(age[:3]) <= 120:
        return int(age[:3])
    return None


def density(annotation):
    for key, value in annotation.items():
        if key.lower().replace("_", " ").strip() == "breast density":
            return str(value).strip()
    return ""


def annotations_for(row, official):
    side, view = row["view"].split("-")
    expected = f"{row['source_type']}-Training_{row['source_patient_id']}_{'LEFT' if side == 'L' else 'RIGHT'}_{view}"
    selected = [
        a for a in official
        if a["patient_id"].strip() == row["source_patient_id"]
        and a["left or right breast"].strip().upper() == ("LEFT" if side == "L" else "RIGHT")
        and a["image view"].strip().upper() == view
    ]
    if not selected:
        raise ValueError("No official annotation matches the source patient/view")
    refs = {series_ref(a["image file path"]) for a in selected}
    if len(refs) != 1:
        raise ValueError("Ambiguous full mammogram reference")
    ref = next(iter(refs))
    if ref[0] != expected:
        raise ValueError("Full mammogram identifier mismatch")
    return ref, selected


def write_dicom(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".dcm.part")
    ds.save_as(temp)
    temp.replace(path)


def write_png(mask, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".part.png")
    if not cv2.imwrite(str(temp), mask.astype(np.uint8) * 255):
        raise OSError("Could not write heatmap")
    if not np.array_equal(cv2.imread(str(temp), cv2.IMREAD_GRAYSCALE) != 0, mask):
        temp.unlink(missing_ok=True)
        raise ValueError("PNG round-trip mismatch")
    temp.replace(path)


def process_view(row, official, tables):
    case, view = row["ID"], row["view"]
    inputs, outputs, cv_inputs, cv_outputs = (t[case] for t in tables)
    heatkey = view + "_Heatmap"
    # Never keep unverified references in generated fields after this run.
    inputs[view] = cv_inputs[view] = ""
    outputs[heatkey] = cv_inputs[heatkey] = cv_outputs[heatkey + "_Description"] = ""
    result = {"ID": case, "view": view, "image_status": "failed",
              "roi_status": "not_checked", "series_uid": "", "errors": [],
              "age": None, "density": "", "lesions": []}
    try:
        ref, annotations = annotations_for(row, official)
        images = read_series(ref)
        if len(images) != 1 or "full mammogram" not in str(images[0].get("SeriesDescription", "")).lower():
            raise ValueError("Expected exactly one full mammogram")
        full = images[0]
        full_array = pixels(full)
        write_dicom(full, safe_path(row["destination_path"]))
        inputs[view] = cv_inputs[view] = row["destination_path"]
        result.update(image_status="downloaded_validated", series_uid=ref[2],
                      age=age_years(full))
        ds = {density(a) for a in annotations} - {""}
        result["density"] = next(iter(ds)) if len(ds) == 1 else ""
        description = [f"View: {view}. Image dimensions: {full.Columns} x {full.Rows}."]
        if result["density"] in {"1", "2", "3", "4"}:
            description.append(f"Source density category: {result['density']}.")
        union = np.zeros(full_array.shape, dtype=bool)
        seen = set()
        complete = True
        for a in annotations:
            lid = str(a["abnormality id"]).strip()
            if lid in seen:
                complete = False
                result["errors"].append(f"Duplicate official lesion ID {lid}")
                continue
            seen.add(lid)
            lesion = {"view": view, "abnormality_id": lid,
                      "source_type": row["source_type"]}
            if row["source_type"] == "Mass":
                lesion.update(shape=a.get("mass shape", ""), margin=a.get("mass margins", ""))
                description.append(f"Annotated mass {lid}: shape {lesion['shape'] or 'unspecified'}; margin {lesion['margin'] or 'unspecified'}.")
            else:
                lesion.update(morphology=a.get("calc type", ""), distribution=a.get("calc distribution", ""))
                description.append(f"Annotated calcification {lid}: morphology {lesion['morphology'] or 'unspecified'}; distribution {lesion['distribution'] or 'unspecified'}.")
            try:
                mask, sop = lesion_mask(full, a, ref[0])
                union |= mask
                lesion["bbox_xyxy"] = bbox(mask)
                lesion["roi_sop_uid"] = sop
                description.append(f"Annotated region {lid} at xyxy {lesion['bbox_xyxy']}.")
            except Exception as exc:
                complete = False
                result["errors"].append(f"ROI {lid}: {exc}")
            result["lesions"].append(lesion)
        cv_outputs[view + "_Description"] = " ".join(description)
        if complete and union.any():
            desc = encode_mask(union)
            if not np.array_equal(decode_mask(desc), union):
                raise ValueError("Heatmap description round-trip failed")
            path = f"Heatmap/{view}/{case}.png"
            write_png(union, safe_path(path))
            outputs[heatkey] = cv_inputs[heatkey] = path
            cv_outputs[heatkey + "_Description"] = dump(desc)
            result["roi_status"] = "full_size_binary_masks_matched"
        else:
            result["roi_status"] = "incomplete_or_unverified"
    except Exception as exc:
        result["errors"].append(str(exc))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Offline mask codec test")
    args = parser.parse_args()
    if args.self_test:
        sample = np.zeros((6, 8), dtype=bool)
        sample[1:4, 2:6] = True
        sample[5, 0] = True
        assert bbox(sample) == [0, 1, 6, 6]
        assert np.array_equal(sample, decode_mask(encode_mask(sample)))
        print("Offline mask codec test passed")
        return 0
    _, _, manifest = read_csv(SOURCES / "source_manifest.csv")
    official = {k: official_rows(k) for k in sorted({r["source_type"] for r in manifest})}
    originals = [read_csv(ROOT / name) for name in TABLES]
    tables = [{r["ID"]: r for r in rows} for _, _, rows in originals]
    if any(set(t) != set(tables[0]) for t in tables):
        raise ValueError("Input and output CSV IDs differ")
    if any(r["ID"] not in tables[0] or r["view"] not in VIEWS for r in manifest):
        raise ValueError("Manifest contains an unknown ID or view")
    by_id = defaultdict(list)
    results = []
    for i, row in enumerate(manifest, 1):
        result = process_view(row, official[row["source_type"]], tables)
        results.append(result)
        by_id[row["ID"]].append(result)
        print(f"{i}/{len(manifest)} ID {row['ID']} {row['view']}: "
              f"{result['image_status']} / {result['roi_status']}", flush=True)
        for error in result["errors"]:
            print("  " + error, flush=True)
    readiness = []
    for case, items in by_id.items():
        inputs, outputs, _, _ = (t[case] for t in tables)
        ages = {r["age"] for r in items}
        inputs["Patience_Age"] = str(next(iter(ages))) if len(ages) == 1 and None not in ages else ""
        for side in ("L", "R"):
            ds = {r["density"] for r in items if r["view"].startswith(side)}
            outputs[side + "_Density"] = {"1": "A", "2": "B", "3": "C", "4": "D"}.get(next(iter(ds)), "") if len(ds) == 1 else ""
        for field, kind in (("Masses", "Mass"), ("Calcifications", "Calc")):
            lesions = [l for r in items for l in r["lesions"] if l["source_type"] == kind]
            outputs[field] = dump(lesions) if lesions else ""
        # CBIS lesion assessment is not a breast-level BI-RADS label.
        # No prior-exam age, prior images or biopsy text is fabricated.
        readiness.append({"ID": case,
                          "mammograms": sum(r["image_status"] == "downloaded_validated" for r in items),
                          "heatmaps": sum(r["roi_status"] == "full_size_binary_masks_matched" for r in items),
                          "age_available": bool(inputs["Patience_Age"]),
                          "breast_birads_available": bool(outputs["L_BIRADS"] and outputs["R_BIRADS"]),
                          "exam_linkage_review_required": True,
                          "clinical_label_review_required": True})
    # Preserve headers and documentation. Replace the stale import-status comment.
    for name, (fields, comments, _), table in zip(TABLES, originals, tables):
        comments = [c for c in comments if not c.startswith("# Imported metadata only;")]
        comments.append("# Local download results: see Sources/local/CBIS_DDSM/download_report.json; blank means unavailable.")
        save_csv(ROOT / name, fields, list(table.values()), dict.fromkeys(comments))
    report = {"source": "CBIS-DDSM", "views": results, "cases": readiness,
              "warning": "Automated identity/dimension checks do not replace clinical alignment and exam-linkage review."}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "download_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    images = sum(r["image_status"] == "downloaded_validated" for r in results)
    heatmaps = sum(r["roi_status"] == "full_size_binary_masks_matched" for r in results)
    print(f"Mammograms: {images}/{len(manifest)}; reference heatmaps: {heatmaps}/{len(manifest)}")
    print(f"Report: {CACHE / 'download_report.json'}")
    print("Clinical labels, four-view linkage and alignment must be reviewed before training.")
    return 0 if images == heatmaps == len(manifest) else 1


if __name__ == "__main__":
    sys.exit(main())
