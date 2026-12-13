"""Download authorized VinDr-Mammo data directly to a private local directory.

Run from your own computer. Credentials are prompted, never stored.
Source: https://physionet.org/content/vindr-mammo/1.0.0/
"""
import argparse
import ast
import csv
import getpass
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from urllib.request import (
    HTTPBasicAuthHandler, HTTPPasswordMgrWithDefaultRealm,
    Request, build_opener,
)

BASE = "https://physionet.org/files/vindr-mammo/1.0.0/"
ROOT = Path(__file__).resolve().parents[1] / "VinDr"
RAW = ROOT / "Sources"
VIEWS = ("L-CC", "R-CC", "L-MLO", "R-MLO")
HEATS = [v + "_Heatmap" for v in VIEWS]
HEADERS = {
    "Input.csv": ["ID", *VIEWS, *["prev_" + v for v in VIEWS], "Patience_Age"],
    "Output.csv": ["ID", "L_Density", "R_Density", "Masses", "Calcifications",
                   "L_BIRADS", "R_BIRADS", "Comparison", *HEATS],
    "cv_input.csv": ["ID", *VIEWS, *HEATS],
    "cv_output.csv": ["ID", *[v + "_Description" for v in VIEWS],
                      *[v + "_Description" for v in HEATS]],
    "splits.csv": ["ID", "study_id", "split"],
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else old_hash(f)


def old_hash(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def download(opener, relative, target, expected=None):
    if target.is_file() and expected and sha256(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            with opener.open(Request(BASE + relative, headers={"User-Agent": "VinDr research downloader"}), timeout=120) as response:
                with temp.open("wb") as f:
                    while chunk := response.read(1024 * 1024):
                        f.write(chunk)
            if expected and sha256(temp) != expected:
                raise ValueError("SHA256 mismatch: " + relative)
            if not temp.stat().st_size:
                raise ValueError("Empty download")
            temp.replace(target)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def checksums(opener):
    path = RAW / "SHA256SUMS.txt"
    download(opener, "SHA256SUMS.txt", path)
    checks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"([0-9a-fA-F]{64})\s+[* ]?(.+)", line.strip())
        if m:
            checks[m[2].removeprefix("./")] = m[1].lower()
    if not checks or "breast-level_annotations.csv" not in checks:
        raise ValueError("Invalid checksum manifest; check PhysioNet access")
    return checks


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def categories(row):
    values = ast.literal_eval(row["finding_categories"])
    if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
        raise ValueError("Invalid finding_categories")
    return values


def box(row, w, h):
    coords = [float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
    if not all(math.isfinite(v) for v in coords):
        raise ValueError("Missing finding coordinates")
    x0, y0, x1, y1 = coords
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Out-of-range finding coordinates")
    return coords


def parse_age(value):
    value = str(value or "").strip().upper()
    match = re.fullmatch(r"(\d{1,3})(?:Y|\.0+)?", value)
    if match and 0 < int(match[1]) <= 120:
        return int(match[1])
    return None


def metadata_ages(rows):
    ages = defaultdict(set)
    for row in rows:
        normalized = {re.sub(r"[^a-z0-9]", "", k.lower()): v for k, v in row.items() if k}
        image = normalized.get("imageid")
        age = parse_age(normalized.get("patientage", normalized.get("age")))
        if image and age is not None:
            ages[image].add(age)
    return {key: next(iter(values)) for key, values in ages.items() if len(values) == 1}


def make_view(opener, checks, row, annotations, case, view, csv_only=False, ages=None):
    study, image = row["study_id"], row["image_id"]
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", key) for key in (study, image)):
        raise ValueError("Invalid image identifier")
    source = f"images/{study}/{image}.dicom"
    if source not in checks:
        alternate = f"images/{study}/{image}.dcm"
        if alternate not in checks:
            raise ValueError("Image not in official checksums")
        source = alternate
    dest = f"Images/{view}/{case}.dcm"
    h, w = int(row["height"]), int(row["width"])
    if h <= 0 or w <= 0:
        raise ValueError("Invalid annotation dimensions")
    age = (ages or {}).get(image)
    if not csv_only:
        import pydicom
        download(opener, source, ROOT / dest, checks[source])
        ds = pydicom.dcmread(ROOT / dest)
        if (int(ds.Rows), int(ds.Columns)) != (h, w) or "PixelData" not in ds:
            raise ValueError("DICOM does not match annotated dimensions")
        dicom_age = parse_age(ds.get("PatientAge", ""))
        if age is None:
            age = dicom_age
        elif dicom_age is not None and age != dicom_age:
            age = None
    density = re.fullmatch(r"(?:DENSITY\s+)?([A-D])", row["breast_density"].strip().upper())
    birads = re.fullmatch(r"(?:BI-RADS\s+)?([1-5])", row["breast_birads"].strip().upper())
    if not density or not birads:
        raise ValueError("Unsupported density/BI-RADS")
    if not annotations:
        raise ValueError("No finding annotation; cannot assume normal")
    lesions = []
    negative = False
    for annotation in annotations:
        labels = categories(annotation)
        if [s.casefold() for s in labels] == ["no finding"]:
            negative = True
            continue
        if any(s.casefold() == "no finding" for s in labels):
            raise ValueError("Conflicting finding categories")
        coords = box(annotation, w, h)
        lesions.append({"view": view, "categories": labels, "bbox_xyxy": coords})
    if negative and lesions:
        raise ValueError("Conflicting normal and positive annotations")
    heatpath = f"Heatmap/{view}/{case}.png"
    if not csv_only:
        import cv2
        import numpy as np
        mask = np.zeros((h, w), dtype=np.uint8)
        for lesion in lesions:
            x0, y0, x1, y1 = lesion["bbox_xyxy"]
            mask[math.floor(y0):math.ceil(y1), math.floor(x0):math.ceil(x1)] = 255
        (ROOT / heatpath).parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(ROOT / heatpath), mask):
            raise OSError("Heatmap write failed")
    description = json_text({"view": view, "height": h, "width": w,
                             "density": density[1], "annotated_findings": lesions,
                             "no_finding_annotated": negative})
    heatdesc = json_text({"encoding": "binary_box_union_v1", "height": h, "width": w,
                          "boxes_xyxy": [l["bbox_xyxy"] for l in lesions]})
    return {"path": dest, "heatmap": heatpath, "description": description,
            "heatmap_description": heatdesc, "density": density[1],
            "birads": int(birads[1]), "age": age, "lesions": lesions}


def write_tables(tables):
    for name, headers in HEADERS.items():
        target = ROOT / name
        pending = target.with_suffix(".csv.part")
        with pending.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(tables[name])
        pending.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100,
                        help="Maximum exams (default 100; range 1-100)")
    parser.add_argument("--split", choices=["training", "test", "all"], default="all")
    parser.add_argument("--csv-only", action="store_true", help="Generate annotation tables without downloading DICOMs or rendering heatmap files")
    args = parser.parse_args()
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be between 1 and 100 due to desktop resource limits")
    username = input("PhysioNet username: ").strip()
    password = getpass.getpass("PhysioNet password: ")
    manager = HTTPPasswordMgrWithDefaultRealm()
    manager.add_password(None, BASE, username, password)
    opener = build_opener(HTTPBasicAuthHandler(manager))
    del password
    RAW.mkdir(parents=True, exist_ok=True)
    checks = checksums(opener)
    for name in ("breast-level_annotations.csv", "finding_annotations.csv", "metadata.csv", "LICENSE.txt"):
        download(opener, name, RAW / name, checks[name])
    ages = metadata_ages(read_csv(RAW / "metadata.csv"))
    exams = defaultdict(list)
    for row in read_csv(RAW / "breast-level_annotations.csv"):
        exams[row["study_id"]].append(row)
    findings = defaultdict(list)
    for row in read_csv(RAW / "finding_annotations.csv"):
        findings[(row["study_id"], row["image_id"])].append(row)
    tables = {name: [] for name in HEADERS}
    failures = []
    selected = [(i, study, rows) for i, (study, rows) in enumerate(sorted(exams.items()), 1)
                if args.split == "all" or rows[0]["split"] == args.split]
    if args.limit is not None:
        selected = selected[:args.limit]
    for n, (case, study, rows) in enumerate(selected, 1):
        try:
            by_view = {f"{r['laterality']}-{r['view_position']}": r for r in rows}
            splits = {r["split"] for r in rows}
            if len(rows) != 4 or set(by_view) != set(VIEWS) or len(splits) != 1:
                raise ValueError("Not a complete four-view exam")
            results = [make_view(opener, checks, by_view[v],
                       findings[(study, by_view[v]["image_id"])], case, v,
                       csv_only=args.csv_only, ages=ages) for v in VIEWS]
            indexed = dict(zip(VIEWS, results))
            for side in ("L", "R"):
                a, b = indexed[side + "-CC"], indexed[side + "-MLO"]
                if (a["density"], a["birads"]) != (b["density"], b["birads"]):
                    raise ValueError("Conflicting breast-level annotations")
            left, right = indexed["L-CC"], indexed["R-CC"]
            ages = {r["age"] for r in results}
            age = next(iter(ages)) if len(ages) == 1 and None not in ages else ""
            lesions = [l for r in results for l in r["lesions"]]
            masses = [l for l in lesions if any(s.casefold() == "mass" for s in l["categories"])]
            calcs = [l for l in lesions if any("calcification" in s.casefold() for s in l["categories"])]
            paths = [r["path"] for r in results]
            heats = [r["heatmap"] for r in results]
            tables["Input.csv"].append([case, *paths, 0, 0, 0, 0, age])
            tables["Output.csv"].append([case, left["density"], right["density"], json_text(masses),
                                         json_text(calcs), left["birads"], right["birads"], "unavailable", *heats])
            tables["cv_input.csv"].append([case, *paths, *heats])
            tables["cv_output.csv"].append([case, *[r["description"] for r in results],
                                            *[r["heatmap_description"] for r in results]])
            tables["splits.csv"].append([case, study, next(iter(splits))])
            status = "CSV prepared; images pending" if args.csv_only else "local files prepared"
            print(f"{n}/{len(selected)}: exam {case}: {status}", flush=True)
        except Exception as exc:
            failures.append({"ID": case, "study_id": study, "error": str(exc)})
            print(f"{n}/{len(selected)}: exam {case} failed: {exc}", flush=True)
        if n % 25 == 0:
            write_tables(tables)
    write_tables(tables)
    (RAW / "download_report.json").write_text(json.dumps({
        "selected": len(selected), "completed": len(tables["Input.csv"]),
        "failures": failures, "split": args.split,
        "csv_only": args.csv_only,
        "planned_paths_only": args.csv_only,
        "images_downloaded_this_run": not args.csv_only,
        "missing_ages": sum(not row[-1] for row in tables["Input.csv"]),
         "warning": "Only follow-up-relevant findings are boxed; empty annotations do not prove absence of all lesions. "
                   "Box-derived masks, not pixel-accurate segmentation. No longitudinal linkage. "
                   "Source split is study-level; do not claim patient-level independence without patient linkage.",
    }, indent=2), encoding="utf-8")
    print(f"Completed {len(tables['Input.csv'])}/{len(selected)} exams.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
