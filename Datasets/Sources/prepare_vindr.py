"""Prepare local per-task CSVs from an authorized VinDr-Mammo v1.0 copy."""
import argparse
import ast
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "Sources" / "local" / "VinDr_Mammo"


def read_annotations(source, filename, required):
    with (source / filename).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = list(reader.fieldnames or [])
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f"{filename}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{filename}: empty annotation file")
    for row in rows:
        row["image_path"] = str(
            source / "images" / row["study_id"] / (row["image_id"] + ".dicom")
        )
    return rows, fields + ["image_path"]


def categories(value):
    if not value or not value.strip():
        return set()
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, (list, tuple)) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise ValueError(f"Invalid finding_categories: {value!r}")
    return {item.strip().casefold() for item in parsed}


def save_task(task, rows, fields, output_root):
    target = output_root / task / "local" / "annotations.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{task}: {len(rows)} annotation rows")


def prepare(source, output_root=ROOT):
    source = Path(source).resolve()
    output_root = Path(output_root)
    common = {"study_id", "image_id", "split"}
    breasts, breast_fields = read_annotations(
        source, "breast-level_annotations.csv",
        common | {"laterality", "view_position", "breast_density", "breast_birads"},
    )
    findings, finding_fields = read_annotations(
        source, "finding_annotations.csv",
        common | {"finding_categories", "xmin", "ymin", "xmax", "ymax"},
    )
    labels = [categories(row["finding_categories"]) for row in findings]
    tasks = {
        "Mass": {"mass"},
        "Calcification": {"suspicious calcification", "calcification"},
    }
    detected = {}
    for task, names in tasks.items():
        rows = [
            dict(row, target=int(bool(names & label)))
            for row, label in zip(findings, labels)
        ]
        if not any(row["target"] for row in rows):
            raise ValueError(f"No {task} category found; check source spelling.")
        detected[task] = rows
    for task in ("Preprocessing", "Density", "Multi_View", "BI_RADS"):
        save_task(task, breasts, breast_fields, output_root)
    # target=0 means this annotation is not marked as the target, not proven absence.
    for task, rows in detected.items():
        save_task(task, rows, finding_fields + ["target"], output_root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    prepare(parser.parse_args().source)
