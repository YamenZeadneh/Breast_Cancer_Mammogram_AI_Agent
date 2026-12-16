"""Build one paired row per exam. Reference annotations never enter prediction."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

import train_computer_vision as cv


@torch.inference_mode()
def describe(model, categories, paths, size):
    """Input is four processed image paths in VIEWS order, with no masks or labels."""
    batch = np.stack([cv.read_png(path, size)[0] for path in paths])
    device = next(model.parameters()).device
    x = torch.from_numpy(batch).unsqueeze(0).to(device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        density, _, findings = model(x)
    density = density[0].float().softmax(-1).tolist()
    findings = findings[0].float().sigmoid().tolist()
    return {view: {
        "density_scores": dict(zip(cv.DENSITIES, map(lambda x: round(x, 5), density[i]))),
        "finding_scores": dict(zip(categories, map(lambda x: round(x, 5), findings[i])))
    } for i, view in enumerate(cv.VIEWS)}


def predict(model, classes, rows, size, descriptions):
    for exam in cv.exams(rows):
        key = exam[0][1]["_id"]
        if key in descriptions:
            raise ValueError(f"Duplicate prediction for {key}")
        descriptions[key] = describe(model, classes, [path for path, _ in exam], size)


def generate(development, test):
    checkpoint = torch.load(cv.MODEL, map_location="cpu", weights_only=True)
    if checkpoint["architecture"] != "multiview_efficientnet_b0":
        raise ValueError("Train the four-view model first")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    size = checkpoint["image_size"]
    for name, rows in (("train_files", development), ("test_files", test)):
        if sorted(checkpoint[name]) != sorted(p.relative_to(cv.IMAGES).as_posix() for p, _ in rows):
            raise ValueError("Checkpoint split differs from current inputs")
    results = {}
    # Fixed duration independent of held-out labels. No fold uses its own targets.
    groups = defaultdict(list)
    for row in development:
        groups[row[1]["_group"]].append(row)
    keys = sorted(groups)
    if len(keys) < 6:
        raise ValueError("Need at least six development groups for cross-fitting")
    random.Random(42).shuffle(keys)
    args = SimpleNamespace(size=size, epochs=5, seed=42, cpu=device=="cpu",
                           workers=0, batch_size=8, patience=4)
    for fold in range(3):
        holdout = set(keys[fold::3])
        fit = [r for r in development if r[1]["_group"] not in holdout]
        unseen = [r for r in development if r[1]["_group"] in holdout]
        print(f"Fold {fold+1}/3: {len(fit)//4} train, {len(unseen)//4} unseen", flush=True)
        model, classes = cv.fit(fit, [], args, fixed_epochs=5)
        predict(model, classes, unseen, size, results)
        del model
    model = cv.build_model(len(checkpoint["categories"]))
    model.load_state_dict(checkpoint["state_dict"])
    predict(model.to(device).eval(), checkpoint["categories"], test, size, results)
    for views in results.values():
        for view in views.values():
            scores = view["finding_scores"]
            view["finding_scores"] = {c: scores.get(c) for c in checkpoint["categories"]}
            # No examples of an absent density class means no usable score.
            for label, weight in zip(cv.DENSITIES, checkpoint["test_metrics"]["density_weights"]):
                if not weight:
                    view["density_scores"][label] = None
    return results


def export(results):
    inputs = cv.table(cv.ROOT / "Datasets/Input.csv")
    outputs = cv.table(cv.ROOT / "Datasets/Output.csv")
    labels = cv.table(cv.MODEL.parent / "cv_output.csv")
    if not inputs.keys() == outputs.keys() == results.keys() == labels.keys():
        raise ValueError("Mismatched exam IDs")
    def compact(data):
        return json.dumps(data, separators=(",", ":"), allow_nan=False)

    input_rows, output_rows = [], []
    for key, original in inputs.items():
        current = {k: v for k, v in original.items() if k not in cv.VIEWS}
        current["Images_Description"] = compact(results[key])
        target = {k: v for k, v in outputs[key].items() if not k.endswith("_Heatmap")}
        target["Heatmaps_Description"] = compact({
            view: json.loads(labels[key][view + "_Heatmap_Description"]) for view in cv.VIEWS
        })
        input_rows.append(current)
        output_rows.append(target)

    with TemporaryDirectory(dir=cv.MODEL.parent) as tmp:
        files = {"processed_input.csv": input_rows, "processed_output.csv": output_rows}
        for name, rows in files.items():
            with (Path(tmp) / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for name in files:
            (Path(tmp) / name).replace(cv.MODEL.parent / name)
    print("Exported paired exam rows:", len(results), flush=True)


if __name__ == "__main__":
    export(generate(*cv.select_images()))

