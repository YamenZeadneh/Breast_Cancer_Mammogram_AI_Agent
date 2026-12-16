"""Research baseline. Reads processed PNGs only. Never creates training images."""
import argparse
import csv
import json
import math
import os
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from rich.console import Console, Group
from rich.progress import (Progress, SpinnerColumn, BarColumn, TextColumn,
                           TaskProgressColumn, TimeRemainingColumn, MofNCompleteColumn)
from rich.table import Table

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "processed Dataset" / "Images"
MODEL = ROOT / "processed Dataset" / "computer_vision_model.pth"
VIEWS = ("L-CC", "R-CC", "L-MLO", "R-MLO")
DENSITIES = "ABCD"


# Terminal progress and summary
if os.getenv("CV_TTY") == "1":
    os.environ["TERM"] = "xterm-256color"
    console = Console(force_terminal=True, force_interactive=True, legacy_windows=False)
else:
    console = Console()


def track(items, title, latest=""):
    if not console.is_terminal:
        yield from items
        return
    class Status(Progress):
        def get_renderable(self):
            bar = super().get_renderable()
            return Group(latest, bar) if latest else bar

    with Status(SpinnerColumn(), TextColumn("[bold cyan]{task.description}"),
                  BarColumn(bar_width=None), TaskProgressColumn(), MofNCompleteColumn(),
                  TimeRemainingColumn(), console=console, transient=True,
                  refresh_per_second=8) as progress:
        task = progress.add_task(title, total=len(items))
        for item in items:
            yield item
            progress.advance(task)


def epoch_rows(history, best_epoch):
    def line(label, row):
        return (f"{label:<6} | Epoch {row['epoch']:2} | Loss {row['train_loss']:.4f} | "
                f"Val loss {row['validation_loss']:.4f} | "
                f"Val accuracy {row['validation_accuracy']:.1%}")

    last = line("Latest", history[-1])
    best = (line("Best", history[best_epoch - 1]) if best_epoch
            else "Best   | Waiting for full resolution")
    return last + "\n" + best


def summary(metrics):
    d = metrics["density"]
    table = Table(title="Test results | Density", header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Score", justify="right")
    table.add_row("Correct images", f"{metrics['density_correct']} / {metrics['images']}")
    for label, key in [("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"),
                       ("Macro F1", "macro_f1")]:
        table.add_row(label, f"{d[key]:.1%}")
    console.print(table)
    findings = Table(title="Findings | Test images", header_style="bold cyan")
    for label in ("Category", "Labeled", "Predicted", "False positives"):
        findings.add_column(label)
    for key, stats in metrics["findings"].items():
        findings.add_row(key, *(str(stats[k]) for k in ("support","predicted","false_positives")))
    console.print(findings)
    if not any(v["support"] for v in metrics["findings"].values()):
        console.print("[yellow]No positive annotations. Recall unavailable.[/]")


# Evaluation metrics
def ratio(a, b):
    return float(a / b) if b else None


def per_class(cm, i):
    hits = cm[i, i]
    support, predicted = cm[i].sum(), cm[:, i].sum()
    return dict(support=int(support), predicted=int(predicted),
                precision=ratio(hits, predicted), recall=ratio(hits, support),
                f1=ratio(2 * hits, support + predicted) if support else None)


def density_report(actual, predicted, names):
    cm = np.zeros((len(names), len(names)), dtype=int)
    np.add.at(cm, (actual, predicted), 1)
    classes = {name: per_class(cm, i) for i, name in enumerate(names)}
    present = [item for item in classes.values() if item["support"]]
    return dict(labels=list(names), confusion_matrix=cm.tolist(), classes=classes,
                accuracy=ratio(cm.trace(), cm.sum()),
                balanced_accuracy=float(np.mean([item["recall"] for item in present])),
                macro_f1=float(np.mean([item["f1"] for item in present])))


def finding_report(actual, scores, peak_inside, names):
    result = {}
    for i, name in enumerate(names):
        truth = actual[:, i].astype(int)
        pred = (scores[:, i] >= 0.5).astype(int)
        cm = np.zeros((2, 2), dtype=int)
        np.add.at(cm, (truth, pred), 1)
        result[name] = dict(**per_class(cm, 1), confusion_matrix=cm.tolist(),
                            false_positives=int(cm[0, 1]),
                            peak_in_box_rate=ratio((peak_inside[:, i] * truth).sum(), truth.sum()))
    return result


# Dataset loading
def table(path):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["ID"].strip()
            if not key or key in rows:
                raise ValueError(f"Missing or duplicate ID in {path.name}")
            rows[key] = row
    return rows


def split_ids(inputs):
    """Sort by numeric ID. Group repeat studies if a patient identifier is supplied."""
    if len(inputs) < 2:
        raise ValueError("Need at least two independent groups")
    field = next((k for k in inputs[next(iter(inputs))]
                  if k.lower().replace("_", "") == "patientid"), None)
    groups = defaultdict(list)
    order = sorted(inputs, key=int) if all(k.isdecimal() for k in inputs) else sorted(inputs)
    for key in order:
        patient = (inputs[key].get(field) or "").strip() if field else key
        if not patient:
            raise ValueError(f"Missing {field} for study {key}")
        groups[patient].append(key)
    if len(groups) < 2:
        raise ValueError("Need at least two independent groups")
    n_test = (len(groups) + 19) // 20
    keys = list(groups.values())
    return [[key for group in part for key in group]
            for part in (keys[:-n_test], keys[-n_test:])]


def select_images():
    inputs = table(MODEL.parent / "cv_input.csv")
    labels = table(MODEL.parent / "cv_output.csv")
    if inputs.keys() != labels.keys():
        raise ValueError("CV input/output IDs differ")
    field = next((k for k in next(iter(inputs.values()))
                  if k.lower().replace("_", "") == "patientid"), None)
    seen, partitions = set(), []
    for keys in split_ids(inputs):
        samples = []
        for key in keys:
            for view in VIEWS:
                rel = Path(inputs[key][view]).relative_to("Images").with_suffix(".png")
                path = (IMAGES / rel).resolve()
                if not path.is_relative_to(IMAGES) or path in seen or not path.is_file():
                    raise ValueError(f"Missing, duplicate or invalid image: {path}")
                seen.add(path)
                desc = json.loads(labels[key][view + "_Description"])
                if desc["view"] != view:
                    raise ValueError(f"View mismatch for {rel}")
                desc["_group"] = inputs[key][field].strip() if field else key
                samples.append((path, desc))
        partitions.append(samples)
    return partitions


class StratifiedOrder:
    """Spread each density/finding stratum across batches without duplicating images."""
    def __init__(self, rows, seed):
        self.groups = defaultdict(list)
        self.rng = random.Random(seed)
        for i, (_, desc) in enumerate(rows):
            self.groups[desc["density"], bool(desc["annotated_findings"])].append(i)

    def __len__(self):
        return sum(map(len, self.groups.values()))

    def __iter__(self):
        order = []
        for group in self.groups.values():
            self.rng.shuffle(group)
            offset = self.rng.random()
            order.extend(((j + offset) / len(group), i) for j, i in enumerate(group))
        return (i for _, i in sorted(order))


@lru_cache(maxsize=400)
def read_png(path, size):
    with Image.open(path) as im:
        if im.mode not in ("I;16", "I"):
            raise ValueError(f"Expected a processed grayscale 12-bit PNG: {path}")
        scale = size / max(im.size)
        w, h = max(1, round(im.width * scale)), max(1, round(im.height * scale))
        resized = im.convert("F").resize((w, h), Image.Resampling.BILINEAR)
        pixels = np.zeros((1, size, size), dtype=np.float32)
        pixels[0, :h, :w] = np.asarray(resized) / 65535
    return pixels.astype(np.float16), w, h


class Mammograms:
    def __init__(self, samples, classes, size, cache_size):
        self.cache_size = cache_size
        self.samples, self.classes, self.size = samples, classes, size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, desc = self.samples[index]
        pixels, w, h = read_png(path, self.cache_size)
        w, h = w * self.size / self.cache_size, h * self.size / self.cache_size
        # Targets only. The network never receives reference boxes as inputs.
        grid = self.size // 16
        boxes = np.zeros((len(self.classes), grid, grid), dtype=np.float32)
        for finding in desc["annotated_findings"]:
            x1, y1, x2, y2 = finding["bbox_xyxy"]
            sx, sy = w / (16 * desc["width"]), h / (16 * desc["height"])
            for category in finding["categories"]:
                if category in self.classes:
                    channel = self.classes.index(category)
                    boxes[channel, max(0,int(y1*sy)):math.ceil(y2*sy),
                          max(0,int(x1*sx)):math.ceil(x2*sx)] = 1
        return pixels, DENSITIES.index(desc["density"]), boxes


def validation_split(samples, seed):
    """Keep all views of a patient/study together, including repeat visits."""
    groups = defaultdict(list)
    for row in samples:
        groups[row[1]["_group"]].append(row)
    if len(groups) < 2:
        raise ValueError("Need at least two development groups for early stopping")
    rng = random.Random(seed)
    units = list(groups.values())
    rng.shuffle(units)

    def counts(rows):
        return np.array([sum(d["density"] == c for _, d in rows) for c in DENSITIES]
                        + [sum(bool(d["annotated_findings"]) for _, d in rows)])

    # Approximate the development distribution without using test labels.
    n = min(len(units)-1, max(1, math.ceil(len(units)*0.10)))
    totals = np.array([counts(g) for g in units])
    target = totals.sum(0) * n / len(units)
    candidates = (rng.sample(range(len(units)), n) for _ in range(128))
    chosen = set(min(candidates, key=lambda ids: np.sum(
        (totals[ids].sum(0)-target)**2 / np.maximum(target, 1))))
    return [[row for i, g in enumerate(units) if (i in chosen) == validation
             for row in g] for validation in (False, True)]


def build_model(num_classes, pretrained=False):
    import torch
    from torch import nn
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

    class VisionModel(nn.Module):
        def __init__(self):
            super().__init__()
            weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
            if pretrained:
                torch.hub.set_dir(str(ROOT / ".torch/hub"))
            self.encoder = efficientnet_b0(weights=weights).features
            self.encoder[:6].requires_grad_(False)
            self.register_buffer("mean", torch.tensor([.485,.456,.406]).view(1,3,1,1))
            self.register_buffer("std", torch.tensor([.229,.224,.225]).view(1,3,1,1))
            self.dropout = nn.Dropout(0.25)
            self.density = nn.Linear(1280, len(DENSITIES))
            self.findings = nn.Linear(1280, num_classes)
            self.locations = nn.Conv2d(112, num_classes, 1)

        def forward(self, images):
            x = (images - self.mean) / self.std
            for i, block in enumerate(self.encoder):
                x = block(x)
                if i == 5:
                    maps = self.locations(x)
            pooled = self.dropout(x.mean((2, 3)))
            return self.density(pooled), maps, self.findings(pooled)

    return VisionModel()


def fit(train, test, args, destination=MODEL, *, validation=None):
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader

    cuda = not args.cpu and torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    console.rule("[bold cyan]EfficientNet-B0 | Single view")
    console.print("Device", torch.cuda.get_device_name(0) if cuda else "CPU")
    development = train
    if validation is None:
        train, validation = validation_split(development, args.seed)
    classes = sorted({c for _, d in development for f in d["annotated_findings"]
                      for c in f["categories"]})
    if not classes:
        raise ValueError("No annotated findings in training subset. Check annotations.")
    console.print(f"Images: {len(development)} development "
                  f"({len(train)} train + {len(validation)} validation) | {len(test)} test")
    console.print(f"Limit {args.epochs} epochs  |  Patience {args.patience}  |  Max input {args.size} x {args.size} px")

    def initialize(rows):
        torch.manual_seed(args.seed)
        counts = np.array([sum(d["density"] == c for _, d in rows) for c in DENSITIES])
        positive = np.array([sum(any(c in f["categories"] for f in d["annotated_findings"])
                                 for _, d in rows) for c in classes])
        weights = len(rows) / (np.count_nonzero(counts) * counts.clip(min=1))
        weights[counts == 0] = 0
        pos = (len(rows)-positive).clip(min=1) / positive.clip(min=1)
        net = build_model(len(classes), pretrained=True).to(device)
        heads = [p for name,p in net.named_parameters() if not name.startswith("encoder.")]
        opt = torch.optim.AdamW([
            {"params": net.encoder[6:].parameters(), "lr": 0.00005},
            {"params": heads, "lr": 0.0006}], weight_decay=0.01)
        return (net, opt, torch.amp.GradScaler("cuda", enabled=cuda),
                torch.tensor(weights, dtype=torch.float32, device=device),
                torch.tensor(pos, dtype=torch.float32, device=device))

    def loader(samples, training, size, sampler=None):
        batch_size = max(1, min(args.batch_size, 4 if size > 768 else 8))
        return DataLoader(Mammograms(samples, classes, size, args.size), sampler=sampler,
                          batch_size=batch_size, num_workers=args.workers, pin_memory=cuda,
                          persistent_workers=training and args.workers > 0)

    latest = ""

    def run(batches, training, size, title):
        actual, predicted, targets, scores, hits = [], [], [], [], []
        model.train(training)
        # Keep pretrained BatchNorm statistics stable for small batches.
        model.encoder.eval()
        losses = correct = count = 0
        with torch.set_grad_enabled(training):
            for batch in track(batches, f"{title} | {size}px", latest):
                x, density, boxes = [t.to(device, non_blocking=cuda) for t in batch]
                x = x.float()
                if x.shape[-1] != size:
                    x = F.interpolate(x, (size, size), mode="area")
                if training:
                    # Independent brightness and gamma per image, preserving box positions.
                    gain = torch.empty(len(x),1,1,1,device=device).uniform_(0.90, 1.10)
                    gamma = torch.empty_like(gain).uniform_(0.90, 1.10)
                    x = (gain * x.pow(gamma)).clamp_(0, 1)
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=cuda):
                    logits, maps, finding_logits = model(x)
                    density_loss = F.cross_entropy(logits, density,
                                                   weight=density_weights if training else None, reduction="none").mean()
                presence = boxes.amax((2, 3))
                finding_loss = F.binary_cross_entropy_with_logits(
                    finding_logits.float(), presence, pos_weight=pos_weights if training else None)
                if not training:
                    actual.extend(density.tolist())
                    predicted.extend(logits.argmax(1).tolist())
                    targets.extend(presence.tolist())
                    scores.extend(finding_logits.float().sigmoid().tolist())
                    peak = maps.flatten(2).argmax(2, keepdim=True)
                    hits.extend(boxes.flatten(2).gather(2, peak).squeeze(2).tolist())
                # Balance sparse annotated regions against background cells.
                bce = F.binary_cross_entropy_with_logits(maps.float(), boxes, reduction="none")
                pos = (bce * boxes).sum() / boxes.sum().clamp_min(1)
                neg = (bce * (1 - boxes)).sum() / (1 - boxes).sum().clamp_min(1)
                loss = density_loss + 0.25 * (pos + neg) + 0.25 * finding_loss
                if not torch.isfinite(loss):
                    raise ArithmeticError("Non-finite training loss")
                if training:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                count += len(x)
                losses += loss.item() * len(x)
                correct += (logits.argmax(1) == density).sum().item()
        stats = {"loss": losses / count, "density_correct": correct, "images": count}
        if not training:
            stats["density"] = density_report(actual, predicted, DENSITIES)
            stats["findings"] = finding_report(np.asarray(targets), np.asarray(scores),
                                                np.asarray(hits), classes)
        return stats

    def resolution(epoch):
        # Reserve at least one epoch at the requested final resolution.
        warm = min(2, (args.epochs - 1) // 2)
        return min(args.size, 512 if epoch <= warm else 768 if epoch <= 2 * warm else args.size)

    model, optimizer, scaler, density_weights, pos_weights = initialize(train)
    sampler = StratifiedOrder(train, args.seed)
    best, best_epoch, history = float("inf"), 0, []
    previous = None
    val_batches = loader(validation, False, args.size)
    for epoch in range(1, args.epochs + 1):
        size = resolution(epoch)
        if previous != size:
            batches = loader(train, True, size, sampler)
            previous = size
        stats = run(batches, True, size, f"Train {epoch}/{args.epochs}")
        val = run(val_batches, False, args.size, f"Validate {epoch}/{args.epochs}")
        history.append(dict(epoch=epoch, size=size, train_loss=stats["loss"],
                            validation_loss=val["loss"],
                            validation_accuracy=val["density"]["accuracy"]))
        if size == args.size:
            if val["loss"] < best - 0.001:
                best, best_epoch = val["loss"], epoch
        latest = epoch_rows(history, best_epoch)
        if best_epoch and epoch - best_epoch >= args.patience:
            console.print(f"Early stopping at epoch {epoch}")
            break
    del batches, val_batches, model, optimizer
    # Refit from the same ImageNet initialization for the selected duration.
    selection_rows = latest
    console.rule(f"[bold cyan]Refit | {len(development)} images | {best_epoch} epochs")
    model, optimizer, scaler, density_weights, pos_weights = initialize(development)
    sampler = StratifiedOrder(development, args.seed)
    previous = None
    for epoch in range(1, best_epoch + 1):
        size = resolution(epoch)
        if previous != size:
            batches = loader(development, True, size, sampler)
            previous = size
        stats = run(batches, True, size, f"Refit {epoch}/{best_epoch}")
        latest = (selection_rows + f"\nRefit {epoch}  |  Loss {stats['loss']:.4f}  |  "
                  f"Accuracy {stats['density_correct']/stats['images']:.1%}")
    del batches
    metrics = run(loader(test, False, args.size), False, args.size, "Testing")
    metrics.update(architecture="EfficientNet-B0", initialization="ImageNet1K_V1",
                   selection_history=history, best_epoch=best_epoch, patience=args.patience,
                   validation_images=len(validation), refit_images=len(development),
                   image_size=args.size, augmentation="gain and gamma, training only")
    train = development
    weights = density_weights.cpu().numpy()
    metrics.update(split="Grouped by exam. See train_files, validation_files and test_files.",
                   train_images=len(train), density_weights=weights.tolist(),
                   matrix_axes="Rows actual, columns predicted. Findings: absent, present.",
                   threshold=0.5, absent_means="No annotation recorded",
                   untrained_categories=sorted({c for _, d in test for f in d["annotated_findings"]
                                                for c in f["categories"]} - set(classes)))
    console.print(selection_rows, highlight=False)
    summary(metrics)
    checkpoint = {
        "state_dict": model.state_dict(), "categories": classes, "density": DENSITIES,
        "image_size": args.size, "stride": 16, "seed": args.seed, "epochs": best_epoch, "architecture": "efficientnet_b0",
        "validation_files": [p.relative_to(IMAGES).as_posix() for p, _ in validation],
        "preprocessing": "12-bit expanded PNG / 65535, fit square, pad right and bottom",
        "train_files": [p.relative_to(IMAGES).as_posix() for p, _ in train],
        "test_files": [p.relative_to(IMAGES).as_posix() for p, _ in test],
        "test_metrics": metrics,
    }
    tmp = destination.with_suffix(".pth.tmp")
    try:
        torch.save(checkpoint, tmp)
        verified = torch.load(tmp, map_location="cpu", weights_only=True)
        build_model(len(classes)).load_state_dict(verified["state_dict"])
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    console.print("[green]Saved and verified[/]", destination.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Use all groups (default)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0, help="Try 2 for large datasets on Windows")
    parser.add_argument("--cpu", action="store_true", help="Force CPU for troubleshooting")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.size < 32 or args.size % 32 or args.workers < 0:
        parser.error("Use positive epochs/batch, size divisible by 32, and nonnegative workers")
    try:
        train, test = select_images()
    except ValueError as exc:
        parser.error(str(exc))
    fit(train, test, args)


if __name__ == "__main__":
    main()

