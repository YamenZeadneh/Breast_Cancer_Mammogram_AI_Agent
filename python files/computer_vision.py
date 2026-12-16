"""Build paired ML tables from a disjoint, verified VinDr study manifest."""
import argparse
from time import monotonic
from rich.table import Table
from rich import box
import os
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import pydicom
import image_processing as ip
import train_computer_vision as cv

DATA = cv.ROOT / "Datasets"
OUT = cv.MODEL.parent
sys.path.insert(0, str(DATA / "Sources"))
import download_vindr as source


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)



def sizes(n):
    """Nearest five percent per holdout, with at least one study in each evaluation set."""
    if n < 6:
        raise ValueError("Need at least six studies for four independent partitions")
    holdout = max(1, (n + 10) // 20)
    train = n - 2 * holdout
    return {"cv":train // 2, "ml":train - train // 2,
            "validation":holdout, "test":holdout}


def partition(studies):
    # Stable order independent of CSV row order. Prefer source test exams for holdouts.
    rank = lambda i: hashlib.sha256(studies[i]["study"].encode()).digest()
    ordered = sorted(studies, key=lambda i:(studies[i]["official"] != "test",rank(i)))
    counts = sizes(len(ordered))
    for role in ("test","validation","cv","ml"):
        if role == "cv":
            ordered.sort(key=rank)
        for i in ordered[:counts[role]]:
            studies[i]["split"] = role
        ordered = ordered[counts[role]:]
    return counts


def manifest(cohort="github"):
    checks = source.checksums(None)
    studies, seen = {}, set()
    if cohort == "github":
        records = cv.table(source.RAW/"splits.csv")
        for key, row in records.items():
            studies[int(key)] = dict(study=row["study_id"], views={})
        lookup = {v["study"]:i for i,v in studies.items()}
    else:
        lookup = {}
        for r in source.read_csv(source.RAW/"new200.csv"):
            i = int(r["ID"])
            view = Path(r["dest"]).parent.name
            entry = studies.setdefault(i,dict(study=r["study_id"],views={}))
            if entry["study"] != r["study_id"] or view in entry["views"]:
                raise ValueError("Inconsistent download manifest")
            entry["views"][view] = dict(r,dest="New200/"+r["dest"])
            lookup[entry["study"]] = i
    if len(studies) != len(lookup):
        raise ValueError("Study reused across IDs")
    for row in source.read_csv(source.RAW/"breast-level_annotations.csv"):
        i = lookup.get(row["study_id"])
        if i is None:
            continue
        exam = studies[i]
        view = row["laterality"]+"-"+row["view_position"]
        src = source.image_source(checks,row)
        if src in seen or view not in cv.VIEWS or exam.setdefault("official",row["split"]) != row["split"]:
            raise ValueError("Invalid annotation or duplicate image")
        seen.add(src)
        if cohort == "github":
            exam["views"][view] = dict(dest=f"Images/{view}/{i}.dcm",source=src,sha256=checks[src])
        item = exam["views"][view]
        path = (DATA/item["dest"]).resolve()
        if (item["source"] != src or item["sha256"] != checks[src] or
                not path.is_relative_to(DATA) or path.name != f"{i}.dcm"):
            raise ValueError("Invalid source mapping")
    if len(seen)!=4*len(studies) or any(set(e["views"])!=set(cv.VIEWS) for e in studies.values()):
        raise ValueError("Incomplete four-view studies")
    counts = partition(studies)
    reused = sum(e["official"]=="test" and e["split"] in ("cv","ml") for e in studies.values())
    summary = Table(box=box.SIMPLE_HEAD, header_style="bold cyan", padding=(0, 2))
    for label in ("Studies", "CV train", "ML train", "Validation", "Test"):
        summary.add_column(label, justify="right")
    summary.add_row(str(len(studies)), *(str(counts[k]) for k in ("cv","ml","validation","test")))
    cv.console.print(summary)
    if reused:
        cv.console.print(f"[yellow]Research only[/]  {reused} source test studies included in training.")
        cv.console.print("[dim]Results cannot be compared with the official benchmark.[/]")
    return studies


def annotations(studies):
    records = defaultdict(list)
    for row in source.read_csv(source.RAW / "finding_annotations.csv"):
        records[row["study_id"], row["image_id"]].append(row)
    for i, exam in studies.items():
        for view, item in exam["views"].items():
            rows = records[exam["study"], Path(item["source"]).stem]
            if not rows:
                raise ValueError(f"Missing annotation for {i}/{view}")
            r = rows[0]
            w, h = int(r["width"]), int(r["height"])
            lesions = []
            for row in rows:
                if (row["laterality"]+"-"+row["view_position"] != view or
                        row["split"] != exam["official"]):
                    raise ValueError("View or official split mismatch")
                cats = source.categories(row)
                if cats != ["No Finding"]:
                    lesions.append(dict(view=view, categories=cats, bbox_xyxy=source.box(row,w,h)))
            item["desc"] = dict(view=view, width=w, height=h, density=r["breast_density"][-1],
                                annotated_findings=lesions, no_finding_annotated=not lesions)
            item["birads"] = int(r["breast_birads"][-1])


def verify(studies):
    missing = 0
    for exam in cv.track(studies.values(), "Verifying studies"):
        for item in exam["views"].values():
            path = DATA / item["dest"]
            if not path.is_file():
                missing += 1
                continue
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Image checksum mismatch: {path}")
    if missing:
        raise SystemExit(f"Download incomplete: {4*len(studies)-missing}/{4*len(studies)} verified. No training started.")


def write_tables(files):
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as folder:
        for name, rows in files.items():
            with (Path(folder)/name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for name in files:
            (Path(folder)/name).replace(OUT/name)


def prepare(item):
    ds = pydicom.dcmread(DATA/item["dest"])
    if (ds.Columns, ds.Rows) != (item["desc"]["width"], item["desc"]["height"]):
        raise ValueError("DICOM dimensions disagree with annotation")
    return ip.prepare_image(ds.pixel_array, ds), source.parse_age(ds.get("PatientAge"))


def read_sources(studies):
    """Join the repository tables by ID. Annotations are targets only."""
    inputs, targets = cv.table(DATA/"Input.csv"), cv.table(DATA/"Output.csv")
    images, labels = cv.table(OUT/"cv_input.csv"), cv.table(OUT/"cv_output.csv")
    if not inputs.keys() == targets.keys() == images.keys() == labels.keys() == set(map(str,studies)):
        raise ValueError("Source CSV IDs differ from splits.csv")
    for i, exam in studies.items():
        key = str(i)
        exam["age"] = source.parse_age(inputs[key]["Patience_Age"])
        exam["target"] = {k:v for k,v in targets[key].items() if not k.endswith("_Heatmap")}
        for view,item in exam["views"].items():
            if inputs[key][view] != item["dest"] or images[key][view] != item["dest"]:
                raise ValueError(f"Image mismatch for {i}/{view}")
            desc = json.loads(labels[key][view+"_Description"])
            if (desc != item["desc"] or exam["target"][view[0]+"_Density"] != desc["density"]
                    or int(exam["target"][view[0]+"_BIRADS"]) != item["birads"]):
                raise ValueError(f"Annotation mismatch for {i}/{view}")
            item["desc"] = desc


def image_path(i, view):
    return cv.IMAGES/view/f"{i}.png"


def process(studies):
    for i,exam in cv.track(studies.items(), "Processing studies"):
        for view,item in exam["views"].items():
            path = image_path(i,view)
            path.parent.mkdir(parents=True,exist_ok=True)
            try:
                im,_ = prepare(item)
                im.save(path,compress_level=2)
            except Exception as exc:
                raise RuntimeError(f"Study {i}, view {view}: {exc}") from exc



def train(studies, args):
    parts = defaultdict(list)
    for i,exam in studies.items():
        if exam["split"] == "ml":
            continue
        for view,item in exam["views"].items():
            parts[exam["split"]].append((image_path(i,view),dict(item["desc"],_group=str(i))))
    cv.fit(parts["cv"],parts["test"],args,destination=cv.MODEL,validation=parts["validation"])


@torch.inference_mode()
def describe(model, categories, paths, size):
    if len(paths) != 4:
        raise ValueError("Expected four views in VIEWS order")
    batch = np.stack([cv.read_png(p, size)[0] for p in paths])
    x = torch.from_numpy(batch).to(next(model.parameters()).device, dtype=torch.float32)
    density, _, findings = model.eval()(x)
    return {v: dict(density_scores=dict(zip(cv.DENSITIES, d)),
                    finding_scores=dict(zip(categories, f)))
            for v,d,f in zip(cv.VIEWS, density.softmax(-1).tolist(), findings.sigmoid().tolist())}


def export(studies, cpu):
    ck = torch.load(cv.MODEL, map_location="cpu", weights_only=True)
    model = cv.build_model(len(ck["categories"]))
    model.load_state_dict(ck["state_dict"])
    if not cpu and torch.cuda.is_available():
        model.cuda()
    inputs, labels = [], []
    selected = [(i,e) for i,e in studies.items() if e["split"] != "cv"]
    for i, exam in cv.track(selected, "Extracting features"):
        paths, ages, maps, lesions = [], set(), {}, []
        target = dict(ID=i)
        for view in cv.VIEWS:
            item = exam["views"][view]
            if "age" not in exam:
                ds = pydicom.dcmread(DATA/item["dest"],stop_before_pixels=True)
                age = source.parse_age(ds.get("PatientAge"))
                if age:
                    ages.add(age)
            paths.append(image_path(i,view))
            desc = item["desc"]
            findings = desc["annotated_findings"]
            lesions.extend(findings)
            maps[view] = dict(width=desc["width"], height=desc["height"],
                              boxes_xyxy=[f["bbox_xyxy"] for f in findings])
            for key, value in (("Density",desc["density"]), ("BIRADS",item["birads"])):
                name = view[0]+"_"+key
                if target.setdefault(name,value) != value:
                    raise ValueError("Conflicting breast labels")
        scores = describe(model, ck["categories"], paths, ck["image_size"])
        inputs.append(dict(ID=i, split=exam["split"], Patience_Age=exam.get("age") or (next(iter(ages)) if len(ages)==1 else ""),
                           Images_Description=compact(scores)))
        target["Heatmaps_Description"] = compact(maps)
        for name, term in (("Masses","mass"), ("Calcifications","calcification")):
            target[name] = compact([f for f in lesions if any(term in c.lower() for c in f["categories"])])
        if "target" in exam:
            for field in ("Masses","Calcifications"):
                if json.loads(exam["target"][field]) != json.loads(target[field]):
                    raise ValueError(f"Conflicting {field} for study {i}")
            target.update(exam["target"])
        labels.append(target)

    write_tables({"processed_input.csv":inputs,"processed_output.csv":labels})


STAGES = ("processing","cv","export","ml")
DEPENDENCIES = {"processing":(), "cv":("processing",), "export":("processing","cv"), "ml":("export",)}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


LABELS = {"processing":"Image processing", "cv":"CV training",
          "export":"Feature extraction", "ml":"ML training"}


def elapsed(start):
    seconds = int(monotonic()-start)
    return f"{seconds//3600:02}:{seconds//60%60:02}:{seconds%60:02}"


def select_stages(p, args):
    if args.only and (args.start or args.until):
        p.error("--only cannot be combined with --from or --until")
    first = STAGES.index(args.only or args.start or STAGES[0])
    last = STAGES.index(args.only or args.until or STAGES[-1])
    selected = [s for s in STAGES[first:last+1] if not getattr(args,"skip_"+s)]
    if not selected:
        p.error("No stages selected")
    if "cv" in selected and "ml" in selected and "export" not in selected:
        p.error("Rebuild export after training CV before training ML")
    return selected


def pipeline(studies,args,selected):
    # Fingerprint the study assignments, source hashes, labels and preprocessing.
    signature = hashlib.sha256(json.dumps(studies,sort_keys=True).encode()).hexdigest()
    signature += digest(Path(ip.__file__))
    files = {
        "processing":[image_path(i,v) for i in studies for v in cv.VIEWS],
        "cv":[cv.MODEL],
        "export":[OUT/"processed_input.csv",OUT/"processed_output.csv"],
        "ml":[OUT/"ML.pth"],
    }
    def receipt(stage):
        return OUT/f".{stage}.json"

    def hashes(stage):
        return {str(p.relative_to(OUT)):digest(p) for p in files[stage]}

    def require(stage):
        try:
            saved = json.loads(receipt(stage).read_text())
            valid = saved["data"] == signature and saved["files"] == hashes(stage)
            if valid and stage == "export":
                valid = saved["model"] == digest(cv.MODEL)
        except (OSError,ValueError,KeyError):
            valid = False
        if not valid:
            raise SystemExit(f"Missing or stale {stage} outputs. Run --from {stage} or the full pipeline.")

    needed = {dep for stage in selected for dep in DEPENDENCIES[stage] if dep not in selected}
    for stage in STAGES:
        if stage in needed:
            require(stage)
    if "processing" in selected:
        verify(studies)
    if args.check:
        cv.console.print("[bold green]Checks passed[/]  No files written.")
        return
    write_tables({"study_partitions.csv":[dict(ID=i,study_id=e["study"],split=e["split"],
                  source_split=e["official"],cohort=args.cohort) for i,e in studies.items()]})
    for number,stage in enumerate(selected,1):
        started = monotonic()
        cv.console.print()
        cv.console.rule(f"[bold cyan]{number}/{len(selected)}   {LABELS[stage]}",align="left")
        receipt(stage).unlink(missing_ok=True)
        if stage == "processing":
            process(studies)
        elif stage == "cv":
            train(studies,args)
        elif stage == "export":
            export(studies,args.cpu)
        else:
            import train_ML
            torch.set_num_threads(1)
            train_ML.fit(cv.table(files["export"][0]),cv.table(files["export"][1]),
                         files["ml"][0],epochs=args.ml_epochs)
        record = dict(data=signature,files=hashes(stage))
        if stage == "export":
            record["model"] = digest(cv.MODEL)
        receipt(stage).write_text(compact(record))
        cv.console.print(f"[green]Done[/]  {LABELS[stage]}  [dim]{elapsed(started)}[/]")


def main():
    p = argparse.ArgumentParser(description="45% CV, 45% ML, 5% validation, 5% test. Run all stages by default.",
                                allow_abbrev=False)
    p.add_argument("--check",action="store_true",help="Check prerequisites without training or writing files")
    p.add_argument("--only",choices=STAGES,help="Run a single stage")
    p.add_argument("--from",dest="start",choices=STAGES,help="Resume at this stage")
    p.add_argument("--until",choices=STAGES,help="Stop after this stage")
    for stage in STAGES:
        p.add_argument("--skip-"+stage,action="store_true",help="Omit "+stage)
    p.add_argument("--cohort",choices=["github","new"],default="github")
    p.add_argument("--debug",action="store_true",help="Show the full traceback on failure")
    p.add_argument("--cpu",action="store_true")
    for key,default in (("epochs",50),("batch-size",4),("size",1024),("workers",0),
                        ("patience",4),("seed",42),("ml-epochs",150)):
        p.add_argument("--"+key,type=int,default=default)
    args = p.parse_args()
    if args.size<32 or args.size%32 or min(args.epochs,args.batch_size,args.patience,args.ml_epochs)<1 or args.workers<0:
        p.error("Invalid training settings")
    selected = select_stages(p,args)
    started = monotonic()
    mode = "CHECK" if args.check else "RUN"
    cv.console.rule(f"[bold cyan]MAMMOGRAPHY   /   MODEL PREPARATION   /   {mode}")
    cv.console.print("[bold]Dataset[/]  " + args.cohort.upper() + "    [dim]|[/]    " +
                     " [cyan]>[/] ".join({"processing":"Images","cv":"CV training","export":"Features","ml":"ML training"}[s] for s in selected))
    cv.console.print()
    if args.cpu:
        os.environ["MAMMO_DEVICE"]="cpu"
    studies = manifest(args.cohort)
    annotations(studies)
    if args.cohort == "github":
        read_sources(studies)
    pipeline(studies,args,selected)
    cv.console.rule(f"[bold green]Complete   {elapsed(started)}")


def finish_training():
    # The Windows CPython 3.15 / torch 2.14.1 build crashes during interpreter
    # teardown after autograd. Only bypass teardown after all saves have succeeded.
    if sys.platform == "win32" and sys.version_info[:2] == (3,15) and torch.__version__.startswith("2.14.1"):
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        cv.console.print("[yellow]Stopped by user.[/]")
        raise SystemExit(130)
    except (Exception, SystemExit) as exc:
        if "--debug" in sys.argv or (isinstance(exc,SystemExit) and isinstance(exc.code,int)):
            raise
        cv.console.print("Stopped  " + str(exc), style="bold red",markup=False,highlight=False)
        cv.console.print("[dim]Use --debug for the full traceback.[/]")
        raise SystemExit(1)
    if "--check" not in sys.argv:
        finish_training()
