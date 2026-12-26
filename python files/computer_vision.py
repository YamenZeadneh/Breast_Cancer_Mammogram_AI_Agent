"""Build paired ML tables from a patient-grouped CBIS-DDSM manifest."""
import argparse
from time import monotonic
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
import image_processing as ip
import train_computer_vision as cv

DATA = cv.ROOT / "Datasets"
OUT = cv.MODEL.parent
sys.path.insert(0, str(DATA / "Sources"))
import cbis_pipeline as cbis
import train_ML
import terminal_ui as ui


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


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


def image_path(i, view):
    return cv.IMAGES/view/f"{i}.png"


# The mask folder move did not change pixel conversion. Keep previously
# released DICOMs resumable only for these exact source revisions.
def preprocessing_digest(module):
    aliases = {
        "89b73681417718778f50a8f3c128c37ebf5d34e282c6bfc59d9d446b372616a2": "6595c9af2e592e286a7638dc69c8e903156760132acf48d8bddd8fa9b6f040eb",
        "ea520f77fe9efd8b3ed380fc08e6f89748c934285a769828cd78b577e32766bd": "fe568cec77a9c82c5ceea6307aa543d1737cc79adf59685ab86346d325d57d3e",
    }
    checksum = digest(Path(module.__file__))
    return aliases.get(checksum, checksum)


def process(studies,args):
    import shutil
    from PIL import Image

    delete = getattr(args,"delete_originals",False) and not args.check
    version = preprocessing_digest(ip) + preprocessing_digest(cbis)

    def convert(pair):
        i,exam = pair
        for view,item in exam["views"].items():
            src = DATA/item["dest"]
            path = image_path(i,view)
            if (not i.isdecimal() or view not in cv.VIEWS or
                    src.resolve() != DATA.resolve()/"Images"/view/f"{i}.dcm" or
                    path.resolve() != OUT.resolve()/"Images"/view/f"{i}.png"):
                raise ValueError(f"Unsafe path for {i}")
            source_exists = src.is_file()
            before = src.stat() if source_exists else None
            cbis.verify_item(item,digest)
            record = path.with_suffix(".json")
            config = dict(source=item["sha256"], size=args.size, preprocessing=version)
            cached = False
            if record.is_file() and path.is_file():
                saved = json.loads(record.read_text())
                cached = saved == dict(config,png=digest(path))
            if not cached and not source_exists:
                raise ValueError(f"Missing or incompatible PNG for {i}. Restore the original with Datasets/Expanded.cmd resume.")
            if args.check:
                continue
            if not cached:
                if not delete and shutil.disk_usage(OUT).free < 10*1024**3 + 256*1024**2:
                    raise SystemExit("Low space. Use --delete-originals to release verified DICOMs.")
                path.parent.mkdir(parents=True,exist_ok=True)
                im = cbis.prepare(item,args.size)
                tmp = path.with_suffix(".png.tmp")
                with tmp.open("wb") as f:
                    im.save(f,format="PNG",compress_level=2)
                    f.flush()
                    os.fsync(f.fileno())
                with Image.open(tmp) as decoded:
                    if decoded.mode != im.mode or not np.array_equal(np.asarray(im),np.asarray(decoded)):
                        raise ValueError(f"PNG round-trip failed for {i}")
                stamp = dict(config,png=digest(tmp))
                tmp.replace(path)
                marker = record.with_suffix(".json.tmp")
                with marker.open("w") as f:
                    f.write(compact(stamp))
                    f.flush()
                    os.fsync(f.fileno())
                marker.replace(record)
                if digest(path)!=stamp["png"] or json.loads(record.read_text())!=stamp:
                    raise ValueError(f"PNG commit failed for {i}")
            if delete and source_exists:
                now = src.stat()
                if (now.st_ino,now.st_size,now.st_mtime_ns)!=(before.st_ino,before.st_size,before.st_mtime_ns):
                    raise ValueError(f"Source changed during processing: {i}")
                src.unlink()

    label = "Verifying" if args.check else "Converting and releasing DICOMs" if delete else "Processing"
    # Process one file at a time, even when disk space is down to one PNG.
    previous = os.environ.get("MAMMO_DEVICE")
    try:
        os.environ["MAMMO_DEVICE"] = "cpu"
        for index,pair in enumerate(cv.track(studies.items(),label),1):
            convert(pair)
            if not cv.console.is_terminal and (index == 1 or index % 50 == 0 or index == len(studies)):
                cv.console.print(f"{label}  {index}/{len(studies)}")
    finally:
        if previous is None:
            os.environ.pop("MAMMO_DEVICE",None)
        else:
            os.environ["MAMMO_DEVICE"] = previous


def train(studies, args):
    parts = defaultdict(list)
    for i,exam in studies.items():
        for view,item in exam["views"].items():
            parts[exam["split"]].append((image_path(i,view),dict(item["desc"],_group=exam["study"])))
    cv.fit(parts["training"],parts["test"],args,destination=cv.MODEL,validation=parts["validation"])


@torch.inference_mode()
def describe(model, categories, paths, size, views):
    if len(paths) != len(views):
        raise ValueError("Image/view count mismatch")
    batch = np.stack([cv.read_png(p, size)[0] for p in paths])
    x = torch.from_numpy(batch).to(next(model.parameters()).device, dtype=torch.float32)
    density, _, findings = model.eval()(x)
    return {v: dict(density_scores=dict(zip(cv.DENSITIES, d)),
                    finding_scores=dict(zip(categories, f)))
            for v,d,f in zip(views, density.softmax(-1).tolist(), findings.sigmoid().tolist())}


def cross_fit(studies, args, categories):
    """Score each development study once, using a fixed schedule independent of held-out labels."""
    import copy
    config = copy.copy(args)
    config.epochs = args.oof_epochs
    training = {i:e for i,e in studies.items() if e["split"]=="training"}
    results = {}
    cv.console.print(f"[bold cyan]Out-of-fold features[/]   5 folds   |   {config.epochs} epochs each   |   {args.size} px",highlight=False)
    for fold in map(str,range(5)):
        started=monotonic()
        fit,held = [],[]
        for i,e in training.items():
            if e["fold"]==fold:
                held.append(i)
            else:
                fit.extend((image_path(i,v),dict(e["views"][v]["desc"],_group=e["study"])) for v in e["views"])
        config.fold_label=f"Fold {int(fold)+1}/5"
        model,names = cv.fit(fit,[],config,validation=[],fold_only=True)
        for i in cv.track(held,config.fold_label+"  Predicting"):
            views=list(training[i]["views"])
            scores = describe(model,names,[image_path(i,v) for v in views],args.size,views)
            for view in scores.values():
                view["finding_scores"] = {k:view["finding_scores"].get(k,0.0) for k in categories}
            results[i] = scores
        del model
        cv.console.print(f"[green]Done[/]  {config.fold_label}   {len(fit):,} train   {len(held):,} held out   [cyan]{elapsed(started)}[/]",highlight=False)
    if results.keys()!=training.keys():
        raise ValueError("Incomplete OOF predictions")
    return results


STAGES = ("processing","cv","export","ml")
DEPENDENCIES = {"processing":(), "cv":("processing",), "export":("processing","cv"), "ml":("processing","export")}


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
    signature += preprocessing_digest(ip)
    signature += str(args.size)+preprocessing_digest(cbis)
    files = {
        "processing":[image_path(i,v) for i,e in studies.items() for v in e["views"]],
        "cv":[cv.MODEL],
        "export":[OUT/"processed_input.csv",OUT/"processed_output.csv"],
        "ml":[OUT/"ML.pth",OUT/"breast_ensemble.pth"],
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
    if args.check and "processing" in selected:
        process(studies,args)
    if args.check:
        cv.console.print("[bold green]Checks passed[/]  No files written.")
        return
    write_tables({"study_partitions.csv":[dict(ID=i,patient_id=e["study"],view=next(iter(e["views"])),split=e["split"],fold=e.get("fold",""),
                  source_split=e["official"],cohort=args.cohort) for i,e in studies.items()]})
    for number,stage in enumerate(selected,1):
        started = monotonic()
        cv.console.print()
        cv.console.rule(f"[bold cyan]{number}/{len(selected)}   {LABELS[stage]}",align="left")
        receipt(stage).unlink(missing_ok=True)
        if stage == "processing":
            process(studies,args)
        elif stage == "cv":
            train(studies,args)
        elif stage == "export":
            cbis.export(studies,args,cross_fit,describe,image_path,write_tables)
        else:
            torch.set_num_threads(1)
            train_ML.fit(cv.table(files["export"][0]),cv.table(files["export"][1]),
                         files["ml"][0],epochs=args.ml_epochs)
            import breast_ensemble
            breast_ensemble.train(args.cpu)
            breast_ensemble.evaluate()
        record = dict(data=signature,files=hashes(stage))
        if stage == "export":
            record["model"] = digest(cv.MODEL)
        receipt(stage).write_text(compact(record))
        if stage == "cv" and getattr(args,"deepseek_review",False):
            try:
                from review_training import review
                cv.console.print("Local review: "+str(review(cv.MODEL)),markup=False)
            except Exception as exc:
                cv.console.print("Optional review unavailable: "+str(exc),markup=False)
        cv.console.print(f"[green]Done[/]  {LABELS[stage]}  [dim]{elapsed(started)}[/]")


def main(argv=None):
    p = argparse.ArgumentParser(description="CBIS-DDSM patient-grouped training with five OOF folds. Run all stages by default.",
                                allow_abbrev=False)
    p.add_argument("--deepseek-review",action="store_true",help="Review CV training and validation history locally after saving")
    p.add_argument("--check",action="store_true",help="Check prerequisites without training or writing files")
    p.add_argument("--only",choices=STAGES,help="Run a single stage")
    p.add_argument("--from",dest="start",choices=STAGES,help="Resume at this stage")
    p.add_argument("--until",choices=STAGES,help="Stop after this stage")
    for stage in STAGES:
        p.add_argument("--skip-"+stage,action="store_true",help="Omit "+stage)
    p.add_argument("--cohort",choices=["cbis"],default="cbis")
    p.add_argument("--delete-originals",action="store_true",
                   help="Delete each DICOM only after verifying its processed PNG and saved checksums")
    p.add_argument("--debug",action="store_true",help="Show the full traceback on failure")
    p.add_argument("--cpu",action="store_true")
    for key,default in (("epochs",50),("batch-size",4),("size",1024),("workers",0),
                        ("patience",4),("seed",42),("ml-epochs",150),("oof-epochs",5)):
        p.add_argument("--"+key,type=int,default=default)
    p.add_argument("--check-tables",action="store_true",help="Check CBIS tables and verified file paths during download")
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--predict",nargs="+",metavar="ID_OR_PNG",help="Use a saved model on one image ID with its paired views, or explicit processed PNGs")
    actions.add_argument("--evaluate",action="store_true",help="Evaluate saved weights on processed images without training")
    actions.add_argument("--processed",action="store_true",help="Retrain starting at CV with verified processed PNGs")
    p.add_argument("--profile",choices=["transfer","enhanced","merged","paired","blend","hybrid","balanced","sensitivity","equal-cost"],
                   help="Saved checkpoint and operating point for --predict or --evaluate")
    args = p.parse_args(argv)
    if args.profile and not (args.predict or args.evaluate):
        p.error("--profile requires --predict or --evaluate")
    args.profile=args.profile or "hybrid"
    if args.processed:
        if args.only or args.start or args.delete_originals:
            p.error("--processed starts at CV and cannot be combined with --only, --from or --delete-originals")
        args.start="cv"
    if (args.predict or args.evaluate) and (args.only or args.start or args.until or args.check or args.check_tables
            or args.delete_originals or any(getattr(args,"skip_"+k) for k in STAGES)):
        p.error("Saved-model commands cannot be combined with training or check flags")
    if args.size<32 or args.size%32 or min(args.oof_epochs,args.epochs,args.batch_size,args.patience,args.ml_epochs)<1 or args.workers<0:
        p.error("Invalid training settings")
    selected = select_stages(p,args)
    started = monotonic()
    mode = "CHECK" if args.check or args.check_tables else "TRAIN"
    device = "CPU" if args.cpu or not torch.cuda.is_available() else torch.cuda.get_device_name(0)
    # Keep temporary training files alongside the output on the project drive.
    import tempfile
    tempfile.tempdir = str(OUT)
    for name in ("TEMP","TMP","TMPDIR"):
        os.environ[name] = str(OUT)
    if args.cpu:
        os.environ["MAMMO_DEVICE"]="cpu"
    if args.predict:
        import predict_breast
        predict_breast.run(args.predict,args.cpu,args.profile)
        return
    if args.evaluate:
        if args.profile in ("merged","enhanced","transfer"):
            import evaluate_merged
            ui.header("EVALUATE","CPU",args.profile+"  /  cached image features",dataset="CBIS-DDSM + CMMD")
            evaluate_merged.evaluate(candidate="transfer_candidate" if args.profile=="transfer" else "source_candidate" if args.profile=="enhanced" else "merged_fused_candidate")
            return
        import breast_ensemble as be
        ui.header("EVALUATE",device,args.profile+"  /  processed PNGs")
        if args.profile in ("hybrid","blend","paired"):
            import hybrid
            hybrid.evaluate(args.cpu,hybrid.checkpoint(args.profile))
            return
        if args.profile!="balanced":
            import refit_development
            refit_development.evaluate(args.profile,args.cpu)
            return
        state=torch.load(be.PATH,map_location="cpu",weights_only=True)
        be.mf.extract(required=[m["source"] for m in state["models"]],cpu=args.cpu)
        be.evaluate()
        return
    labels={"processing":"Images","cv":"CV","export":"Features","ml":"ML"}
    ui.header(mode,device,"Tables" if args.check_tables else " > ".join(labels[k] for k in selected))
    if args.check_tables:
        cbis.load(True)
        return
    if args.delete_originals and "processing" not in selected:
        p.error("--delete-originals requires processing")
    if sys.platform=="win32" and "processing" in selected and not args.check:
        import msvcrt
        with (cbis.data.CACHE/"download.lock").open("a+b") as lock:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            studies=cbis.load()
            pipeline(studies,args,selected)
    else:
        pipeline(cbis.load(),args,selected)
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
