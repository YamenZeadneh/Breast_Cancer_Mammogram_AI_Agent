"""CBIS-DDSM image-level research pipeline. Keep every view of a patient together."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import pydicom
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"Datasets/Sources"))
import cbis_data as data
import train_computer_vision as cv
import image_processing as ip


def load(check_tables=False):
    rows = data.read_plan()
    import time
    paths = (data.ROOT/"Input.csv", data.ROOT/"Output.csv", data.OUT/"cv_input.csv", data.OUT/"cv_output.csv")
    keys = {r["ID"] for r in rows}
    if not keys or len(keys)!=len(rows):
        raise ValueError("Empty or duplicate CBIS IDs")
    # The downloader publishes four files independently. Retry across a refresh.
    for attempt in range(5):
        inputs, targets, images, labels = [cv.table(p) for p in paths]
        ready = {i for i, entry in inputs.items() if entry["Download_Status"] in ("ready","image_only")}
        if set(inputs)==set(targets)==keys and set(images)==set(labels)==ready:
            break
        time.sleep(0.2)
    else:
        raise ValueError("Raw IDs or verified CV table IDs disagree")
    grouped, studies = {}, {}
    review=0
    for row in rows:
        i, pid, view = row["ID"],row["patient"],row["view"]
        role, fold = row["split"],row["fold"]
        if grouped.setdefault(pid,(role,fold))!=(role,fold):
            raise ValueError("Patient split overlap")
        if (role not in ("training","validation","test") or
                fold not in (set("01234") if role=="training" else {""})):
            raise ValueError("Invalid CBIS split")
        if view not in cv.VIEWS or row["path"]!=f"Images/{view}/{int(i)}.dcm":
            raise ValueError("Unsafe image path")
        status = inputs[i]["Download_Status"]
        if status not in ("ready","image_only","review","pending"):
            raise ValueError(f"Invalid status for {i}")
        receipt = data.result_path(row) if status=="ready" else data.review_path(row)
        meta = json.loads(receipt.read_text()) if status!="pending" else {}
        if (status=="image_only") != bool(meta.get("image_only")):
            raise ValueError(f"Incorrect supervision type for {i}")
        if (inputs[i], targets[i]) != data.raw_pair(row, status, meta):
            raise ValueError(f"Raw table mismatch for {i}")
        if status=="pending":
            continue
        if not (data.ROOT/row["path"]).is_file() and not data.has_processed(row):
            raise ValueError(f"Missing DICOM for {i}")
        if status=="review":
            review+=1
            continue
        if (images[i], labels[i]) != data.cv_pair(row, meta):
            raise ValueError(f"CV table mismatch for {i}")
        findings = json.loads(labels[i]["annotated_findings"])
        if any(not (data.OUT/f["mask"]).is_file() for f in findings):
            raise ValueError(f"Missing ROI for {i}")
        pathologies = json.loads(targets[i]["pathology"])
        desc = dict(view=view, height=int(images[i]["Rows"]), width=int(images[i]["Columns"]),
                    density=labels[i]["density"], annotated_findings=findings)
        item = dict(dest=images[i]["image"], sha256=images[i]["sha256"], desc=desc)
        studies[i]=dict(study=pid,split=role,fold=fold,official="test" if role=="test" else "training",
                        views={view:item},pathology=pathologies)
    limited = sum(e["Download_Status"]=="image_only" for e in inputs.values())
    cv.console.print(f"CBIS-DDSM | {len(grouped)} patients | {len(studies)}/{len(rows)} images | {len(studies)-limited} verified ROI | {limited} classification only | {review} excluded")
    if len(studies)+review!=len(rows) and not check_tables:
        raise SystemExit("Download incomplete. Use Datasets/Expanded.cmd to monitor or resume.")
    if not check_tables:
        groups = {(s["split"],s["fold"]) for s in studies.values()}
        if groups != {("training",str(k)) for k in range(5)} | {("validation",""),("test","")}:
            raise ValueError("Missing verified training fold, validation or test data")
    return studies


def verify_item(item, digest):
    source = data.ROOT / item["dest"]
    if source.exists() and digest(source) != item["sha256"]:
        raise ValueError(f"DICOM checksum mismatch: {source.name}")
    for finding in item["desc"]["annotated_findings"]:
        if digest(data.OUT/finding["mask"]) != finding["sha256"]:
            raise ValueError(f"ROI checksum mismatch: {finding['mask']}")


def prepare(item,size):
    ds=pydicom.dcmread(data.ROOT/item["dest"])
    if (ds.Rows,ds.Columns)!=(item["desc"]["height"],item["desc"]["width"]):
        raise ValueError("CBIS dimensions disagree")
    pixels=ds.pixel_array
    if pixels.ndim!=2 or ds.PhotometricInterpretation not in ("MONOCHROME1","MONOCHROME2"):
        raise ValueError("Expected grayscale mammogram")
    # Scanned film may lack physical spacing. Resize proportionally without inventing it.
    image=Image.fromarray(pixels).convert("F")
    image.thumbnail((size,size),Image.Resampling.LANCZOS)
    x=np.asarray(image)
    if ds.PhotometricInterpretation=="MONOCHROME1":
        x=-x
    return ip.prepare_image(x)


def export(studies,args,cross_fit,describe,image_path,write_tables):
    ck=torch.load(cv.MODEL,map_location="cpu",weights_only=True)
    categories=ck["categories"]
    oof=cross_fit(studies,args,categories)
    model=cv.build_model(len(categories))
    model.load_state_dict(ck["state_dict"])
    if torch.cuda.is_available() and not args.cpu:
        model.cuda()
    inputs,targets=[],[]
    for i,e in cv.track(studies.items(),"CBIS features"):
        view=next(iter(e["views"]))
        scores=oof[i] if e["split"]=="training" else describe(
            model,categories,[image_path(i,view)],ck["image_size"],[view])
        key=dict(ID=i,patient_id=e["study"],view=view)
        inputs.append(dict(key,split=e["split"],fold=e["fold"],Images_Description=json.dumps(scores[view])))
        targets.append(dict(key,pathology=json.dumps(e["pathology"]),malignant=int("MALIGNANT" in e["pathology"])))
    write_tables({"processed_input.csv":inputs,"processed_output.csv":targets})
