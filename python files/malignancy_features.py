"""Frozen image representations for the CBIS malignancy experiments."""
from pathlib import Path
import hashlib, json
import torch
import numpy as np
from torch.nn import functional as F
import train_computer_vision as cv
from concurrent.futures import ThreadPoolExecutor

OUT = cv.MODEL.parent
CACHE = OUT / "feature_cache"
PRETRAINED = cv.ROOT / ".torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth"


def rows():
    x = cv.table(OUT/"processed_input.csv")
    partitions = cv.table(OUT/"study_partitions.csv")
    if x.keys()!=partitions.keys():
        raise ValueError("Partition IDs disagree")
    groups = {}
    for i,r in x.items():
        for k in ("patient_id","view","split","fold"):
            if r[k]!=partitions[i][k]:
                raise ValueError("Partition mismatch")
        if r["view"] not in cv.VIEWS or not i.isdecimal():
            raise ValueError("Invalid image path")
        allowed_folds = set("01234") if r["split"]=="training" else {""}
        if r["split"] not in ("training","validation","test") or r["fold"] not in allowed_folds:
            raise ValueError("Unexpected partition or fold")
        key = (r["split"],r["fold"])
        if groups.setdefault(r["patient_id"],key)!=key:
            raise ValueError("Patient overlap")
    return list(x.values())


def path(row):
    return cv.IMAGES/row["view"]/(row["ID"]+".png")


def fingerprint(records):
    return hashlib.sha256(json.dumps([(r["ID"],r["view"],json.loads(path(r).with_suffix(".json").read_text())["png"]) for r in records]).encode()).hexdigest()


@torch.inference_mode()
def encode(net,x,paths,source,size):
    if "Crop" in source:
        from PIL import Image
        views=[]
        for tensor,p in zip(x,paths):
            with Image.open(p) as im:
                scale=1024/max(im.size)
                w,h=[max(1,round(d*scale)) for d in im.size]
            views.append(F.interpolate(tensor[None,:,:h,:w],(size,size//2),
                                       mode="bilinear",align_corners=False)[0])
        x=torch.stack(views)
    elif size!=1024:
        x=F.interpolate(x,(size,size),mode="area")
    if "Flip" in source:
        x=x.flip(-1)
    with torch.autocast(device_type=x.device.type,enabled=x.is_cuda):
        z=net.encoder((x-net.mean)/net.std).float().flatten(2)
    return torch.cat([z.mean(2),z.std(2),z.amax(2)],1)


@torch.inference_mode()
def extract(extra=False, required=None, cpu=False):
    records=rows()
    key=fingerprint(records)
    # Check actual pixels before reusing cached features, including standalone evaluation.
    for r in cv.track(records,"Checking PNGs"):
        p=path(r)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=json.loads(p.with_suffix(".json").read_text())["png"]:
            raise ValueError(f"PNG mismatch {p}")
    CACHE.mkdir(exist_ok=True)
    device="cuda" if not cpu and torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    torch.manual_seed(42)
    jobs=[("imagenet",512),("imagenet",1024),("cbis",1024)]
    if extra:
        jobs=[("imagenetFlip",1024),("imagenetCrop",768),("imagenetCropFlip",768)]
    if required is not None:
        jobs=[(name.rsplit("_",1)[0],int(name.rsplit("_",1)[1])) for name in dict.fromkeys(required)]
    for source,size in jobs:
        model_path=PRETRAINED if source.startswith("imagenet") else cv.MODEL
        digest=hashlib.sha256(model_path.read_bytes()).hexdigest()
        dest=CACHE/f"{source}_{size}_{key[:12]}_{digest[:12]}.pt"
        if dest.exists():
            continue
        if source.startswith("imagenet") and not digest.startswith("7f5810bc"):
            raise ValueError("Invalid ImageNet weights")
        net=cv.build_model(2,pretrained=source.startswith("imagenet"))
        if source=="cbis":
            net.load_state_dict(torch.load(cv.MODEL,map_location="cpu",weights_only=True)["state_dict"])
        net.eval().to(device)
        cv.console.print(f"[cyan]Extracting[/]  {source}  /  {size} px",highlight=False)
        outputs=[]
        batch=6
        def read(r):
            p=path(r)
            return cv.read_png(p,1024)[0]
        with ThreadPoolExecutor(3) as pool:
            for start in cv.track(range(0,len(records),batch),"Feature batches"):
                part=records[start:start+batch]
                x=torch.from_numpy(np.stack(list(pool.map(read,part)))).to(device,dtype=torch.float32)
                feat=encode(net,x,[path(r) for r in part],source,size)
                outputs.append(feat.cpu())
        features=torch.cat(outputs)
        assert features.isfinite().all()
        tmp=dest.with_suffix(".tmp")
        torch.save(dict(key=key,weights=digest,features=features),tmp)
        tmp.replace(dest)
        cv.console.print(f"[green]Saved[/]  {features.shape[0]:,} images  /  {features.shape[1]:,} features",highlight=False)


if __name__=="__main__":
    import sys
    extract("--extra" in sys.argv)
