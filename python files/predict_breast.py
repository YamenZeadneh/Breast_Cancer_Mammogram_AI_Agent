"""Score processed PNG views from one breast, without labels, masks or case tables."""
import argparse
import hashlib
from pathlib import Path
import torch
import numpy as np
import breast_ensemble as be
import malignancy_features as mf
import terminal_ui as ui
import refit_development as refit


@torch.inference_mode()
def score(paths,cpu=False,profile="hybrid"):
    paths=[Path(p).resolve(strict=True) for p in paths]
    if not paths or len(paths)!=len(set(paths)):
        raise ValueError("Provide distinct views of one breast.")
    if len({p.parent.name[0] for p in paths if p.parent.name in mf.cv.VIEWS})>1:
        raise ValueError("Do not mix left and right breasts.")
    if profile in ("hybrid","blend","paired","merged","enhanced","transfer"):
        from hybrid import Predictor,checkpoint
        return Predictor(cpu,checkpoint(profile)).predict(paths)
    state=refit.checkpoint(profile)
    digest=hashlib.sha256(mf.PRETRAINED.read_bytes()).hexdigest()
    if any(m["weights"]!=digest for m in state["models"]):
        raise ValueError("Unexpected backbone weights")
    device="cuda" if not cpu and torch.cuda.is_available() else "cpu"
    net=mf.cv.build_model(2,pretrained=True).to(device).eval()
    x=torch.from_numpy(np.stack([mf.cv.read_png(p,1024)[0] for p in paths])).to(device,dtype=torch.float32)
    group=[dict(patient_id="one",view="X",split="new") for _ in paths]
    scores=[]
    for m in state["models"]:
        name,size=m["source"].rsplit("_",1)
        raw=mf.encode(net,x,paths,name,int(size)).cpu()
        z=be.transform(raw,group,m["kind"],m["mean"],m["std"])
        scores.append((z[0]@m["coef"]).item())
    return float(np.mean(scores)),state["threshold"]


def resolve_inputs(inputs):
    if len(inputs)==1 and inputs[0].isdecimal():
        index=mf.cv.table(mf.OUT/"cv_input.csv")
        row=index.get(str(int(inputs[0])))
        if row is None:
            raise ValueError("Unknown image ID. Choose an ID from processed Dataset/cv_input.csv.")
        paths=[]
        for r in index.values():
            if r["patient_id"]==row["patient_id"] and r["view"][0]==row["view"][0]:
                if r["view"] not in mf.cv.VIEWS or not r["ID"].isdecimal() or r["split"]!=row["split"]:
                    raise ValueError("Inconsistent view metadata")
                paths.append(mf.path(r))
    else:
        paths=[Path(arg) for arg in inputs]
    for path in paths:
        if path.suffix.lower()!=".png" or not path.is_file():
            raise ValueError(f"Expected a processed PNG file: {path}")
    return paths


def run(inputs,cpu=False,profile="hybrid"):
    if profile in ("merged","enhanced","transfer") and len(inputs)==1 and inputs[0].startswith("CMMD/"):
        from cmmd_features import ROOT
        import json,re
        if not re.fullmatch(r"CMMD/D[12]-[0-9]{4}/[LR]",inputs[0]):
            raise ValueError("Use CMMD/D1-0001/L with the patient ID and annotated side")
        _,pid,side=inputs[0].split("/")
        index=json.loads((ROOT/"index"/(pid+".json")).read_text())
        selected=[r for r in index if r["patient_id"]==pid and r["view"][0]==side]
        if len(selected)!=2:raise ValueError("No annotated pair on this side")
        paths=[ROOT/"PNG"/r["png"] for r in selected]
        for p,r in zip(paths,selected):
            if p.parent!=ROOT/"PNG" or hashlib.sha256(p.read_bytes()).hexdigest()!=r["digest"]:
                raise ValueError("Invalid CMMD image")
    else:
        paths=resolve_inputs(inputs)
    device="CPU" if cpu or not torch.cuda.is_available() else torch.cuda.get_device_name(0)
    ui.header("PREDICT / "+profile,device,f"{len(paths)} processed PNG(s)",dataset="CBIS-DDSM + CMMD" if profile in ("merged","enhanced","transfer") else "CBIS-DDSM")
    with mf.cv.console.status("Reading images and scoring views...",spinner="dots"):
        value,cut=score(paths,cpu,profile)
    ui.prediction(paths,value,cut)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",nargs="+",metavar="ID_OR_PNG")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--profile",choices=["transfer","enhanced","merged","paired","blend","hybrid","balanced","sensitivity","equal-cost"],default="hybrid")
    args=p.parse_args()
    try:
        run(args.inputs,args.cpu,args.profile)
    except (OSError,ValueError) as exc:
        p.error(str(exc))
