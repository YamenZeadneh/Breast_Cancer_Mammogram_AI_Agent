"""Score processed PNG views from one breast, without labels, masks or case tables."""
import argparse
import hashlib
from pathlib import Path
import torch
import numpy as np
import breast_ensemble as be
import malignancy_features as mf


@torch.inference_mode()
def score(paths,cpu=False):
    paths=[Path(p).resolve(strict=True) for p in paths]
    if not paths or len(paths)!=len(set(paths)):
        raise ValueError("Provide distinct views of one breast.")
    if len({p.parent.name[0] for p in paths if p.parent.name in mf.cv.VIEWS})>1:
        raise ValueError("Do not mix left and right breasts.")
    state=torch.load(be.PATH,map_location="cpu",weights_only=True)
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


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("png",nargs="+",type=Path)
    p.add_argument("--cpu",action="store_true")
    args=p.parse_args()
    value,cut=score(args.png,args.cpu)
    print(f"Research score {value:.5f} | threshold {cut:.5f} | class {int(value>=cut)}")
    print("This score is uncalibrated. Research use only.")
