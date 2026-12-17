"""Re-encode the full fixed test split, retaining paired views across batch boundaries."""
from collections import defaultdict
import hashlib
import torch,numpy as np
from hybrid import Predictor,checkpoint
from merged_data import Dataset,OUT,vc
from train_malignancy import report

def run():
    torch.set_num_threads(4)
    net=Predictor(checkpoint=checkpoint("enhanced"))
    ds=Dataset()
    if net.state["merged_key"]!=ds.key:raise ValueError("Snapshot mismatch")
    rows=[r for r in ds.rows if r["split"]=="test"]
    raw=defaultdict(list)
    for i in range(0,len(rows),4):
        paths=[]
        for r in rows[i:i+4]:
            p=OUT.parent/r["path"]
            if hashlib.sha256(p.read_bytes()).hexdigest()!=r["digest"]:raise ValueError(p)
            paths.append(p)
        for name,x in net.features(paths).items():raw[name].append(x)
        if i%120==0:print(i,len(rows),flush=True)
    direct=vc.score(rows,net.state,{k:torch.cat(v) for k,v in raw.items()})
    del raw
    cached=vc.score(rows,net.state,{k:ds.get(k)[~ds.dev] for k in net.sources})
    threshold=net.state["threshold"]
    y=ds.labels(True)
    cbis=ds.sites[~ds.dev]=="CBIS"
    for label,ix in [("CBIS",cbis),("CMMD",~cbis)]:
        print(label,report(y[ix],direct[ix],threshold))
        print("Changed decisions",int(((cached[ix]>=threshold)!=(direct[ix]>=threshold)).sum()))
    if not np.isfinite(direct).all():raise ValueError("Nonfinite scores")
if __name__=="__main__":run()
