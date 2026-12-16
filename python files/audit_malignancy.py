"""Audit split independence, repeated PNGs and image-level metrics with patient resampling."""
import json
import numpy as np
import torch
from breast_ensemble import mf,PATH,predict,targets,report


def audit():
    torch.set_num_threads(4)
    rows=mf.rows()
    hashes={}
    for r in rows:
        receipt=json.loads(mf.path(r).with_suffix(".json").read_text())
        for kind in ("source","png"):
            key=(kind,receipt[kind])
            if hashes.setdefault(key,r["split"])!=r["split"]:
                raise ValueError("Cross-partition image overlap")
    state=torch.load(PATH,weights_only=True,map_location="cpu")
    if state["source_key"]!=mf.fingerprint(rows):
        raise ValueError("Dataset changed")
    scores=predict(rows,state)
    test=np.array([r["split"]=="test" for r in rows])
    cases=[r for r in rows if r["split"]=="test"]
    y=targets(rows,"test")
    s=scores[test]
    t=state["threshold"]
    ids=[json.loads(mf.path(r).with_suffix(".json").read_text())["png"] for r in cases]
    _,counts=np.unique(ids,return_counts=True)
    from collections import Counter
    multiplicity=Counter(ids)
    weights=np.array([1/multiplicity[i] for i in ids])
    patients,groups=np.unique([r["patient_id"] for r in cases],return_inverse=True)
    cells=2*y+(s>=t)
    cm=np.zeros((len(patients),4),int)
    np.add.at(cm,(groups,cells),1)
    rng=np.random.default_rng(42)
    boot=cm[rng.integers(len(cm),size=(5000,len(cm)))].sum(1)
    acc=(boot[:,0]+boot[:,3])/boot.sum(1)
    print("Test patients",len(cm),"distinct PNGs",len(counts))
    print("Equal weight per distinct PNG",np.average((s>=t)==y,weights=weights))
    print("Patient bootstrap accuracy interval",np.quantile(acc,[.025,.975]))
    print("Full test",report(y,s,t))


if __name__=="__main__":
    audit()
