"""Paired patient bootstrap for fixed predictions on the original test split."""
import numpy as np
import torch
import vit_candidate as vc
from hybrid import checkpoint

def compare(rows, draws=10000, candidate="blend", reference="hybrid"):
    test=np.array([r["split"]=="test" for r in rows])
    patients=np.array([r["patient_id"] for r in rows])[test]
    _,idx=np.unique(patients,return_inverse=True)
    truth=vc.targets(rows,"test")
    def correct(profile):
        state=torch.load(checkpoint(profile),map_location="cpu",weights_only=True)
        return ((vc.predict(rows,state)[test]>=state["threshold"])==truth).astype(int)
    diff=correct(candidate)-correct(reference)
    rng=np.random.default_rng(20261217)
    sample=rng.integers(idx.max()+1,size=(draws,idx.max()+1))
    for name,mask in (("accuracy",np.ones_like(truth)),("sensitivity",truth)):
        n=np.bincount(idx,weights=mask)[sample].sum(1)
        delta=np.bincount(idx,weights=mask*diff)[sample].sum(1)
        print(name,"percentage points",100*(mask*diff).sum()/mask.sum(),
              "95% percentile interval",np.percentile(100*delta[n>0]/n[n>0],[2.5,97.5]))

if __name__=="__main__":
    torch.set_num_threads(4)
    compare(vc.mf.rows())
