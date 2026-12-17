"""Paired image comparisons, resampling whole patients instead of individual views."""
import numpy as np
import torch
import vit_candidate as vc
import refit_development as refit


def compare(rows,state):
    mask=np.array([r["split"]=="test" for r in rows])
    y=vc.targets(rows,"test")
    candidate=vc.predict(rows,state)[mask]
    patients,idx=np.unique([r["patient_id"] for r in rows if r["split"]=="test"],return_inverse=True)
    splits={}
    for r in rows:
        if splits.setdefault(r["patient_id"],r["split"])!=r["split"]:
            raise ValueError("Patient overlap")
    draws=np.random.default_rng(42).integers(len(patients),size=(5000,len(patients)))
    def summary(s,t):
        cells=np.zeros((len(patients),4),dtype=int)
        np.add.at(cells,(idx,2*y+(s>=t)),1)
        tn,fp,fn,tp=cells[draws].sum(1).T
        return np.stack([(tn+tp)/(tn+fp+fn+tp),tp/(tp+fn)])
    metrics=vc.report(y,candidate,state["threshold"])
    print(len(patients),len(y),metrics)
    cur=summary(candidate,state["threshold"])
    for name in ("balanced","equal-cost","sensitivity"):
        prev=refit.checkpoint(name)
        if prev["source_key"]!=state["source_key"]:raise ValueError("Different snapshot")
        s=vc.be.predict(rows,prev)[mask]
        t=prev["threshold"]
        old=vc.report(y,s,t)
        print(name,old["cm"],"change in pp",np.round(np.quantile(100*(cur-summary(s,t)),[.025,.975],axis=1).T,2))


if __name__=="__main__":
    torch.set_num_threads(4)
    compare(vc.mf.rows(),torch.load(vc.PATH,map_location="cpu",weights_only=True))
