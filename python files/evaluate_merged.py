"""Evaluate frozen models on the same held-out patient groups, using feature caches."""
import torch,numpy as np,json
from merged_data import Dataset,vc,ROOT,OUT
from train_malignancy import report
import terminal_ui as ui

def load(path):
    return torch.load(path,weights_only=True,map_location="cpu")

def bootstrap(patient,y,first,second):
    # Paired 95% intervals on changes in image-level metrics.
    _,index=np.unique(patient,return_inverse=True)
    rng=np.random.default_rng(428)
    n=index.max()+1
    sample=rng.integers(n,size=(5000,n))
    diff=(second==y).astype(float)-(first==y)
    out={}
    for label,weight in [("accuracy",np.ones(len(y))),("sensitivity",y)]:
        num=np.bincount(index,weights=diff*weight)[sample].sum(1)
        den=np.bincount(index,weights=weight)[sample].sum(1)
        out[label]=np.percentile(100*num[den>0]/den[den>0],[2.5,97.5]).tolist()
    return out

def evaluate(compare=False,candidate="merged_fused_candidate"):
    torch.set_num_threads(4)
    ds=Dataset()
    test=[r for r in ds.rows if r["split"]=="test"]
    y=ds.labels(test=True)
    sites=ds.sites[~ds.dev]
    patient=np.array([r["patient_id"] for r in test])
    def infer(state,mask):
        if state.get("merged_key",ds.key)!=ds.key:raise ValueError("Stale merged snapshot")
        rows=[r for r,keep in zip(test,mask) if keep]
        raw={name:ds.get(name)[~ds.dev][mask] for name in vc.sources(state)}
        return vc.score(rows,state,raw),state["threshold"]
    out={}
    decisions={}
    cuts={}
    primary="Transfer" if candidate=="transfer_candidate" else "Enhanced" if candidate=="source_candidate" else "Merged"
    for label,name in [(primary,candidate),("Simple pool","merged_pool_candidate")]:
        state=load(OUT/(name+".pth"))
        out[label],cuts[label]=infer(state,np.ones(len(y),dtype=bool))
        decisions[label]=out[label]>=cuts[label]
        if not compare:break
    if compare:
        # Each domain gets its existing specialist. No re-tuning or score calibration.
        out["Separate"]=np.empty(len(y))
        decisions["Separate"]=np.empty(len(y),dtype=bool)
        for mask,path in [(sites=="CBIS",OUT/"paired_candidate.pth"),(sites!="CBIS",ROOT/"d1.pth")]:
            s,t=infer(load(path),mask)
            out["Separate"][mask]=s
            decisions["Separate"][mask]=s>=t
    results={}
    for name,score in out.items():
        table=ui.table(name+" | held-out images","Subset","N","Acc","Sens","Spec","AUC","TP","FN","FP","TN")
        stats={}
        for k,mask in [("CBIS",sites=="CBIS"),("D1",sites=="D1"),("D2",sites=="D2"),
                       ("CMMD",sites!="CBIS"),("All",np.ones(len(y),dtype=bool))]:
            r=report(y[mask],decisions[name][mask].astype(float),.5)
            r["auc"]=None if name=="Separate" and k=="All" else vc.auc(y[mask],score[mask])
            (tn,fp),(fn,tp)=r["cm"]
            table.add_row(k,str(mask.sum()),*(format(r[v],".2%") for v in ("accuracy","sensitivity","specificity")),
                          "-" if r["auc"] is None else format(r["auc"],".3f"),*map(str,(tp,fn,fp,tn)))
            stats[k]=r
        ui.console.print(table)
        results[name]=stats
    if compare:
        for name in ("Simple pool","Separate"):
            print(primary,"minus",name,bootstrap(patient,y,decisions[name],decisions[primary]))
    return results
if __name__=="__main__":
    evaluate(True)
