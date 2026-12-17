"""Fit CMMD D1 heads on development patients. Compare on untouched D1 patients."""
from cmmd_features import ROOT,cohort
import numpy as np
import torch,hashlib
import vit_candidate as vc
from train_malignancy import report

def read():
    rows=cohort()
    data={}
    for start in range(0,len(rows),120):
        b=torch.load(ROOT/f"hybrid-{start}.pt",map_location="cpu",weights_only=True)
        if b["rows"]!=rows[start:start+120]:raise ValueError("CMMD snapshot mismatch")
        for k,v in b["data"].items():data.setdefault(k,[]).append(v)
    return rows,{k:torch.cat(v) for k,v in data.items()}

def fit(rows,data):
    dev=np.array([r["split"]=="dev" for r in rows])
    records=[r for r in rows if r["split"]=="dev"]
    y=np.array([r["malignant"] for r in records])
    folds=np.array([int(hashlib.sha256(("fold-"+r["patient_id"]).encode()).hexdigest(),16)%5 for r in records])
    base=torch.load(vc.PATH,map_location="cpu",weights_only=True)
    base_scores=vc.score(records,base,{k:v[dev] for k,v in data.items()})
    print("Dev reference",report(y,base_scores,base["threshold"]))
    models=[]
    scores=[]
    for m in base["models"]:
        source=m["source"]
        a=vc.select(data[source][dev],m["part"])
        held=np.zeros(len(y))
        for k in range(6):
            inside=folds!=k
            p,state=vc.be.fit_one(a,records,"normalized",inside,y[inside])
            held[~inside]=p[~inside]
        models.append(dict(state,source=source,part=m["part"]))
        scores.append(held)
    # Fixed head mean avoids selecting stacking weights from this small cohort.
    oof=np.mean(scores,axis=0)
    def utility(t):
        pos=oof>=t
        acc=(pos==y).mean()
        sens=pos[y==1].mean()
        spec=(~pos[y==0]).mean()
        return (spec>=.55,min(acc,sens)+.15*acc+.05*sens)
    cut=float(max(np.unique(oof),key=utility))
    for m in models:m["coef"]/=len(models)
    print("Dev OOF",report(y,oof,cut))
    state=dict(architecture="cmmd_d1_v1",models=models,threshold=cut,vit_sha256=base["vit_sha256"],
        efficientnet_sha256=base["efficientnet_sha256"],research_only=True,development_patients=sorted(set(r["patient_id"] for r in records)))
    tmp=ROOT/"d1.tmp"
    torch.save(state,tmp)
    tmp.replace(ROOT/"d1.pth")

def evaluate(rows,data):
    ix=np.array([r["split"]=="test" for r in rows])
    test=[r for r in rows if r["split"]=="test"]
    patients=set(r["patient_id"] for r in test)
    spec=torch.load(ROOT/"d1.pth",map_location="cpu",weights_only=True)
    if patients.intersection(spec["development_patients"]):raise ValueError("CMMD patient leak")
    y=np.array([r["malignant"] for r in test])
    print("Test patients",len(patients),"breasts",len(y)//2)
    for label,state in [("CBIS hybrid",torch.load(vc.PATH,map_location="cpu",weights_only=True)),("CMMD D1",spec)]:
        s=vc.score(test,state,{k:v[ix] for k,v in data.items()})
        print(label,report(y,s,state["threshold"]))

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(4)
    rows,data=read()
    if not args.evaluate:fit(rows,data)
    evaluate(rows,data)
