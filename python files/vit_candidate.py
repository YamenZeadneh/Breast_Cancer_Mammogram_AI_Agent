"""Patient-grouped tuning with balanced sensitivity and accuracy constraints."""
import hashlib,sys
import numpy as np
import torch
import vit_features as vit
import breast_ensemble as be
import malignancy_features as mf
from train_malignancy import targets,report,auc,load_features

PATH=mf.OUT/"hybrid.pth"


def data(rows,name):
    key=mf.fingerprint(rows)
    if name.startswith("vit"):
        obj=torch.load(mf.CACHE/f"{name}_{key[:12]}.pt",weights_only=True,map_location="cpu")
        if obj["key"]!=key or obj["weights"]!=hashlib.sha256(vit.WEIGHT.read_bytes()).hexdigest():
            raise ValueError("Feature mismatch")
        return obj["features"]
    return load_features(name,rows,key)[0]


def fit(rows,names):
    order=[i for role in ("training","validation") for i,r in enumerate(rows) if r["split"]==role]
    records=[rows[i] for i in order]
    y=np.r_[targets(rows,"training"),targets(rows,"validation")]
    folds=np.array([int(r["fold"]) if r["fold"] else int(hashlib.sha256(r["patient_id"].encode()).hexdigest(),16)%5 for r in records])
    oof=[]
    models=[]
    for name in names:
        x=data(rows,name)[order]
        for part in (["all","pool","cls"] if name.startswith("vit") else ["all"]):
            a=select(x,part)
            held=np.zeros(len(y))
            for k in range(6):
                inside=folds!=k
                pred,m=be.fit_one(a,records,"normalized",inside,y[inside])
                held[~inside]=pred[~inside]
            print(name,part,round(auc(y,held),4),flush=True)
            models.append(dict(m,source=name,part=part))
            oof.append(held)
    z=np.stack(oof,1)
    def stack(ix):
        coeff=np.linalg.solve(z[ix].T@z[ix]+np.eye(len(oof))*len(y)*.01,z[ix].T@(y[ix]-y[ix].mean()))
        return np.maximum(coeff,0)
    scores=np.zeros(len(y))
    for k in range(5):
        scores[folds==k]=z[folds==k]@stack(folds!=k)
    weights=stack(folds!=5)
    print("weights",weights)
    for m,w in zip(models,weights):
        m["coef"]*=float(w)
    cuts=np.quantile(scores,np.linspace(.25,.65,161))
    def utility(t):
        p=scores>=t
        return min((p==y).mean(),p[y==1].mean())+.1*(p==y).mean()
    cut=float(max(cuts,key=utility))
    metrics=report(y,scores,cut)
    print("OOF",metrics,cut)
    return dict(architecture="hybrid_v1",vit_sha256=hashlib.sha256(vit.WEIGHT.read_bytes()).hexdigest(),efficientnet_sha256=hashlib.sha256(mf.PRETRAINED.read_bytes()).hexdigest(),models=models,threshold=cut,oof=metrics,source_key=mf.fingerprint(rows),research_only=True)


def select(x,part):
    if part=="all":return x
    z=x.reshape(len(x),3,4,384)
    return (z[:,:,0] if part=="cls" else z[:,:,1:]).flatten(1)


def score(rows,state,raw):
    return sum(be.transform(select(raw[m["source"]],m["part"]),rows,"normalized",m["mean"],m["std"])@m["coef"] for m in state["models"]).numpy()


def predict(rows,state):
    if mf.fingerprint(rows)!=state["source_key"]:raise ValueError("Snapshot mismatch")
    return score(rows,state,{k:data(rows,k) for k in {m["source"] for m in state["models"]}})


if __name__=="__main__":
    torch.set_num_threads(4)
    rows=mf.rows()
    if "--evaluate" in sys.argv:
        state=torch.load(PATH,map_location="cpu",weights_only=True)
        s=predict(rows,state)[[r["split"]=="test" for r in rows]]
        print(report(targets(rows,"test"),s,state["threshold"]))
    else:
        mf.extract(required=be.SOURCES)
        vit.extract(False)
        vit.extract(True)
        state=fit(rows,be.SOURCES+["vit_0","vit_1"])
        tmp=PATH.with_suffix(".tmp")
        torch.save(state,tmp)
        torch.load(tmp,map_location="cpu",weights_only=True)
        tmp.replace(PATH)
