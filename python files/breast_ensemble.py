"""Multiview image-only ensemble. All fitted transformations use training patients."""
import argparse
import terminal_ui as ui
import numpy as np
import torch
from torch.nn.functional import normalize
from train_malignancy import mf,targets,auc,report,combine,load_features,OUT

PATH=OUT/"breast_ensemble.pth"
SOURCES=["imagenet_1024","imagenetFlip_1024","imagenetCrop_768","imagenetCropFlip_768"]


def transform(x,rows,kind,mu,std):
    x=((x-mu)/std).clamp(-5,5)
    if kind=="normalized":
        x=normalize(x)
    x=combine(x,rows)
    if kind=="normalized":
        x=normalize(x)*x.shape[1]**.5
    return x


def fit_one(x,rows,kind,train,y):
    a=x[train]
    mu=a.mean(0)
    std=a.std(0).clamp_min(1e-5)
    z=transform(x,rows,kind,mu,std)
    a=z[train]
    g=(a@a.T)/a.shape[1]
    g.diagonal().add_(1.)
    centered=torch.tensor(y-y.mean(),dtype=a.dtype)
    w=(a.T@torch.cholesky_solve(centered[:,None],torch.linalg.cholesky(g))).flatten()/a.shape[1]
    return (z@w).numpy(),dict(mean=mu,std=std,coef=w,kind=kind)


def utility(y,s,cut):
    se=(s[y==1]>=cut).mean()
    sp=(s[y==0]<cut).mean()
    return .5*(se+sp)-.1*abs(se-sp)


def fit(rows,sources):
    key=mf.fingerprint(rows)
    ix=np.array([r["split"]=="training" for r in rows])
    valid=np.array([r["split"]=="validation" for r in rows])
    dev=[r for r in rows if r["split"]=="training"]
    folds=np.array([r["fold"] for r in dev])
    truth=targets(rows,"training")
    val=targets(rows,"validation")
    scores=[]
    states=[]
    summary=ui.table("Representation selection","Encoder input","Pooling","OOF AUC","Val AUC")
    for source in sources:
        x,h=load_features(source,rows,key)
        for kind in ("standard","normalized"):
            held=np.zeros(len(dev))
            for fold in sorted(set(folds)):
                inside=folds!=fold
                pred,_=fit_one(x[ix],dev,kind,inside,truth[inside])
                held[~inside]=pred[~inside]
            pred,state=fit_one(x,rows,kind,ix,truth)
            state.update(source=source,weights=h)
            scores.append(np.r_[held,pred[valid]])
            states.append(state)
            summary.add_row(source,kind,f"{auc(truth,held):.3f}",f"{auc(val,pred[valid]):.3f}")
    ui.console.print(summary)
    labels=np.r_[truth,val]
    scores=np.array(scores)
    # Equal weighting across flips. Decide on the representation with development data.
    choices={"all":list(range(len(states))),"padded":[0,1,2,3],
             "standard":list(range(0,len(states),2)),"normalized":list(range(1,len(states),2))}
    def rank(ids):
        s=scores[ids].mean(0)
        return .7*auc(truth,s[:len(truth)])+.3*auc(val,s[len(truth):])
    choice=max(choices,key=lambda k:rank(choices[k]))
    selected=choices[choice]
    s=scores[selected].mean(0)
    cuts=np.quantile(s,np.linspace(.15,.85,141))
    t=float(max(cuts,key=lambda cut:utility(labels,s,cut)))
    va=report(val,s[len(truth):],t)
    oof=report(truth,s[:len(truth)],t)
    ui.console.print(f"[cyan]Selected[/]  {choice}   |   {len(selected)} models   |   threshold {t:.5f}",highlight=False)
    return dict(architecture="multiview_ridge_v2",models=[states[i] for i in selected],
                validation=va,oof=oof,threshold=t,source_key=key,research_only=True)


def predict(rows,state):
    key=mf.fingerprint(rows)
    parts=[]
    for m in state["models"]:
        x,h=load_features(m["source"],rows,key)
        if h!=m["weights"]:
            raise ValueError("Encoder mismatch")
        z=transform(x,rows,m["kind"],m["mean"],m["std"])
        parts.append((z@m["coef"]).double().numpy())
    return np.mean(parts,axis=0)


def train(cpu=False):
    mf.extract(required=SOURCES,cpu=cpu)
    torch.set_num_threads(4)
    state=fit(mf.rows(),SOURCES)
    tmp=PATH.with_suffix(".tmp")
    torch.save(state,tmp)
    torch.load(tmp,weights_only=True,map_location="cpu")
    tmp.replace(PATH)


def evaluate():
    torch.set_num_threads(4)
    rows=mf.rows()
    state=torch.load(PATH,weights_only=True,map_location="cpu")
    if state["source_key"]!=mf.fingerprint(rows):
        raise ValueError("Snapshot changed")
    scores=predict(rows,state)
    results={}
    for split in ("validation","test"):
        mask=np.array([r["split"]==split for r in rows])
        metrics=report(targets(rows,split),scores[mask],state["threshold"])
        if split=="validation" and metrics!=state["validation"]:
            if metrics["cm"]!=state["validation"]["cm"] or abs(metrics["auc"]-state["validation"]["auc"])>0.001:
                raise ValueError(f"Validation mismatch. Expected {state['validation']}, got {metrics}")
            print("Small ranking difference from saved validation scores. Check device precision.")
        results[split.title()]=metrics
    ui.metrics(results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate",action="store_true")
    parser.add_argument("--cpu",action="store_true")
    args=parser.parse_args()
    if args.evaluate:
        checkpoint=torch.load(PATH,weights_only=True,map_location="cpu")
        mf.extract(required=[m["source"] for m in checkpoint["models"]],cpu=args.cpu)
        evaluate()
    else:
        train(args.cpu)
