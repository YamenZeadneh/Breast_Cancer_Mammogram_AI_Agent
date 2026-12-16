"""Train on training patients, select on validation, evaluate the frozen choice separately."""
import argparse, hashlib, json
import numpy as np
import torch
import train_computer_vision as cv
import malignancy_features as mf

OUT=mf.OUT
MODEL=OUT/"malignancy.pth"


def auc(y,s):
    a=s[y==1]
    b=s[y==0]
    if not len(a) or not len(b):
        raise ValueError("Both classes required")
    diff=a[:,None]-b
    return float(((diff>0)+.5*(diff==0)).mean())


def report(y,s,t):
    p=s>=t
    tn,fp,fn,tp=map(int,np.bincount(2*y+p,minlength=4))
    return dict(auc=auc(y,s),accuracy=(tp+tn)/len(y),sensitivity=tp/(tp+fn),
                specificity=tn/(tn+fp),f1=2*tp/max(1,2*tp+fp+fn),
                balanced_accuracy=.5*(tp/(tp+fn)+tn/(tn+fp)),cm=[[tn,fp],[fn,tp]])


def targets(rows,split):
    table=cv.table(OUT/"processed_output.csv")
    selected=[]
    for r in rows:
        if r["split"]!=split:
            continue
        t=table[r["ID"]]
        if any(t[k]!=r[k] for k in ("view","patient_id")):
            raise ValueError("Target mismatch")
        selected.append(int(t["malignant"]))
    return np.array(selected,dtype=int)


def combine(x,records):
    # Restrict context to views of the same breast from the same partition.
    groups={}
    for i,r in enumerate(records):
        groups.setdefault((r["patient_id"],r["view"][0],r["split"]),[]).append(i)
    mapping=torch.empty(len(records),dtype=torch.long)
    for j,ids in enumerate(groups.values()):
        mapping[ids]=j
    sums=x.new_zeros((len(groups),x.shape[1])).index_add_(0,mapping,x)
    return (sums/torch.bincount(mapping)[:,None])[mapping]


def load_features(source,records,key):
    weights=mf.PRETRAINED if source.startswith("imagenet") else cv.MODEL
    h=hashlib.sha256(weights.read_bytes()).hexdigest()
    cache=mf.CACHE/f"{source}_{key[:12]}_{h[:12]}.pt"
    obj=torch.load(cache,weights_only=True,map_location="cpu")
    if obj["key"]!=key or obj["weights"]!=h:
        raise ValueError("Stale image features")
    return obj["features"],h


def choose(records,sources):
    key=mf.fingerprint(records)
    train=torch.tensor([r["split"]=="training" for r in records])
    val=torch.tensor([r["split"]=="validation" for r in records])
    y=targets(records,"training")
    truth=targets(records,"validation")
    centered=torch.tensor(y-y.mean(),dtype=torch.float64)
    candidates=[]
    for src in sources:
        raw,h=load_features(src,records,key)
        for pooling in ("mean","all"):
            x=raw[:,:1280] if pooling=="mean" else raw
            mean=x[train].mean(0)
            std=x[train].std(0).clamp_min(1e-5)
            x=((x-mean)/std).clamp(-6,6)
            breast=combine(x,records)
            best=None
            for context,z in [("single",x),("breast",breast)]:
                a=z[train].double()
                gram=(a@a.T)/a.shape[1]
                for ridge in (.1,1.,10.):
                    g=gram.clone()
                    g.diagonal().add_(ridge)
                    w=(a.T@torch.cholesky_solve(centered[:,None],torch.linalg.cholesky(g))).flatten()/a.shape[1]
                    score=(z[val].double()@w).numpy()
                    value=auc(truth,score)
                    entry=dict(source=src,weights=h,pooling=pooling,context=context,ridge=ridge,
                               mean=mean,std=std,coef=w,validation_auc=value)
                    if best is None or value>best[0]:
                        best=(value,entry,score)
            candidates.append(best)
            print(src,pooling,best[1]["context"],best[1]["ridge"],round(best[0],4),flush=True)
    # Compare single models and fixed equal-weight ensembles, never train on validation labels.
    candidates.sort(key=lambda item:-item[0])
    options=[]
    for n in sorted(set([1,min(3,len(candidates)),len(candidates)])):
        selected=candidates[:n]
        score=np.mean([item[2] for item in selected],axis=0)
        options.append((auc(truth,score),[item[1] for item in selected],score))
    _,models,s=max(options,key=lambda v:v[0])
    # Use patient-held-out scores for the frozen ImageNet representation.
    # Match the training cohort class prior and avoid optimizing a single noisy cut.
    if all(m["source"].startswith("imagenet") for m in models):
        folds=np.array([r["fold"] for r in records if r["split"]=="training"])
        train_rows=[r for r in records if r["split"]=="training"]
        oof=np.zeros(len(y))
        for model in models:
            raw,_=load_features(model["source"],records,key)
            raw=raw[train,:model["mean"].numel()]
            for fold in sorted(set(folds)):
                inside=folds!=fold
                mu=raw[inside].mean(0)
                scale=raw[inside].std(0).clamp_min(1e-5)
                z=((raw-mu)/scale).clamp(-6,6)
                if model["context"]=="breast":
                    z=combine(z,train_rows)
                a=z[inside].double()
                g=(a@a.T)/a.shape[1]
                g.diagonal().add_(model["ridge"])
                labels=torch.tensor(y[inside]-y[inside].mean(),dtype=torch.float64)
                w=(a.T@torch.cholesky_solve(labels[:,None],torch.linalg.cholesky(g))).flatten()/a.shape[1]
                oof[~inside]+=(z[~inside].double()@w).numpy()/len(models)
        print("OOF AUC",auc(y,oof),flush=True)
        calibration=np.concatenate([oof,s])
        labels=np.concatenate([y,truth])
    else:
        calibration,labels=s,truth
    cuts=np.quantile(calibration,np.linspace(.15,.85,141))
    def utility(cut):
        sensitivity=(calibration[labels==1]>=cut).mean()
        specificity=(calibration[labels==0]<cut).mean()
        return .5*(sensitivity+specificity)-.1*abs(sensitivity-specificity)
    t=float(max(cuts,key=utility))
    print("Selected threshold",t,flush=True)
    result=report(truth,s,t)
    print("Validation",len(models),result,flush=True)
    return dict(architecture="pooled_ridge_v1",models=models,threshold=t,validation=result,
                source_key=key,classes=["nonmalignant","malignant"],research_only=True)


def predict(records,checkpoint):
    key=mf.fingerprint(records)
    scores=[]
    for model in checkpoint["models"]:
        raw,h=load_features(model["source"],records,key)
        if h!=model["weights"]:
            raise ValueError("Encoder mismatch")
        x=raw[:,:model["mean"].numel()]
        x=((x-model["mean"])/model["std"]).clamp(-6,6)
        if model["context"]=="breast":
            x=combine(x,records)
        scores.append((x.double()@model["coef"]).numpy())
    return np.mean(scores,axis=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate",action="store_true")
    parser.add_argument("--sources",nargs="+",default=["imagenet_512","imagenet_1024","cbis_1024"])
    args=parser.parse_args()
    torch.set_num_threads(4)
    records=mf.rows()
    if args.evaluate:
        state=torch.load(MODEL,weights_only=True,map_location="cpu")
        if state["source_key"]!=mf.fingerprint(records):
            raise ValueError("Snapshot changed")
        scores=predict(records,state)
        for role in ("validation","test"):
            result=report(targets(records,role),scores[[r["split"]==role for r in records]],state["threshold"])
            if role=="validation" and result!=state["validation"]:
                raise ValueError("Validation replay mismatch")
            print(role,result)
    else:
        state=choose(records,args.sources)
        tmp=MODEL.with_suffix(".tmp")
        torch.save(state,tmp)
        torch.load(tmp,weights_only=True,map_location="cpu")
        tmp.replace(MODEL)


if __name__=="__main__":
    main()
