"""Compare frozen multiview representations using patient-held-out development scores."""
import hashlib
import argparse
import numpy as np
import torch
from torch.nn.functional import normalize
import breast_ensemble as be
from train_malignancy import targets, report, auc, load_features
import dense_features as dense
import malignancy_features as mf

DEST=mf.OUT/"multiview_candidate.pth"


def features(source,rows,key):
    if not source.startswith(("dense","conv")):
        return load_features(source,rows,key)
    weight=dense.CONV_WEIGHT if source.startswith("conv") else dense.WEIGHT
    h=hashlib.sha256(weight.read_bytes()).hexdigest()
    obj=torch.load(mf.CACHE/f"{source}_{key[:12]}_{h[:12]}.pt",map_location="cpu",weights_only=True)
    if obj["weights"]!=h or obj["key"]!=key:
        raise ValueError("Feature provenance mismatch")
    return obj["features"],h


def representation(x,rows,stats):
    a=((x-stats["mean"])/stats["std"]).clamp(-5,5)
    return normalize(be.combine(normalize(a),rows))


def fit(rows,sources,stack=False):
    key=mf.fingerprint(rows)
    order=[i for role in ("training","validation") for i,r in enumerate(rows) if r["split"]==role]
    dev=[rows[i] for i in order]
    train_y=targets(rows,"training")
    val_y=targets(rows,"validation")
    y=np.r_[train_y,val_y]
    n=len(train_y)
    folds=np.array([int(r["fold"]) if r["split"]=="training" else 5 for r in dev])
    raw={}
    hashes={}
    for name in sources:
        x,h=features(name,rows,key)
        raw[name]=x[order]
        hashes[name]=h
    groups={g:[k for k in sources if k.startswith(g)] for g in ("dense","conv")}
    scores={}
    fitted={}
    for fold in range(6):
        held=folds==fold
        inside=(folds!=fold)&(folds<5)
        centered=torch.tensor(y[inside]-y[inside].mean(),dtype=torch.float32)
        grams,stats,encoded={},{},{}
        for name,x in raw.items():
            if name in be.SOURCES:
                continue
            stats[name]=dict(mean=x[inside].mean(0),std=x[inside].std(0).clamp_min(1e-5),weights=hashes[name])
            z=representation(x,dev,stats[name])
            encoded[name]=z
            grams[name]=z@z[inside].T
        for group,names in groups.items():
            g=sum(grams[name] for name in names)/len(names)
            for penalty in (1.,5.):
                k=f"{group}-{penalty}"
                matrix=g[inside].clone()
                matrix.diagonal().add_(penalty)
                alpha=torch.cholesky_solve(centered[:,None],torch.linalg.cholesky(matrix)).flatten()
                s=g[held]@alpha
                scores.setdefault(k,np.zeros(len(dev)))[held]=s.numpy()
                if fold==5:
                    fitted[k]={name:dict(stats[name],coef=(encoded[name][inside].T@alpha)/len(names)) for name in names}
        be.ui.console.print(f"[cyan]Fit[/]  {fold+1}/6",highlight=False)
    # Refit the four EfficientNet heads separately on each training partition.
    def independent():
        held=np.zeros(len(dev))
        models=[]
        for source in be.SOURCES:
            for fold in range(6):
                inside=(folds!=fold)&(folds<5)
                s,m=be.fit_one(raw[source],dev,"normalized",inside,y[inside])
                held[folds==fold]+=s[folds==fold]/len(be.SOURCES)
                if fold==5:
                    models.append(dict(m,source=source,weights=hashes[source]))
        return held,models
    base,base_models=independent()
    def summary(s):
        return auc(train_y,s[:n]),auc(val_y,s[n:])
    table=be.ui.table("Development only","Backbone","OOF AUC","Val AUC")
    def show(name,values):
        table.add_row(name,*[f"{v:.3f}" for v in summary(values)])
    show("EfficientNet",base)
    # Normalize scores by variability in training folds, then average backbones.
    models={}
    def scale_of(pred):
        return 1/max(1e-6,float(np.std(pred[:n])))
    base_scale=scale_of(base)
    winner=base*base_scale/3
    components=[base*base_scale]
    for m in base_models:
        m["coef"]*=base_scale
    for group in ("dense","conv"):
        pred=np.zeros(len(y))
        for penalty in (1.,5.):
            k=f"{group}-{penalty}"
            scale=scale_of(scores[k])
            pred+=scores[k]*scale/2
            for name,m in fitted[k].items():
                if name not in models:
                    models[name]=dict(m,coef=torch.zeros_like(m["coef"]))
                models[name]["coef"]+=m["coef"]*(scale/4)
        winner+=pred/3
        components.append(pred)
        show(group,pred)
    show("Ensemble",winner)
    additional={}
    if stack:
        import spatial_head as sh
        spatial=torch.load(sh.DEST,map_location="cpu",weights_only=True)
        if spatial["source_key"]!=key:
            raise ValueError("Spatial features changed")
        subset=[i for i,r in enumerate(rows) if r["split"]!="test"]
        index={i:k for k,i in enumerate(subset)}
        local=spatial["dev_scores"].numpy()[[index[j] for j in order]]
        show("Spatial",local)
        components.append(local)
        matrix=np.stack(components,axis=1)
        center=matrix[:n].mean(0)
        spread=matrix[:n].std(0).clip(min=1e-6)
        standard=(matrix-center)/spread
        a=standard[:n]
        coef=np.linalg.solve(a.T@a+np.eye(4)*(.05*n),a.T@(train_y-train_y.mean()))
        winner=standard@coef
        additional=dict(stack_coef=torch.tensor(coef/spread),
                        stack_offset=float(-center@(coef/spread)),spatial=spatial["models"][0])
        show("Stacked",winner)
    be.ui.console.print(table)
    # Drop one training fold at a time, then take the median operating point.
    thresholds=[]
    for k in range(5):
        ix=(folds<5)&(folds!=k)
        cuts=np.quantile(winner[ix],np.linspace(.15,.85,141))
        thresholds.append(max(cuts,key=lambda t:be.utility(y[ix],winner[ix],t)))
    cut=float(np.median(thresholds))
    oof=report(train_y,winner[:n],cut)
    val=report(val_y,winner[n:],cut)
    return dict(architecture="joint_ridge",base_fraction=1/3,base_models=base_models,
                models=models,threshold=cut,source_key=key,validation=val,oof=oof,research_only=True,**additional)


def scores(state,rows,raw):
    joint=sum(representation(raw[k],rows,m)@m["coef"] for k,m in state["models"].items())
    ratio=state["base_fraction"]
    if not ratio:
        return joint.numpy()
    base=torch.stack([be.transform(raw[m["source"]],rows,m["kind"],m["mean"],m["std"])@m["coef"]
                      for m in state["base_models"]]).mean(0)
    if "stack_coef" in state:
        parts=[base]
        for group in ("dense","conv"):
            parts.append(2*sum(representation(raw[k],rows,m)@m["coef"]
                               for k,m in state["models"].items() if k.startswith(group)))
        parts.append(raw["local_scores"])
        return (torch.stack(parts,1).double()@state["stack_coef"]+state["stack_offset"]).numpy()
    return ((1-ratio)*joint+ratio*base).numpy()


def predict(rows,state):
    key=mf.fingerprint(rows)
    if state["source_key"]!=key:
        raise ValueError("Changed image snapshot")
    raw={}
    models={m["source"]:m for m in state["base_models"]}
    models.update(state["models"])
    for k,m in models.items():
        x,h=features(k,rows,key)
        if h!=m["weights"]:
            raise ValueError("Unexpected encoder weights")
        raw[k]=x
    if "stack_coef" in state:
        import spatial_head as sh
        device="cuda" if torch.cuda.is_available() else "cpu"
        x=sh.load_grid(rows,device)
        raw["local_scores"]=local_scores(state,rows,x)
    return scores(state,rows,raw)


def local_scores(state,rows,x):
    import spatial_head as sh
    model=sh.LocalHead().to(x.device)
    part=state["spatial"]
    model.load_state_dict(part["weights"])
    logits=sh.infer(model,x,part["mean"].to(x.device),part["std"].to(x.device))
    return be.combine(logits.cpu()[:,None],rows).flatten()


def evaluate(state,include_test=False):
    rows=mf.rows()
    s=predict(rows,state)
    metrics={}
    for role in (["validation","test"] if include_test else ["validation"]):
        mask=np.array([r["split"]==role for r in rows])
        result=report(targets(rows,role),s[mask],state["threshold"])
        if role=="validation" and result["cm"]!=state["validation"]["cm"]:
            raise ValueError("Validation replay mismatch")
        metrics[role.title()]=result
    be.ui.metrics(metrics)
    return metrics


SOURCES=be.SOURCES+["dense1024","denseFlip1024","conv768","convFlip768"]


def train(cpu=False,stack=False):
    mf.extract(required=be.SOURCES,cpu=cpu)
    for flip in [False,True]:
        dense.extract(cpu=cpu,flip=flip)
        dense.extract(cpu=cpu,flip=flip,conv=True)
    torch.set_num_threads(4)
    state=fit(mf.rows(),SOURCES,stack=stack)
    destination=mf.OUT/"stacked_candidate.pth" if stack else DEST
    tmp=destination.with_suffix(".tmp")
    torch.save(state,tmp)
    evaluate(torch.load(tmp,weights_only=True,map_location="cpu"))
    tmp.replace(destination)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--evaluate",action="store_true")
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--stack",action="store_true")
    args=p.parse_args()
    if args.evaluate:
        torch.set_num_threads(4)
        path=mf.OUT/"stacked_candidate.pth" if args.stack else DEST
        evaluate(torch.load(path,map_location="cpu",weights_only=True),True)
    else:
        train(args.cpu,args.stack)
