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
    if name.startswith(("vit","big","detail")):
        obj=torch.load(mf.CACHE/f"{name}_{key[:12]}.pt",weights_only=True,map_location="cpu")
        if obj["key"]!=key or obj["weights"]!=hashlib.sha256((vit.BIG if name.startswith("big") else vit.WEIGHT).read_bytes()).hexdigest():
            raise ValueError("Feature mismatch")
        return obj["features"]
    return load_features(name,rows,key)[0]


def fit(rows,names,robust=False,baseline=None,blend=False):
    order=[i for role in ("training","validation") for i,r in enumerate(rows) if r["split"]==role]
    records=[rows[i] for i in order]
    y=np.r_[targets(rows,"training"),targets(rows,"validation")]
    folds=np.array([int(r["fold"]) if r["fold"] else int(hashlib.sha256(r["patient_id"].encode()).hexdigest(),16)%5 for r in records])
    oof=[]
    models=[]
    for name in names:
        x=data(rows,name)[order]
        for part in (["all","pool","cls"] if name.startswith(("vit","big","detail")) else ["all"]):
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
    if blend:
        # Equal vote for the reference learner and the enriched learner.
        old=np.array([not m["source"].startswith(("detail","big")) for m in models])
        def reference(ix):
            a=z[ix][:,old]
            return np.maximum(0,np.linalg.solve(a.T@a+np.eye(old.sum())*len(y)*.01,a.T@(y[ix]-y[ix].mean())))
        scores*=.5
        for k in range(5):
            scores[folds==k]+=.5*(z[folds==k][:,old]@reference(folds!=k))
        weights*=.5
        weights[old]+=.5*reference(folds!=5)
    print("weights",weights)
    for m,w in zip(models,weights):
        m["coef"]*=float(w)
    cuts=np.quantile(scores,np.linspace(.25,.65,161))
    def utility(t):
        p=scores>=t
        return min((p==y).mean(),p[y==1].mean())+.1*(p==y).mean()
    cut=float(max(cuts,key=utility))
    if robust:
        # Pick a stable cutoff with at least the baseline's OOF recall.
        held_cuts=[]
        for k in range(5):
            ix=folds!=k
            def objective(t):
                pos=scores[ix]>=t
                acc=(pos==y[ix]).mean()
                sensitivity=pos[y[ix]==1].mean()
                return (sensitivity>=.805,acc-.12*abs(sensitivity-acc))
            held_cuts.append(float(max(cuts,key=objective)))
        cut=float(np.median(held_cuts))
        for k in range(5):
            ix=folds==k
            r=report(y[ix],scores[ix],cut)
            print("Fold",k+1,"accuracy",round(r["accuracy"],4),"sensitivity",round(r["sensitivity"],4))
    if baseline is not None:
        # Only development predictions participate in the joint improvement rule.
        if baseline["source_key"]!=mf.fingerprint(rows):
            raise ValueError("Baseline snapshot differs")
        ref=baseline["oof"]
        def gain(t):
            p=scores>=t
            da=float((p==y).mean())-ref["accuracy"]
            ds=float(p[y==1].mean())-ref["sensitivity"]
            return (da>0 and ds>0, max(da,0)*max(ds,0), min(da,ds))
        cut=float(max(np.unique(scores),key=gain))
        if not gain(cut)[0]:
            raise ValueError("No joint improvement on development folds")
    metrics=report(y,scores,cut)
    print("OOF",metrics,cut)
    return dict(architecture="hybrid_v1",vit_sha256=hashlib.sha256(vit.WEIGHT.read_bytes()).hexdigest(),efficientnet_sha256=hashlib.sha256(mf.PRETRAINED.read_bytes()).hexdigest(),models=models,threshold=cut,oof=metrics,source_key=mf.fingerprint(rows),research_only=True)


def select(x,part):
    if part=="all":return x
    z=x.reshape(len(x),3,4,-1)
    return (z[:,:,0] if part=="cls" else z[:,:,1:]).flatten(1)


def sources(state):
    heads=list(state["models"])
    for branch in state.get("local",[]):heads.extend(branch["models"])
    keys={name for m in heads for name in m["source"].split("+")}
    if "tuned" in state:keys.add("tuned_0")
    if "networks" in state:keys.add("multi_0")
    return keys


def score(rows,state,raw):
    raw=dict(raw)
    for m in state["models"]:
        source=m["source"]
        if source not in raw:
            a,b=source.split("+")
            raw[source]=(raw[a]+raw[b])*.5
    if state.get("architecture")=="combined_adaptive_v1":
        route=state["router"]
        x=(raw["vit_0"]+raw["vit_1"])*.5
        cbis=(be.transform(x,rows,"normalized",route["mean"],route["std"])@route["coef"]).numpy()+route["bias"]>=.5
        result=np.zeros(len(rows))
        for c in (0,1):
            mask=cbis==bool(c)
            if not mask.any():continue
            subset=[r for r,b in zip(rows,mask) if b]
            result[mask]=-state["offsets"][c]
            for m in state["models"]:
                params=m["stats"][c]
                features=select(raw[m["source"]][mask],m["part"])
                values=be.transform(features,subset,"normalized",params["mean"],params["std"])
                result[mask]+=(values@params["coef"]).numpy()
        if "fusion" in state:
            common=score(rows,state["shared"],raw)-state["shared"]["threshold"]
            for c,(u,v,t) in enumerate(state["fusion"]):
                mask=cbis==bool(c)
                result[mask]=u*result[mask]+v*common[mask]-t
        for c,branch in enumerate(state.get("local",[])):
            mask=cbis==bool(c)
            if not mask.any():continue
            from source_heads import representation
            subset=[r for r,b in zip(rows,mask) if b]
            result[mask]=result[mask]*branch["scale"]-branch["cut"]
            if "tuned_coef" in branch:
                from train_malignancy import combine
                outputs=combine(raw["tuned_0"][mask],subset)[:,c::2].numpy()
                result[mask]+=outputs@np.asarray(branch["tuned_coef"])
            if "mil_coef" in branch:
                from train_malignancy import combine
                result[mask]+=branch["mil_coef"]*combine(raw["multi_0"][mask],subset)[:,c].numpy()
            for m in branch["models"]:
                x=representation(raw[m["source"]][mask],subset,m["part"])
                values=be.transform(x,subset,"normalized",m["mean"],m["std"])
                result[mask]+=(values@m["coef"]).numpy()
        return result
    return sum(be.transform(select(raw[m["source"]],m["part"]),rows,"normalized",m["mean"],m["std"])@m["coef"] for m in state["models"]).numpy()


def predict(rows,state):
    if mf.fingerprint(rows)!=state["source_key"]:raise ValueError("Snapshot mismatch")
    return score(rows,state,{k:data(rows,k) for k in sources(state)})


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
