"""Lock one candidate by demanding positive OOF gains on both metrics per source."""
import sys,copy
import numpy as np
import torch
from merged_data import Dataset,OUT,vc,CACHE
from select_merged import scores_by_threshold
from train_malignancy import report

def load(path):
    return torch.load(path,weights_only=True,map_location="cpu")

def original(state,ds):
    if ds.key!=state["merged_key"]:raise ValueError("Snapshot mismatch")
    site=ds.sites[ds.dev]
    a=np.load(CACHE/"adapt_dev.npy")
    b=np.load(CACHE/"diverse_dev.npy")
    s=np.zeros(len(a))
    for c,(u,v,t) in enumerate(state["fusion"]):
        ix=(site=="CBIS")==bool(c)
        s[ix]=u*a[ix]+v*b[ix]-t
    y=ds.labels()
    for k in ["CBIS","D1","D2"]:
        ix=site==k
        if report(y[ix],s[ix],0)["cm"]!=state["oof"][k]["cm"]:raise ValueError("Stale OOF predictions")
    return s

def fit_local(z,y,f,penalty):
    def train(ix):
        x=z[ix]
        ridge=np.eye(x.shape[1])*len(x)*penalty
        return np.maximum(0,np.linalg.solve(x.T@x+ridge,x.T@(y[ix]-y[ix].mean())))
    s=np.zeros(len(y))
    for k in range(5):s[f==k]=z[f==k]@train(f!=k)
    return s,train(f>=0)

def pick(c,groups,y,ref,f,blocks):
    label="CBIS" if c else "CMMD"
    base=report(y,ref,0.)
    models=sum([b["models"] for b in blocks],[])
    z=np.column_stack([b["z"].numpy() for b in blocks])
    best=None
    for gap in [False,True]:
        for framed in ([False,True] if len(blocks)>1 else [False]):
            use=np.array([(gap or m["part"]!="gap") and (framed or m["source"]!="focus_0") for m in models])
            for reg in [.003,.01,.04]:
                local,coef=fit_local(z[:,use],y,f,reg)
                for mix in [.25,.5,.75,.9]:
                    u=(1-mix)/ref.std()
                    v=mix/local.std()
                    s=ref*u+local*v
                    cuts=np.unique(s)
                    acc,sens,spec=scores_by_threshold(y,s,f>=0,cuts)
                    da=acc-base["accuracy"]
                    dr=sens-base["sensitivity"]
                    objective=np.minimum(da,dr)+.2*(da+dr)
                    if not c:
                        # Avoid sacrificing specificity on D1 for near-positive D2.
                        d1=scores_by_threshold(y,s,groups=="D1",cuts)
                        objective[d1[2]<.53]=-np.inf
                    eligible=(da>0)&(dr>0)&np.isfinite(objective)
                    if eligible.any():objective[~eligible]=-np.inf
                    j=int(np.argmax(objective))
                    rank=(bool(eligible[j]),objective[j])
                    if best is None or rank>best[0]:
                        best=rank,dict(gap=gap,framed=framed,reg=reg,mix=mix),use,coef*v,float(u),float(cuts[j]),s
    rank,config,use,coef,u,t,s=best
    metrics=report(y,s,t)
    print(label,config,"reference",base["cm"],"candidate",metrics["cm"],metrics["accuracy"],metrics["sensitivity"])
    out=copy.deepcopy([m for m,b in zip(models,use) if b])
    for m,w in zip(out,coef):m["coef"]*=float(w)
    return rank[0],dict(models=out,scale=u,cut=t,config=config,dev=metrics)

def run(focus,freeze):
    ds=Dataset()
    state=load(OUT/"merged_fused_candidate.pth")
    ref=original(state,ds)
    y=ds.labels()
    site=ds.sites[ds.dev]
    blocks=[load(CACHE/"local_heads.pt")]
    if focus:blocks.append(load(CACHE/"local_frame.pt"))
    if any(b["key"]!=ds.key for b in blocks):raise ValueError("Stale local cache")
    branches=[]
    passed=True
    for c in range(2):
        ix=(site=="CBIS")==bool(c)
        trials=[]
        for lam in ([1.,.2,4.] if "--multi" in sys.argv else [1.]):
            head=blocks[0] if lam==1 else load(CACHE/f"ridge-{lam}.pt")
            if head["key"]!=ds.key:raise ValueError("Stale ridge weights")
            subset=[head["branches"][c]]+[b["branches"][c] for b in blocks[1:]]
            ok,branch=pick(c,site[ix],y[ix],ref[ix],ds.folds[ds.dev][ix],subset)
            branch["config"]["lambda"]=lam
            baseline=report(y[ix],ref[ix],0)
            gains=[branch["dev"][k]-baseline[k] for k in ("accuracy","sensitivity")]
            trials.append((ok,min(gains)+.2*sum(gains),branch))
        ok,_,branch=max(trials,key=lambda t:t[:2])
        print("Chosen",branch["config"])
        passed=passed and ok
        branches.append(branch)
    if not passed:
        raise SystemExit("Rejected on development folds. No checkpoint written.")
    if freeze:
        state["local"]=branches
        state["parent_oof"]=state.pop("oof")
        p=OUT/"source_candidate.pth"
        tmp=p.with_suffix(".tmp")
        torch.save(state,tmp)
        tmp.replace(p)
        print("Saved",p.name)
if __name__=="__main__":
    torch.set_num_threads(3)
    run("--focus" in sys.argv,"--freeze" in sys.argv)
