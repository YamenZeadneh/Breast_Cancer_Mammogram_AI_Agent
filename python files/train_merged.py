"""Shared linear heads across CBIS + CMMD. No source information at prediction."""
import numpy as np
import torch,json,sys
from merged_data import Dataset,CACHE,OUT,PAIRS,EXTRA,vc
from train_malignancy import report

def heads(ds,pairs,naive=False,penalty=1.):
    dev=ds.dev
    rows=[r for r in ds.rows if r["split"]=="dev"]
    y=ds.labels()
    folds=ds.folds[dev]
    sites=ds.sites[dev]
    # Same-side pooling makes rows in one breast identical. Collapse repeated rows
    # for the dual solve, preserving each row's original training weight.
    group={}
    idx=[]
    for r in rows:
        idx.append(group.setdefault((r["patient_id"],r["view"][0]),len(group)))
    reps=np.unique(idx,return_index=True)[1]
    idx=np.array(idx)
    predictions=[]
    models=[]
    for left,right in pairs:
        x=ds.get(left)[dev]
        if right:x=(x+ds.get(right)[dev])*.5
        for part in (["all","cls","pool"] if left.startswith(("vit","big","detail")) else ["all"]):
            a=vc.select(x,part)
            held=np.zeros(len(y))
            for k in range(6):
                inside=folds!=k
                mu=a[inside].mean(0)
                std=a[inside].std(0).clamp_min(1e-5)
                z=vc.be.transform(a,rows,"normalized",mu,std)[reps]
                # Cap D2 influence and remove the source-specific label mean.
                weight=inside.astype(float)
                centered=y-y[inside].mean()
                if not naive:
                    weight[sites=="D2"]*=.25
                    for site in ("CBIS","D1","D2"):
                        ix=sites==site
                        centered[ix]=y[ix]-y[ix&inside].mean()
                count=np.bincount(idx,weights=weight)
                used=count>0
                scale=torch.tensor(np.sqrt(count[used]),dtype=z.dtype)
                rhs=torch.tensor(np.bincount(idx,weights=weight*centered)[used],dtype=z.dtype)/scale
                b=z[used]*scale[:,None]
                g=(b@b.T)/b.shape[1]
                g.diagonal().add_(penalty)
                coef=(b.T@torch.cholesky_solve(rhs[:,None],torch.linalg.cholesky(g))).flatten()/b.shape[1]
                held[~inside]=(z@coef).numpy()[idx[~inside]]
            predictions.append(held)
            models.append(dict(mean=mu,std=std,coef=coef,part=part,source=left+"+"+right if right else left))
            print("head",left,part,flush=True)
    return np.stack(predictions,1),models

def metrics(y,s,site,t):
    out={}
    for k in ("CBIS","D1","D2","all"):
        ix=site==k if k!="all" else np.ones(len(y),dtype=bool)
        out[k]=report(y[ix],s[ix],t)
    return out

def stack(z,y,folds,site,lam):
    def learn(ix):
        w=np.where(site[ix]=="D2",.25,1.)
        x=z[ix]
        centered=y[ix].astype(float)
        for k in ("CBIS","D1","D2"):
            sl=site[ix]==k
            centered[sl]-=centered[sl].mean()
        weights=np.linalg.solve(x.T@(x*w[:,None])+np.eye(z.shape[1])*w.sum()*lam,x.T@(centered*w))
        return np.maximum(0,weights)
    s=np.zeros(len(y))
    for k in range(5):s[folds==k]=z[folds==k]@learn(folds!=k)
    return s,learn(folds>=0)

def select(ds,z,naive):
    site=ds.sites[ds.dev]
    folds=ds.folds[ds.dev]
    y=ds.labels()
    best=None
    for lam in ([None] if naive else [.002,.01,.04,None]):
        if lam is None:s,w=z.mean(1),np.ones(z.shape[1])/z.shape[1]
        else:s,w=stack(z,y,folds,site,lam)
        cuts=np.unique(s)
        parts=[]
        for name in ("CBIS","D1","all"):
            ix=(site==name) if name!="all" else np.ones(len(y),dtype=bool)
            neg=np.sort(s[ix&(y==0)])
            pos=np.sort(s[ix&(y==1)])
            tn=np.searchsorted(neg,cuts)
            tp=len(pos)-np.searchsorted(pos,cuts)
            parts.append(((tp+tn)/ix.sum(),tp/len(pos),tn/len(neg)))
        a,b,c=parts
        # Same threshold objective for both strategies, with equal influence for
        # the mixed-label cohorts and a specificity floor on development data.
        acc=(a[0]+b[0])/2
        sens=(a[1]+b[1])/2
        utility=.5*acc+.25*sens+.25*c[0]-.35*np.abs(sens-acc-.06)
        utility[(a[2]<.58)|(b[2]<.55)]=-np.inf
        j=int(utility.argmax())
        if best is None or utility[j]>best[0]:best=(utility[j],float(cuts[j]),w,s,lam)
    if not np.isfinite(best[0]):raise ValueError("No valid operating point")
    _,cut,w,s,lam=best
    return cut,w,metrics(y,s,site,cut),lam

def train(ds,mode):
    naive=mode=="pool"
    if mode=="full":
        prev=torch.load(CACHE/"joint_heads.pt",map_location="cpu",weights_only=True)
        if prev["key"]!=ds.key:raise ValueError("snapshot mismatch")
        extra,more=heads(ds,EXTRA)
        z=np.column_stack([prev["oof"].numpy(),extra])
        models=prev["models"]+more
    else:
        z,models=heads(ds,PAIRS,naive)
        torch.save(dict(key=ds.key,models=models,oof=torch.from_numpy(z)),CACHE/(mode+"_heads.pt"))
    if mode=="full":torch.save(dict(key=ds.key,models=models,oof=torch.from_numpy(z)),CACHE/"full_heads.pt")
    cut,w,dev,lam=select(ds,z,naive)
    for model,coef in zip(models,w):model["coef"]*=float(coef)
    ref=torch.load(OUT/("blend_candidate.pth" if mode=="full" else "hybrid.pth"),map_location="cpu",weights_only=True)
    state={k:ref[k] for k in ref if k.endswith("_sha256")}
    state.update(architecture="merged_"+mode,models=models,threshold=cut,oof=dev,merged_key=ds.key,penalty=lam,research_only=True)
    print(mode,cut,lam,flush=True)
    for k,r in dev.items():print(k,*(round(r[m],4) for m in ("accuracy","sensitivity","specificity","auc")),flush=True)
    dest=OUT/("merged_"+mode+"_candidate.pth")
    tmp=dest.with_suffix(".tmp")
    torch.save(state,tmp)
    torch.load(tmp,weights_only=True,map_location="cpu")
    tmp.replace(dest)

if __name__=="__main__":
    torch.set_num_threads(4)
    ds=Dataset()
    for mode in sys.argv[1:] or ["pool","joint"]:
        if mode not in ("pool","joint","full"):raise ValueError(mode)
        train(ds,mode)
