"""Local ridge branches for fusion with the frozen joint model."""
import sys
import numpy as np
import torch
from merged_data import Dataset,OUT,vc,CACHE,PAIRS,EXTRA
from train_malignancy import combine

def representation(x,rows,part):
    if part=="global_map":return x[:,:1280]
    if part=="crops":return x[:,1280:]
    if part in ("region","peak","wide","top"):
        from train_regions import region
        return region(x,part)
    if part in ("early","middle","late"):
        level=("early","middle","late").index(part)
        return x.reshape(len(x),3,-1)[:,level]
    if part=="gap":
        return (x-combine(x,rows)).abs()
    return vc.select(x,part)

def ridge(a,rows,ix,y,lam):
    from breast_ensemble import transform
    mu=a[ix].mean(0)
    std=a[ix].std(0).clamp_min(1e-5)
    z=transform(a,rows,"normalized",mu,std)
    x=z[ix]
    g=x@x.T/x.shape[1]
    g.diagonal().add_(lam)
    v=torch.tensor(y-y.mean(),dtype=x.dtype)
    coef=(x.T@torch.cholesky_solve(v[:,None],torch.linalg.cholesky(g))).flatten()/x.shape[1]
    return (z@coef).numpy(),dict(mean=mu,std=std,coef=coef)

def fit(ds,focus=False,lam=1.):
    y=ds.labels()
    folds=ds.folds[ds.dev]
    sites=ds.sites[ds.dev]
    records=[r for r in ds.rows if r["split"]=="dev"]
    saved=[]
    for cbis in [False,True]:
        ix=(sites=="CBIS")==cbis
        rows=[r for r,b in zip(records,ix) if b]
        labels=y[ix]
        f=folds[ix]
        models=[]
        out=[]
        for pair in ([("focus_0",)] if focus else PAIRS+EXTRA):
            x=sum(ds.get(k)[ds.dev][ix] for k in pair)/len(pair)
            for part in (["all"] if pair[0].startswith("imagenet") else ["all","cls","pool","gap"]):
                a=representation(x,rows,part)
                scores=np.zeros(len(rows))
                for k in range(6):
                    inside=f!=k
                    p,m=ridge(a,rows,inside,labels[inside],lam)
                    scores[~inside]=p[~inside]
                models.append(dict(m,source="+".join(pair),part=part))
                out.append(scores)
            print("CBIS" if cbis else "CMMD",pair[0],flush=True)
        saved.append(dict(models=models,z=torch.from_numpy(np.column_stack(out))))
    target=CACHE/("local_frame.pt" if focus else "local_heads.pt" if lam==1 else f"ridge-{lam}.pt")
    torch.save(dict(key=ds.key,branches=saved),target)

if __name__=="__main__":
    torch.set_num_threads(3)
    fit(Dataset(),"--focus" in sys.argv,float(sys.argv[-1]) if "--lam" in sys.argv else 1.)
