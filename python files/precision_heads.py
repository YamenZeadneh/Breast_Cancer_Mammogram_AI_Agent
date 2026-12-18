"""Cross-fit logistic and ridge heads on the original patient folds."""
import torch,numpy as np,sys
from merged_data import Dataset,vc,CACHE,PAIRS,EXTRA
from source_heads import representation,ridge

def logistic(a,rows,ix,y):
    mu=a[ix].mean(0)
    std=a[ix].std(0).clamp_min(1e-5)
    z=vc.be.transform(a,rows,"normalized",mu,std)
    # Repeated views share one pooled vector. Reduce the Newton system to breasts.
    groups={}
    idx=np.array([groups.setdefault((r["patient_id"],r["view"][0]),len(groups)) for r in rows])
    keys,reps,rev=np.unique(idx[ix],return_index=True,return_inverse=True)
    x=z[ix][reps]
    total=torch.tensor(np.bincount(rev),dtype=x.dtype)
    target=torch.tensor(np.bincount(rev,weights=y),dtype=x.dtype)/total
    gram=x@x.T/x.shape[1]
    # Equal aggregate class weight, so zero represents equal odds.
    pos=.5/y.mean()
    neg=.5/(1-y.mean())
    scale=target*pos+(1-target)*neg
    target=target*pos/scale
    total=total*scale
    score=torch.zeros_like(total)
    for step in range(7):
        prob=score.sigmoid()
        var=(prob*(1-prob)).clamp_min(1.e-5)
        mat=gram.clone()
        mat.diagonal().add_(.045/(total*var))
        alpha=torch.cholesky_solve((score+(target-prob)/var)[:,None],torch.linalg.cholesky(mat)).flatten()
        score=gram@alpha
    coef=(x.T@alpha)*(.15/x.shape[1])
    if not coef.isfinite().all():raise ValueError("Unstable logistic solve")
    return (z@coef).numpy(),dict(mean=mu,std=std,coef=coef)

def run(texture,layers=False):
    ds=Dataset()
    folds=ds.folds[ds.dev]
    site=ds.sites[ds.dev]
    y=ds.labels()
    records=[r for r in ds.rows if r["split"]=="dev"]
    blocks=[]
    for cbis in (False,True):
        mask=(site=="CBIS")==cbis
        rows=[r for r,b in zip(records,mask) if b]
        labels=y[mask]
        f=folds[mask]
        models=[]
        outputs=[]
        for pair in (PAIRS[2:]+EXTRA+[("focus_0",)] if layers else [("texture_0",)] if texture else PAIRS+EXTRA+[("focus_0",)]):
            x=sum(ds.get(k)[ds.dev][mask] for k in pair)/len(pair)
            for part in (["early","middle","late"] if layers else ["all"] if pair[0].startswith("imagenet") else ["all","pool","cls","gap"]):
                a=representation(x,rows,part)
                for solver in (["ridge"] if layers else ["logit","ridge"] if texture else ["logit"]):
                    s=np.zeros(len(rows))
                    for k in range(6):
                        inside=f!=k
                        args=(a,rows,inside,labels[inside])
                        pred,head=logistic(*args) if solver=="logit" else ridge(*args,.2)
                        s[~inside]=pred[~inside]
                    models.append(dict(head,part=part,source="+".join(pair),solver=solver))
                    outputs.append(s)
            print("CBIS" if cbis else "CMMD",pair[0],flush=True)
        blocks.append(dict(models=models,z=torch.from_numpy(np.column_stack(outputs))))
    path=CACHE/("layer_heads.pt" if layers else "contrast_heads.pt" if texture else "logit_heads.pt")
    tmp=path.with_suffix(".tmp")
    torch.save(dict(key=ds.key,branches=blocks),tmp)
    tmp.replace(path)

if __name__=="__main__":
    torch.set_num_threads(4)
    run("--texture" in sys.argv,"--layers" in sys.argv)
