"""Joint ridge regression with shared and collection-specific components."""
import torch,numpy as np
from merged_data import Dataset,OUT,vc,CACHE,PAIRS,EXTRA
from train_merged import metrics
from select_merged import scores_by_threshold

def fit(ds):
    rows=[r for r in ds.rows if r["split"]=="dev"]
    sites=ds.sites[ds.dev]
    f=ds.folds[ds.dev]
    y=ds.labels()
    cbis=sites=="CBIS"
    x=(ds.get("vit_0")[ds.dev]+ds.get("vit_1")[ds.dev])*.5
    route=np.zeros(len(y),bool)
    for k in range(6):
        inside=f!=k
        pred,router=vc.be.fit_one(x,rows,"normalized",inside,cbis[inside])
        router["bias"]=float(cbis[inside].mean())
        route[~inside]=(pred[~inside]+router["bias"]>=.5)
    print("OOF routing errors",int((route!=cbis).sum()),flush=True)
    if np.any(cbis!=route):raise ValueError("Review cohort routing before refit")
    # Collapse repeated, identical pooled representations to one row per breast.
    groups={}
    idx=np.array([groups.setdefault((r["patient_id"],r["view"][0]),len(groups)) for r in rows])
    reps=np.unique(idx,return_index=True)[1]
    heads=[]
    scores=[]
    for l,r in PAIRS+EXTRA:
        a=(ds.get(l)[ds.dev]+ds.get(r)[ds.dev])*.5
        for part in (["all"] if l.startswith("imagenet") else ["all","cls","pool"]):
            x=vc.select(a,part)
            oof=np.zeros(len(y))
            for k in range(6):
                inside=f!=k
                stats=[]
                z=torch.empty_like(x)
                for c in [False,True]:
                    ix=cbis==c
                    data=x[ix&inside]
                    mu=data.mean(0)
                    std=data.std(0).clamp_min(1e-5)
                    stats.append(dict(mean=mu,std=std))
                    z[ix]=vc.be.transform(x[ix],[row for row,b in zip(rows,ix) if b],"normalized",mu,std)
                weights=inside.astype(float)
                weights[sites=="D2"]*=.35
                centered=y.astype(float)
                for site in ("CBIS","D1","D2"):
                    mask=sites==site
                    centered[mask]-=y[inside&mask].mean()
                count=np.bincount(idx,weights=weights)
                used=count>0
                scale=torch.tensor(np.sqrt(count[used]),dtype=z.dtype)
                rhs=torch.tensor(np.bincount(idx,weights=weights*centered)[used],dtype=z.dtype)/scale
                b=z[reps[used]]*scale[:,None]
                site=torch.tensor(cbis[reps[used]])
                # Kernel of a shared block and a private block with equal penalties.
                gram=(b@b.T)/b.shape[1]
                gram*=.5+.5*(site[:,None]==site[None,:]).float()
                gram.diagonal().add_(1.)
                dual=torch.cholesky_solve(rhs[:,None],torch.linalg.cholesky(gram)).flatten()/b.shape[1]
                shared=.5*(b.T@dual)
                for c in [False,True]:
                    coef=shared+.5*(b.T@(dual*(site==c)))
                    stats[int(c)]["coef"]=coef
                    test=(~inside)&(cbis==c)
                    if test.any():oof[test]=(z[test]@coef).numpy()
            heads.append(dict(source=l+"+"+r,part=part,stats=stats))
            scores.append(oof)
            print(l,part,flush=True)
    torch.save(dict(heads=heads,key=ds.key,router=router,z=torch.from_numpy(np.stack(scores,1))),CACHE/"adapt_heads.pt")

def select(ds):
    state=torch.load(CACHE/"adapt_heads.pt",weights_only=True,map_location="cpu")
    if state["key"]!=ds.key:raise ValueError("Outdated features")
    z=state["z"].numpy()
    y=ds.labels()
    sites=ds.sites[ds.dev]
    f=ds.folds[ds.dev]
    pred=np.zeros(len(y))
    cuts=[]
    for c in (False,True):
        sel=(sites=="CBIS")==c
        def stack(ix,lam):
            a=z[ix]
            t=y[ix].astype(float)
            w=np.where(sites[ix]=="D2",.35,1.)
            for site in np.unique(sites[ix]):
                same=sites[ix]==site
                t[same]-=t[same].mean()
            return np.maximum(0,np.linalg.solve(a.T@(w[:,None]*a)+np.eye(z.shape[1])*lam*w.sum(),a.T@(t*w)))
        best=None
        for lam in [.001,.01,.04]:
            s=np.zeros(len(y))
            for k in range(5):
                hold=sel&(f==k)
                s[hold]=z[hold]@stack(sel&(f!=k),lam)
            cuts0=np.unique(s[sel])
            ix=sel if c else sites=="D1"
            a,r,t=scores_by_threshold(y,s,ix,cuts0)
            acc,sens,_=scores_by_threshold(y,s,sel,cuts0)
            # Specificity floors anchored to the original separate development models.
            score=.55*a+.25*acc+.2*r
            score[(t<(.72 if c else .60))|(r<(.81 if c else .69))]=-np.inf
            j=int(score.argmax())
            if best is None or score[j]>best[0]:best=(score[j],float(cuts0[j]),s,stack(sel,lam))
        if not np.isfinite(best[0]):raise ValueError("No acceptable development threshold")
        _,cut,s,w=best
        cuts.append(cut)
        pred[sel]=s[sel]-cut
        for m,v in zip(state["heads"],w):m["stats"][int(c)]["coef"]*=float(v)
    np.save(CACHE/"adapt_dev.npy",pred)
    perf=metrics(y,pred,sites,0.)
    print("Development",cuts)
    for k,r in perf.items():print(k,*(round(r[m],4) for m in ("accuracy","sensitivity","specificity","auc")))
    ref=torch.load(OUT/"blend_candidate.pth",weights_only=True,map_location="cpu")
    model={k:ref[k] for k in ref if k.endswith("_sha256")}
    model.update(architecture="combined_adaptive_v1",models=state["heads"],router=state["router"],offsets=cuts,
                 threshold=0.,merged_key=ds.key,research_only=True,oof=perf)
    dest=OUT/"merged_adaptive_candidate.pth"
    tmp=dest.with_suffix(".tmp")
    torch.save(model,tmp)
    tmp.replace(dest)

if __name__=="__main__":
    torch.set_num_threads(4)
    ds=Dataset()
    fit(ds)
    select(ds)
