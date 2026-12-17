"""Select a common operating point on patient-grouped development scores only."""
import sys,torch,numpy as np
from train_merged import Dataset,CACHE,OUT,metrics

def weights(x,y,site,ix,alpha,penalty):
    design=x[ix]
    groups=site[ix]
    target=y[ix].astype(float)
    baseline=target.mean()
    for k in ("CBIS","D1","D2"):
        subset=groups==k
        target[subset]-=(1-alpha)*baseline+alpha*target[subset].mean()
    # Reduce D2 influence on the stacking weights.
    w=np.where(groups=="D2",.25,1.)
    gram=design.T@(design*w[:,None])
    return np.maximum(0,np.linalg.solve(gram+np.eye(len(gram))*w.sum()*penalty,design.T@(w*target)))

def scores_by_threshold(y,s,ix,cuts):
    a,b=np.sort(s[ix&(y==0)]),np.sort(s[ix&(y==1)])
    tn=np.searchsorted(a,cuts)
    tp=len(b)-np.searchsorted(b,cuts)
    return (tn+tp)/ix.sum(),tp/len(b),tn/len(a)

def choose(ds,mode):
    dev=ds.dev
    y=ds.labels()
    site=ds.sites[dev]
    folds=ds.folds[dev]
    parts=[]
    models=[]
    for name in (("pool","full","views","views_extra") if mode=="diverse" else ("pool",mode)):
        state=torch.load(CACHE/(name+"_heads.pt"),map_location="cpu",weights_only=True)
        if state["key"]!=ds.key:raise ValueError("Stale head data")
        parts.append(state["oof"].numpy())
        models.extend(state["models"])
    z=np.column_stack(parts)
    best=None
    for alpha in [0,.25,.5,.75,1]:
        for lam in [.001,.01,.04]:
            s=np.zeros(len(y))
            for k in range(5):
                hold=folds==k
                s[hold]=z[hold]@weights(z,y,site,~hold,alpha,lam)
            cuts=np.unique(s)
            a,r,t=scores_by_threshold(y,s,site=="CBIS",cuts)
            b,u,v=scores_by_threshold(y,s,site=="D1",cuts)
            c,w,h=scores_by_threshold(y,s,site=="D2",cuts)
            acc,sens,spec=scores_by_threshold(y,s,folds>=0,cuts)
            # Compare against previous development metrics on each mixed-label cohort.
            # Prefer joint gains over the pooled baseline, then minimize worst shortfall.
            gain=np.minimum.reduce([a-.790309,r-.855422,b-.663265,u-.691630])
            score=.55*gain+.25*(a+b)+.1*(r+u)+.15*acc+.05*sens
            score[(v<.55)|(t<.58)|(acc<=.738)|(sens<=.7164)]=-np.inf
            j=int(score.argmax())
            if best is None or score[j]>best[0]:
                best=(score[j],alpha,lam,float(cuts[j]),s)
    if not np.isfinite(best[0]):raise ValueError("No joint gain vs pooled development")
    _,alpha,lam,cut,s=best
    w=weights(z,y,site,folds>=0,alpha,lam)
    # Shared means and scales allow linear fusion of matching head coefficients.
    fused={}
    for m,coef in zip(models,w):
        k=m["source"],m["part"]
        if k not in fused:
            fused[k]=dict(m,coef=m["coef"]*float(coef))
        else:
            prev=fused[k]
            if not all(torch.equal(prev[name],m[name]) for name in ("mean","std")):raise ValueError("scales")
            prev["coef"]+=m["coef"]*float(coef)
    np.save(CACHE/(mode+"_dev.npy"),s-cut)
    result=metrics(y,s,site,cut)
    print("dev",mode,alpha,lam,cut)
    for k,r in result.items():print(k,*(round(r[m],4) for m in ("accuracy","sensitivity","specificity","auc")))
    parent="full" if mode=="diverse" else mode
    base=torch.load(OUT/("merged_"+parent+"_candidate.pth"),map_location="cpu",weights_only=True)
    base.update(architecture="merged_selected_"+mode,models=list(fused.values()),threshold=cut,oof=result,alpha=alpha,penalty=lam,merged_key=ds.key)
    p=OUT/("merged_selected_"+mode+"_candidate.pth")
    tmp=p.with_suffix(".tmp")
    torch.save(base,tmp)
    torch.load(tmp,map_location="cpu",weights_only=True)
    tmp.replace(p)
    return float(best[0]),p

if __name__=="__main__":
    torch.set_num_threads(3)
    ds=Dataset()
    modes=["joint"]
    if "--full" in sys.argv:modes.append("full")
    if "--diverse" in sys.argv:modes.append("diverse")
    candidates=[]
    for mode in modes:
        try:candidates.append(choose(ds,mode))
        except ValueError as e:
            if str(e)!="No joint gain vs pooled development":raise
            print("Excluded",mode,str(e))
    if not candidates:raise ValueError("No eligible joint candidate")
    _,path=max(candidates)
    print("Selected",path.name)
    if "--freeze" in sys.argv:
        dest=OUT/"merged_candidate.pth"
        tmp=dest.with_suffix(".tmp")
        tmp.write_bytes(path.read_bytes())
        tmp.replace(dest)
