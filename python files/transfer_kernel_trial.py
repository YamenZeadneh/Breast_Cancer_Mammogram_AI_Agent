"""Compare nonlinear breast-level kernels against reconstructed Transfer development decisions."""
import numpy as np
import torch
from merged_data import Dataset,CACHE,OUT,vc
from train_malignancy import combine,report
from select_merged import scores_by_threshold

def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)

def kernels(ds,ids,rows,train):
    total=0
    for key in ["vit_0","big_0","mammo_0","imagenet_1024","detail_0","focus_0"]:
        x=ds.get(key)[ids].float()
        z=((x-x[train].mean(0))/x[train].std(0).clamp_min(1e-5)).clamp(-5,5)
        z=torch.nn.functional.normalize(z)
        avg=combine(z,rows)
        gap=combine((z-avg).abs(),rows)
        a=torch.nn.functional.normalize(avg)
        b=torch.nn.functional.normalize(gap)
        total=total+.85*(a@a.T)+.15*(b@b.T)
    g=total/6
    return [.6*g+.4*g.square(),torch.exp(2*(g-1))]

def predict(ds,ids,rows,train,y):
    res=[]
    for k in kernels(ds,ids,rows,train):
        v=torch.tensor(y-y.mean(),dtype=k.dtype)
        a=k[train][:,train]
        for lam in [.15,1.]:
            w=torch.linalg.solve(a+lam*torch.eye(len(a)),v)
            res.append((k[:,train]@w).numpy())
    return np.column_stack(res)

def choose(y,f,ref,z):
    base=report(y,ref,0)
    print("Transfer dev",base["cm"],flush=True)
    candidates=[]
    for j,s in enumerate(z.T):
        print("kernel",j,"auc",round(vc.auc(y,s),4),flush=True)
        for mix in [.2,.4,.6]:
            weight=mix*ref.std()/s.std()
            scores=(1-mix)*ref+weight*s
            cuts=np.unique(scores)
            a,r,p=scores_by_threshold(y,scores,f>=0,cuts)
            da=a-base["accuracy"]
            dr=r-base["sensitivity"]
            dp=p-base["specificity"]
            wins=np.zeros(len(cuts))
            for i in range(5):
                ix=f==i
                old=report(y[ix],ref[ix],0)
                va,vr,_=scores_by_threshold(y,scores,ix,cuts)
                wins+=(va>old["accuracy"])&(vr>old["sensitivity"])
            ok=(da>0)&(dr>0)&(dp>0)&(wins>=3)
            if not ok.any():continue
            utility=da+np.minimum(dp,dr)
            idx=np.argmax(np.where(ok,utility,-np.inf))
            candidates.append((utility[idx],j,mix,weight,cuts[idx],report(y,scores,cuts[idx])["cm"]))
    return max(candidates) if candidates else None

def run():
    torch.set_num_threads(4)
    ds=Dataset()
    prior=load(CACHE/"transfer_oof.pt")
    assert prior["key"]==ds.key
    selected=[]
    for cb in (True,False):
        ix=(ds.sites=="CBIS")==cb
        ids=np.flatnonzero(ds.dev&ix)
        rows=[ds.rows[i] for i in ids]
        y=ds.labels()[ix[ds.dev]]
        f=ds.folds[ids]
        z=np.empty((len(ids),4))
        for i in range(5):
            train=f!=i
            z[~train]=predict(ds,ids,rows,train,y[train])[~train]
        ref=prior["scores"].numpy()[ix[ds.dev]]
        choice=choose(y,f,ref,z)
        print("CBIS" if cb else "CMMD",choice,flush=True)
        selected.append(choice)
    if not all(selected):
        print("Rejected before test")
        return
    model=load(OUT/"transfer_candidate.pth")
    decisions=[]
    for cb,(_,j,mix,weight,cut,_) in zip((True,False),selected):
        ix=(ds.sites=="CBIS")==cb
        ids=np.flatnonzero(ix)
        rows=[ds.rows[i] for i in ids]
        train=ds.dev[ids]
        s=predict(ds,ids,rows,train,ds.labels()[ix[ds.dev]])[~train,j]
        test=ids[~train]
        ref=vc.score([ds.rows[i] for i in test],model,{k:ds.get(k)[test] for k in vc.sources(model)})-model["threshold"]
        decisions.append((ref,(1-mix)*ref+weight*s-cut,ix[~ds.dev]))
    for ref,new,ix in decisions:
        y=ds.labels(True)[ix]
        print("test",report(y,ref,0),report(y,new,0))

if __name__=="__main__":run()
