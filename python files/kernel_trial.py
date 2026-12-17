"""Patient grouped nonlinear ridge trials. No test targets during selection."""
import hashlib
import torch
import numpy as np
import vit_candidate as vc
from train_malignancy import report,targets

OUT=vc.mf.OUT
def inputs():
    rows=vc.mf.rows()
    order=[i for split in ("training","validation","test") for i,r in enumerate(rows) if r["split"]==split]
    records=[rows[i] for i in order]
    y=np.r_[targets(rows,"training"),targets(rows,"validation")]
    fold=np.array([int(r["fold"]) if r["fold"] else int(hashlib.sha256(r["patient_id"].encode()).hexdigest(),16)%5 for r in records[:len(y)]])
    assert not any({r["patient_id"] for r,k in zip(records,fold) if k==f}&{r["patient_id"] for r,k in zip(records,fold) if k!=f} for f in range(5))
    return rows,order,records,y,fold

def run():
    rows,order,records,y,fold=inputs()
    base=torch.load(OUT/"blend_candidate.pth",map_location="cpu",weights_only=True)
    if base["source_key"]!=vc.mf.fingerprint(rows):raise ValueError("snapshot")
    ref=base["oof"]
    names=sorted({m["source"] for m in base["models"]})
    groups=[name.split("_")[0] if name.startswith(("vit","detail","big")) else "cnn" for name in names]
    keys=list(dict.fromkeys(groups))
    params=[(a,b) for a in [0,.5,1.] for b in [.05,.3,1.,3.]]
    n=len(y)
    out=np.zeros((len(records),len(keys)*len(params)))
    for f in range(6):
        idx=np.where(fold!=f)[0]
        hold=np.where(fold==f)[0] if f<5 else np.arange(n,len(records))
        gram={}
        for name,key in zip(names,groups):
            x=raw[name]
            mu=x[idx].mean(0)
            std=x[idx].std(0).clamp_min(1e-5)
            z=vc.be.transform(x,records,"normalized",mu,std)
            k=(z@z[idx].T)/z.shape[1]
            gram[key]=gram.get(key,0)+k/groups.count(key)
        for j,k in enumerate(gram.values()):
            for p,(a,b) in enumerate(params):
                g=k*(1-a)+a*k.square()
                mat=g[idx]
                mat.diagonal().add_(b)
                sol=torch.cholesky_solve(torch.tensor(y[idx]-y[idx].mean(),dtype=k.dtype)[:,None],torch.linalg.cholesky(mat))
                out[hold,j*len(params)+p]=(g[hold]@sol).flatten().numpy()
        print("fold",f,flush=True)
    def coeff(indices):
        x=out[indices]
        return np.linalg.solve(x.T@x+np.eye(x.shape[1])*len(indices)*.006,x.T@(y[indices]-y[indices].mean()))
    pred=np.zeros(len(records))
    for i in range(5):
        ix=np.where(fold==i)[0]
        pred[ix]=out[ix]@coeff(np.where(fold!=i)[0])
    pred[n:]=out[n:]@coeff(np.arange(n))
    def quality(t):
        p=pred[:n]>=t
        a=(p==y).mean()-ref["accuracy"]
        s=p[y==1].mean()-ref["sensitivity"]
        return (min(a,s),a+s)
    cut=max(np.unique(pred[:n]),key=quality)
    print("dev",report(y,pred[:n],cut),"gain",quality(cut))
    if quality(cut)[0]<=0:
        print("Rejected before test")
        return
    print("test", report(targets(rows,"test"),pred[n:],cut))

if __name__=="__main__":
    torch.set_num_threads(4)
    rows,order,*_=inputs()
    source=torch.load(OUT/"blend_candidate.pth",map_location="cpu",weights_only=True)
    raw={name:vc.data(rows,name)[order] for name in sorted({m["source"] for m in source["models"]})}
    run()
