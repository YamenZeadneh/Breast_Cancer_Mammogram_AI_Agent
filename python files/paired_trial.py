"""Learn from mean descriptors across flips, with a reference blend and patient OOF."""
import torch,numpy as np
from kernel_trial import inputs,OUT
import vit_candidate as vc
from train_malignancy import report,targets

def run():
    rows,order,records,y,fold=inputs()
    n=len(y)
    base=torch.load(OUT/"blend_candidate.pth",weights_only=True,map_location="cpu")
    if base["source_key"]!=vc.mf.fingerprint(rows):raise ValueError("snapshot")
    names=sorted(set(m["source"] for m in base["models"]))
    models=[]
    scores=[]
    family=[]
    for l,r in zip(names[::2],names[1::2]):
        print(l,r,flush=True)
        a,b=(vc.data(rows,name)[order] for name in (l,r))
        for feature,x in [(l,a),(r,b),(l+"+"+r,(a+b)*.5)]:
            for part in (["all"] if l.startswith("imagenet") else ["all","cls","pool"]):
                u=vc.select(x,part)
                s=np.zeros(len(rows))
                for i in range(6):
                    ix=np.r_[fold!=i,np.zeros(len(rows)-n,dtype=bool)]
                    pred,state=vc.be.fit_one(u,records,"normalized",ix,y[fold!=i])
                    if i==5:s[n:]=pred[n:]
                    else:s[:n][fold==i]=pred[:n][fold==i]
                models.append(dict(state,source=feature,part=part))
                scores.append(s)
                family.append("paired" if "+" in feature else "reference" if l.startswith(("imagenet","vit")) else "extra")
    x=np.stack(scores,1)
    family=np.array(family)
    def weights(ix,keep,lam):
        z=x[ix][:,keep]
        w=np.zeros(x.shape[1])
        w[keep]=np.maximum(0,np.linalg.solve(z.T@z+np.eye(z.shape[1])*n*lam,z.T@(y[ix]-y[ix].mean())))
        return w
    out=[]
    for reg in [.003,.01,.04]:
        for paired in [.25,.5,.75,1.]:
            scores=np.zeros(len(rows))
            for k in range(6):
                ix=np.where(fold!=k)[0]
                sel=np.where(fold==k)[0] if k<5 else np.arange(n,len(rows))
                ref=.5*(weights(ix,family=="reference",.01)+weights(ix,family!="paired",.01))
                w=(1-paired)*ref+paired*weights(ix,family=="paired",reg)
                scores[sel]=x[sel]@w
            def objective(t):
                pos=scores[:n]>=t
                da=(pos==y).mean()-base["oof"]["accuracy"]
                ds=pos[y==1].mean()-base["oof"]["sensitivity"]
                return min(da,ds),da+ds
            t=max(np.unique(scores[:n]),key=objective)
            out.append((objective(t),reg,paired,t,w,scores))
    gain,reg,paired,t,w,s=max(out,key=lambda a:a[0])
    print("OOF",reg,paired,report(y,s[:n],t))
    if gain[0]<=0:
        print("Rejected before test")
        return
    for m,c in zip(models,w):m["coef"]*=float(c)
    candidate=dict(base,architecture="paired_v1",models=models,threshold=float(t),oof=report(y,s[:n],t))
    torch.save(candidate,OUT/"paired_candidate.pth")
    print("test",report(targets(rows,"test"),s[n:],t))
if __name__=="__main__":
    torch.set_num_threads(3)
    run()
