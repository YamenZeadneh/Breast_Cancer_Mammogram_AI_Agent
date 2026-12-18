"""Tune additions with a per-source accuracy and sensitivity gate on development folds."""
import copy,sys
import numpy as np
import torch
from merged_data import Dataset,OUT,CACHE
from source_select import load,original,fit_local
from select_merged import scores_by_threshold
from train_malignancy import report

def read(ds,name,c):
    state=load(CACHE/name)
    if ds.key!=state["key"]:raise ValueError("Changed development snapshot")
    return state["branches"][c]

def reference(ds,state,c,y,f,ref):
    branch=state["local"][c]
    cfg=branch["config"]
    a=read(ds,"ridge-0.2.pt",c)
    if cfg["lambda"]!=.2:raise ValueError("Unexpected Enhanced release")
    parts=[a]
    if cfg["framed"]:parts.append(read(ds,"local_frame.pt",c))
    mask=np.array([cfg["gap"] or m["part"]!="gap" for p in parts for m in p["models"]])
    x=np.column_stack([b["z"].numpy() for b in parts])[:,mask]
    local,_=fit_local(x,y,f,cfg["reg"])
    s=branch["scale"]*ref+local*(cfg["mix"]/local.std())-branch["cut"]
    r=report(y,s,0.)
    if r["cm"]!=branch["dev"]["cm"]:raise ValueError("OOF mismatch")
    return s,r

def logistic_stack(z,y,f,penalty):
    # An intercept absorbs fold prevalence. Positive scores favour malignant cases.
    def train(ix):
        a=z[ix]
        b=y[ix]
        x=np.column_stack((a,np.ones(len(a))))
        reg=np.eye(x.shape[1])*penalty*len(x)
        reg[-1,-1]=0.
        coef=np.zeros(x.shape[1])
        for _ in range(10):
            p=1/(1+np.exp(-np.clip(x@coef,-30.,30.)))
            curvature=x.T@((p*(1-p))[:,None]*x)+reg
            step=np.linalg.solve(curvature,x.T@(p-b)+reg@coef)
            coef-=step
            if np.max(abs(step))<1e-7:break
        return coef
    pred=np.zeros(len(y))
    for i in range(5):
        w=train(f!=i)
        pred[f==i]=z[f==i]@w[:-1]+w[-1]
    w=train(f>=0)
    return pred,w[:-1],w[-1]

def choose(ds,state,c,y,f,site,base,texture):
    ref,r=reference(ds,state,c,y,f,base)
    blocks=[read(ds,"logit_heads.pt",c),read(ds,"ridge-0.2.pt",c),read(ds,"local_frame.pt",c)]
    if "--layers" in sys.argv:blocks.append(read(ds,"layer_heads.pt",c))
    if texture:blocks.append(read(ds,"contrast_heads.pt",c))
    if "--regions" in sys.argv:blocks.append(read(ds,"region_heads.pt",c))
    models=[m for b in blocks for m in b["models"]]
    z=np.column_stack([b["z"].numpy() for b in blocks])
    best=None
    for kind in ("logit","mixed","texture","ridge","layers","combined","deep","regional","regionmix"):
        if kind in ("regional","regionmix") and "--regions" not in sys.argv:continue
        if kind in ("layers","combined","deep") and "--layers" not in sys.argv:continue
        if kind=="texture" and not texture:continue
        for gap in [False,True]:
            include=[]
            for m in models:
                enabled=(kind=="mixed" or kind==m.get("solver","ridge") or m["source"]=="texture_0")
                layer=m["part"] in ("early","middle","late")
                if kind=="layers":enabled=layer
                elif kind=="combined":enabled=True
                elif kind=="deep":enabled=layer or m["source"]=="texture_0"
                elif layer:enabled=False
                if kind=="regional":enabled=m["source"]=="region_0"
                if kind=="regionmix":enabled=m["source"] in ("region_0","texture_0") or layer
                include.append(enabled and (gap or m["part"]!="gap"))
            use=np.array(include)
            for solver,penalty in [("ridge",.003),("ridge",.03),("logit",.001),("logit",.01)]:
                if solver=="ridge":
                    local,coef=fit_local(z[:,use],y,f,penalty)
                    bias=0.
                else:
                    local,coef,bias=logistic_stack(z[:,use],y,f,penalty)
                for mix in (.1,.25,.5,.75,.95):
                    u=(1-mix)/ref.std()
                    v=mix/local.std()
                    s=ref*u+local*v
                    cuts=np.unique(s)
                    a,b,d=scores_by_threshold(y,s,f>=0,cuts)
                    da=a-r["accuracy"]
                    db=b-r["sensitivity"]
                    dd=d-r["specificity"]
                    eligible=(da>0)&(db>0)
                    if c==0:
                        d1=scores_by_threshold(y,s,site=="D1",cuts)
                        eligible &= d1[2]>=.53
                    if not eligible.any():continue
                    utility=np.minimum(db,dd)+.3*(da+db+dd)
                    utility[~eligible]=-np.inf
                    j=int(utility.argmax())
                    rank=(bool(dd[j]>0),utility[j])
                    if best is None or rank>best[0]:
                        best=rank,dict(kind=kind,gap=gap,mix=mix,penalty=penalty,solver=solver),s,coef*v,use,u,float(cuts[j]),v*bias
    print("CBIS" if c else "CMMD","Enhanced development",r["cm"])
    if best is None:
        print("No joint gain")
        return None
    rank,cfg,s,weights,mask,u,cut,intercept=best
    perf=report(y,s,cut)
    print(cfg,perf)
    branch=copy.deepcopy(state["local"][c])
    branch["scale"]*=float(u)
    branch["cut"]=branch["cut"]*float(u)+cut-float(intercept)
    for m in branch["models"]:m["coef"]*=float(u)
    for m,w in zip([m for m,keep in zip(models,mask) if keep],weights):
        if w==0:continue
        head=copy.deepcopy(m)
        head["coef"]*=float(w)
        branch["models"].append(head)
    branch.update(dev=perf,config=cfg)
    return branch

def run(texture,freeze):
    ds=Dataset()
    state=load(OUT/"source_candidate.pth")
    ref=original(load(OUT/"merged_fused_candidate.pth"),ds)
    y=ds.labels()
    f=ds.folds[ds.dev]
    sites=ds.sites[ds.dev]
    branches=[]
    for c in range(2):
        ix=(sites=="CBIS")==bool(c)
        branches.append(choose(ds,state,c,y[ix],f[ix],sites[ix],ref[ix],texture))
    if not all(branches):raise SystemExit("Rejected before test")
    if freeze:
        state["local"]=branches
        if "--regions" in sys.argv:
            state["detector"]=load(CACHE/"region_heads.pt")["detector"]
        path=OUT/("regional_candidate.pth" if "--regions" in sys.argv else "precision_candidate.pth")
        tmp=path.with_suffix(".tmp")
        torch.save(state,tmp)
        load(tmp)
        tmp.replace(path)
        print("Saved",path.name)

if __name__=="__main__":
    torch.set_num_threads(3)
    run("--texture" in sys.argv,"--freeze" in sys.argv)
