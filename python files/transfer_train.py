"""Pre-specified development-only selection for fine-tuned and NYU GMIC descriptors."""
import sys,torch,numpy as np,copy
from precision_select import read,load,original,reference,logistic_stack
from merged_data import Dataset,CACHE,OUT,vc
from train_malignancy import report
from select_merged import scores_by_threshold
from source_heads import ridge
from precision_heads import logistic
from finetune_last import Last,predict
from tune_cache import path

def cache_tuned(ds,states):
    device="cuda" if torch.cuda.is_available() else "cpu"
    src=np.load(path(ds),mmap_mode="r")
    parts=[]
    for state in states:
        net=Last(vc.vit.load("cpu"))
        net.load_state_dict(state["network"])
        net.to(device).eval()
        pred=torch.cat([predict(net,torch.as_tensor(np.array(src[i:i+96]),device=device)).cpu() for i in range(0,len(src),96)])
        parts.append(pred)
    torch.save(torch.cat(parts,1),ds.path("tuned_0"))

def mammography(ds,ix,f,y,rows):
    x=ds.get("mammo_0")[ds.dev][ix]
    predictions=[]
    models=[]
    for part in ("all","global_map","crops"):
        data=x if part=="all" else x[:,:1280] if part=="global_map" else x[:,1280:]
        for solver in ("ridge","logistic"):
            out=np.zeros(len(y))
            for k in range(6):
                use=f!=k
                args=(data,rows,use,y[use])
                p,m=ridge(*args,1.) if solver=="ridge" else logistic(*args)
                out[~use]=p[~use]
            predictions.append(out)
            models.append(dict(m,source="mammo_0",part=part))
    return np.column_stack(predictions),models

def branch(ds,c,base,ref0,states):
    use=(ds.sites[ds.dev]=="CBIS")==bool(c)
    y=ds.labels()[use]
    f=ds.folds[ds.dev][use]
    sites=ds.sites[ds.dev][use]
    rows=[r for r in ds.rows if r["split"]=="dev" and (r["site"]=="CBIS")==bool(c)]
    ref,r=reference(ds,base,c,y,f,ref0[use])
    tune=np.column_stack([st["oof"].numpy()[use,c] for st in states])
    m,heads=mammography(ds,use,f,y,rows)
    print("CBIS" if c else "CMMD","OOF AUC",dict(enhanced=r["auc"],plain=vc.auc(y,tune[:,0]),hard=vc.auc(y,tune[:,1]),gmic=vc.auc(y,m.mean(1))))
    # Pool out-of-fold logits without reading any test labels.
    x=np.column_stack([m,tune*.15])
    candidates=[]
    for kind,cols in [("full",range(8)),("plain",[0,1,2,3,4,5,6]),("hard",[0,1,2,3,4,5,7]),("finetune",[6,7]),("gmic",range(6))]:
        w=np.zeros(8)
        p,sub,bias=logistic_stack(x[:,cols],y,f,.008)
        w[list(cols)]=sub
        for mix in [.1,.2,.35,.5]:
            u=(1-mix)/ref.std()
            v=mix/p.std()
            s=u*ref+v*p
            cuts=np.unique(s)
            a,b,d=scores_by_threshold(y,s,f>=0,cuts)
            da,db,dd=a-r["accuracy"],b-r["sensitivity"],d-r["specificity"]
            eligible=(da>0)&(db>0)
            if c==0:eligible &= scores_by_threshold(y,s,sites=="D1",cuts)[2]>=.53
            score=.4*da+.4*db+.2*dd+np.minimum(db,dd)
            if (eligible&(dd>0)).any():eligible &= dd>0
            if not eligible.any():continue
            score[~eligible]=-np.inf
            j=int(score.argmax())
            candidates.append(((dd[j]>0,score[j]),kind,mix,u,w*v,cuts[j]-v*bias,report(y,s,cuts[j])))
    if not candidates:
        print("No eligible candidate")
        return None
    _,kind,mix,u,coef,cut,metrics=max(candidates,key=lambda t:t[0])
    print(kind,mix,r["cm"],metrics["cm"],metrics["accuracy"],metrics["sensitivity"])
    res=copy.deepcopy(base["local"][c])
    res["scale"]*=float(u)
    res["cut"]=float(u*res["cut"]+cut)
    for head in res["models"]:head["coef"]*=float(u)
    for head,val in zip(heads,coef[:6]):
        if val:
            head["coef"]*=float(val)
            res["models"].append(head)
    res.update(tuned_coef=(coef[6:]*.15).tolist(),config=dict(strategy=kind,mix=mix),dev=metrics)
    return res

if __name__=="__main__":
    torch.set_num_threads(3)
    ds=Dataset()
    states=[load(CACHE/f"tune_{mode}.pt") for mode in ("plain","hard")]
    if not all(state["key"]==ds.key for state in states):raise ValueError("Changed training data")
    if "--cache" in sys.argv:cache_tuned(ds,states)
    else:
        state=load(OUT/"source_candidate.pth")
        ref=original(load(OUT/"merged_fused_candidate.pth"),ds)
        branches=[branch(ds,c,state,ref,states) for c in range(2)]
        if not all(branches):raise SystemExit("Rejected on development")
        state.update(local=branches,tuned=[s["network"] for s in states])
        torch.save(state,OUT/"transfer_direct_candidate.pth")
