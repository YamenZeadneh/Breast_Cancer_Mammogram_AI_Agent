"""Combine shared and collection-adjusted scores using development folds only."""
import numpy as np,torch
from merged_data import Dataset,CACHE,OUT
from train_merged import metrics
from select_merged import scores_by_threshold,choose
from merged_adapt import select

def load(name):
    return torch.load(OUT/(name+"_candidate.pth"),map_location="cpu",weights_only=True)

def freeze(ds):
    choose(ds,"diverse")
    select(ds)
    shared=load("merged_selected_diverse")
    adapted=load("merged_adaptive")
    y=ds.labels()
    sites=ds.sites[ds.dev]
    a=np.load(CACHE/"adapt_dev.npy")
    b=np.load(CACHE/"diverse_dev.npy")
    fused=np.zeros_like(a)
    params=[]
    for cbis in (False,True):
        ix=(sites=="CBIS")==cbis
        focus=ix if cbis else sites=="D1"
        best=None
        for ratio in [.2,.4,.6,.8]:
            w1=ratio/a[ix].std()
            w2=(1-ratio)/b[ix].std()
            pred=w1*a+w2*b
            cuts=np.unique(pred[ix])
            acc,rec,sp=scores_by_threshold(y,pred,focus,cuts)
            total,se,_=scores_by_threshold(y,pred,ix,cuts)
            # Maximize accuracy subject to a sensitivity and specificity floor.
            utility=.5*acc+.5*total+.10*se
            utility[(rec<(.85 if cbis else .74))|(sp<(.70 if cbis else .56))]=-np.inf
            i=int(utility.argmax())
            if best is None or utility[i]>best[0]:
                best=utility[i],float(w1),float(w2),float(cuts[i]),pred
        if not np.isfinite(best[0]):raise ValueError("No qualifying fusion")
        _,w1,w2,cut,pred=best
        params.append([w1,w2,cut])
        fused[ix]=pred[ix]-cut
    perf=metrics(y,fused,sites,0.)
    for key,r in perf.items():print(key,*(round(r[m],4) for m in ("accuracy","sensitivity","specificity","auc")))
    if not all(perf["all"][k]>load("merged_pool")["oof"]["all"][k] for k in ["accuracy","sensitivity"]):
        raise ValueError("No joint improvement over simple pooling")
    state=dict(adapted,shared=shared,fusion=params,oof=perf)
    dest=OUT/"merged_fused_candidate.pth"
    tmp=dest.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(dest)
if __name__=="__main__":
    torch.set_num_threads(3)
    freeze(Dataset())
