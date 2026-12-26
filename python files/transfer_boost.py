"""Development-only cross-fitted gradient boosting on base model votes."""
import torch,numpy as np
from precision_select import read
from transfer_kernel_trial import Dataset,CACHE,load,choose

def boost(x,y,train):
    # Depth-two symmetric trees with training-fold quantile splits.
    cuts=np.quantile(x[train],np.linspace(.1,.9,9),axis=0)
    binarized=torch.from_numpy((x[:,None,:]>cuts).reshape(len(x),-1)).float()
    votes=binarized[train].T.contiguous()
    target=torch.tensor(y[train]).float()
    prior=target.mean().logit()
    score=prior.expand(len(y)).clone()
    snapshots=[]
    for t in range(120):
        p=score[train].sigmoid()
        g=target-p
        h=p*(1-p)
        node=torch.zeros(len(y),dtype=torch.long)
        for depth in range(2):
            gain=0
            for leaf in range(2**depth):
                mask=node[train]==leaf
                a,b=g*mask,h*mask
                sg,sh=votes@a,votes@b
                gain=gain+sg.square()/(sh+8)+(a.sum()-sg).square()/(b.sum()-sh+8)
            node=node*2+binarized[:,gain.argmax()].long()
        for leaf in range(4):
            mask=node[train]==leaf
            score[node==leaf]+=.08*g[mask].sum()/(8+h[mask].sum())
        if t in (29,59,119):snapshots.append(score.numpy().copy())
    return np.column_stack(snapshots)

def run():
    torch.set_num_threads(3)
    ds=Dataset()
    prior=load(CACHE/"transfer_oof.pt")
    if prior["key"]!=ds.key:raise ValueError("Cohort mismatch")
    for c in (1,0):
        ix=(ds.sites[ds.dev]=="CBIS")==bool(c)
        y=ds.labels()[ix]
        f=ds.folds[ds.dev][ix]
        base=prior["scores"].numpy()[ix]
        blocks=[read(ds,name+".pt",c)["z"].numpy() for name in
                ("ridge-0.2","logit_heads","layer_heads","local_frame","contrast_heads","region_heads")]
        x=np.column_stack(blocks)
        z=np.empty((len(y),3))
        for j in range(5):
            z[f==j]=boost(x,y,f!=j)[f==j]
        print("CBIS" if c else "CMMD",choose(y,f,base,z))

if __name__=="__main__":run()
