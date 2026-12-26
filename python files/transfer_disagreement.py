"""Explore model disagreement on development predictions only."""
from transfer_kernel_trial import Dataset,load,CACHE,choose
from precision_select import read,logistic_stack
import torch,numpy as np

def run():
    torch.set_num_threads(3)
    ds=Dataset()
    base=load(CACHE/"transfer_oof.pt")
    assert base["key"]==ds.key
    for c in (1,0):
        ix=(ds.sites[ds.dev]=="CBIS")==bool(c)
        y=ds.labels()[ix]
        f=ds.folds[ds.dev][ix]
        ref=base["scores"].numpy()[ix]
        features=[]
        for name in ["ridge-0.2","logit_heads","contrast_heads","layer_heads","region_heads","local_frame"]:
            z=read(ds,name+".pt",c)["z"].numpy()
            z=z/np.maximum(z.std(0),1e-6)
            features.extend([z.mean(1),z.std(1),np.mean(z>=0,1)])
        x=np.column_stack(features)
        x=(x-x.mean(0))/np.maximum(x.std(0),1e-6)
        a=x[:,::3]
        b=x[:,1::3]
        z=np.column_stack([x,a*b,a*a,(a-a.mean(1,keepdims=True))**2])
        pred=np.column_stack([logistic_stack(z,y,f,t)[0] for t in (.01,.05,.2)])
        print("CBIS" if c else "CMMD",choose(y,f,ref,pred))

if __name__=="__main__":run()
