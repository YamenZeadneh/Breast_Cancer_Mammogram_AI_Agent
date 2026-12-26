"""Development-only cross-fitted regularized discriminant analysis on base model votes."""
import torch,numpy as np
from precision_select import read
from transfer_kernel_trial import Dataset,CACHE,load,choose

def quadratic(x,y,train):
    mean=x[train].mean(0)
    sd=x[train].std(0).clip(min=1e-7)
    z=((x-mean)/sd).clip(-5,5)
    covs=[np.cov(z[train&(y==c)],rowvar=False) for c in (0,1)]
    pooled=sum(covs)/2
    result=[]
    for local in (0,.2,.6):
        for penalty in (.1,1.):
            terms=[]
            for c in (0,1):
                cov=(1-local)*pooled+local*covs[c]+penalty*np.eye(z.shape[1])
                diff=z-z[train&(y==c)].mean(0)
                whitened=np.linalg.solve(np.linalg.cholesky(cov),diff.T)
                terms.append(-.5*(np.linalg.slogdet(cov)[1]+(whitened**2).sum(0)))
            result.append(terms[1]-terms[0])
    return np.column_stack(result)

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
        z=np.empty((len(y),6))
        for j in range(5):
            z[f==j]=quadratic(x,y,f!=j)[f==j]
        print("CBIS" if c else "CMMD",choose(y,f,base,z))

if __name__=="__main__":run()
