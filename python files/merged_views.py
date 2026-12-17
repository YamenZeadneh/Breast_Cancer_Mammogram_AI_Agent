"""Alternative ridge heads on the two orientations separately."""
import sys,torch
from train_merged import Dataset,CACHE,PAIRS,EXTRA,heads

if __name__=="__main__":
    torch.set_num_threads(4)
    ds=Dataset()
    extra="--extra" in sys.argv
    names=[(k,None) for pair in (EXTRA if extra else PAIRS) for k in pair]
    z,models=heads(ds,names,penalty=3.)
    dest=CACHE/("views_extra_heads.pt" if extra else "views_heads.pt")
    torch.save(dict(key=ds.key,models=models,oof=torch.from_numpy(z)),dest)
