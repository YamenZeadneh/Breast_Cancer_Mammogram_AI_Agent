"""Image-only patch grids. The localization labels are loaded separately during fitting."""
import torch,hashlib,numpy as np
from concurrent.futures import ThreadPoolExecutor
from merged_data import OUT,Dataset,CACHE,vc

def location(ds):return CACHE/("regions-"+ds.key[:16]+".npy")
def encode(net,paths):
    return vc.vit.encode(net,[vc.vit.read(p) for p in paths],grid=True)
if __name__=="__main__":
    torch.set_num_threads(3)
    ds=Dataset()
    path=location(ds)
    tmp=path.with_suffix(".tmp")
    x=np.lib.format.open_memmap(tmp,mode="w+",dtype="float16",shape=(len(ds.rows),338,768))
    net=vc.vit.load("cuda" if torch.cuda.is_available() else "cpu")
    def checked(r):
        p=OUT.parent/r["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r["digest"]:raise ValueError(p)
        return vc.vit.read(p)
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(ds.rows),6):
            views=list(pool.map(checked,ds.rows[start:start+6]))
            z=vc.vit.encode(net,views,grid=True)
            if not z.isfinite().all():raise ValueError(start)
            x[start:start+len(z)]=z.numpy()
            if start%600==0:print(start,flush=True)
    x.flush()
    del x
    tmp.replace(path)
    print(len(ds.rows))
