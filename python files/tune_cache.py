"""Cache frozen prefix activations, not labels or predictions."""
import hashlib,numpy as np,torch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from merged_data import Dataset,vc,CACHE,OUT

def path(ds):
    return CACHE/f"prefix11-{ds.key[:16]}.npy"

def image(p):
    with Image.open(p) as im:
        a=np.array(im.convert("F").resize((224,448),Image.Resampling.BICUBIC))/65535.
    return a if a[:,:112].mean()>a[:,112:].mean() else np.fliplr(a)

def extract():
    ds=Dataset()
    target=path(ds)
    tmp=target.with_suffix(".tmp")
    x=np.lib.format.open_memmap(tmp,mode="w+",dtype="float16",shape=(len(ds.rows),513,384))
    net=vc.vit.load("cuda" if torch.cuda.is_available() else "cpu")
    def checked(row):
        p=OUT.parent/row["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=row["digest"]:raise ValueError(p)
        return image(p)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(ds.rows),12):
            a=list(pool.map(checked,ds.rows[start:start+12]))
            h=vc.vit.encode(net,a,prefix_only=True)
            if not h.isfinite().all():raise ValueError(start)
            x[start:start+len(a)]=h.numpy()
            if start%600==0:print(start,flush=True)
    x.flush()
    del x
    tmp.replace(target)
    print("Complete",len(ds.rows))
if __name__=="__main__":
    torch.set_num_threads(3)
    extract()
