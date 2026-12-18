"""Image-only foreground framing for the cross-source experiment."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from merged_data import Dataset,CACHE,OUT,vc

def frame(path):
    with Image.open(path) as im:
        x=np.asarray(im,dtype=np.float32)
    sub=x[::4,::4]
    low,high=np.percentile(sub,[5,98])
    lab,n=ndimage.label(sub>low+.19*(high-low))
    if n:
        area=np.bincount(lab.ravel())[1:]
        j=int(area.argmax())
        ys,xs=ndimage.find_objects(lab)[j]
        if area[j]>.035*sub.size and ys.stop-ys.start>.2*len(sub):
            pad=32
            x=x[max(0,ys.start*4-pad):ys.stop*4+pad,max(0,xs.start*4-pad):xs.stop*4+pad]
    hi=np.percentile(x[::3,::3],99.7)
    x=np.clip((x-np.float32(low))/np.float32(max(hi-low,1.)),0.,1.)
    return np.asarray(Image.fromarray(x).resize((448,728),Image.Resampling.BICUBIC),dtype=np.float32)

def encode(net,images):
    return (vc.vit.encode(net,images)+vc.vit.encode(net,images,True))*.5

def texture_encode(net,images):
    # Orient higher tissue mass to the left, without assuming a DICOM side convention.
    views=[x if x[:,:224].mean()>=x[:,224:].mean() else np.fliplr(x) for x in images]
    return vc.vit.encode(net,views,detail=True)

def extract(texture=False):
    ds=Dataset()
    net=vc.vit.load("cuda" if torch.cuda.is_available() else "cpu",texture)
    tag="texture-v1" if texture else "frame-v1"
    def read(r):
        p=OUT.parent/r["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r["digest"]:raise ValueError(p)
        return frame(p)
    chunks=[]
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(ds.rows),240):
            dst=CACHE/f"{tag}-{ds.key[:16]}-{start}.pt"
            if not dst.exists():
                out=[]
                rows=ds.rows[start:start+240]
                for i in range(0,len(rows),6):
                    images=list(pool.map(read,rows[i:i+6]))
                    out.append(texture_encode(net,images) if texture else encode(net,images))
                features=torch.cat(out)
                if not features.isfinite().all():raise ValueError("Invalid encoding")
                tmp=dst.with_suffix(".tmp")
                torch.save(features,tmp)
                tmp.replace(dst)
            chunks.append(torch.load(dst,weights_only=True,map_location="cpu"))
            print(start+len(chunks[-1]),flush=True)
    allx=torch.cat(chunks)
    if len(allx)!=len(ds.rows):raise ValueError("Incomplete")
    target=ds.path("texture_0" if texture else "focus_0")
    tmp=target.with_suffix(".tmp")
    torch.save(allx,tmp)
    tmp.replace(target)

if __name__=="__main__":
    torch.set_num_threads(3)
    import sys
    extract("--texture" in sys.argv)
