"""Pixel-only multiscale patch proposals and frozen ViT-S descriptors."""
import hashlib,io,json,sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter,label
import torch
from merged_data import Dataset,CACHE,OUT,vc
from cdd_download import BASE

def patches(row):
    path=OUT.parent/row["path"]
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=row["digest"]:raise ValueError(path)
    with Image.open(io.BytesIO(data)) as im:
        x=np.asarray(im.convert("F"),dtype=np.float32)/65535
    # Ignore disconnected labels and the air/tissue boundary.
    sm=x[::4,::4]
    low,high=np.percentile(sm,[3,99.5])
    lab,n=label(sm>low+.12*(high-low))
    if not n:raise ValueError("No tissue "+str(path))
    mask=lab==1+np.bincount(lab.ravel())[1:].argmax()
    tissue=uniform_filter(mask.astype(np.float32),11)>.97
    if not tissue.any():tissue=mask
    # Two bright-detail clusters and two wider local density changes.
    fine=np.maximum(x-uniform_filter(x,5),0).clip(0,.15)
    peaks=uniform_filter((fine*fine).reshape(x.shape),5)[::4,::4]
    small=uniform_filter(peaks,9)
    wide=uniform_filter(sm,5)-uniform_filter(sm,21)
    centers=[]
    views=[]
    for response,size in [(small,140),(wide,252)]:
        valid=tissue.copy()
        for _ in range(2):
            if not valid.any():valid=tissue.copy()
            i,j=np.unravel_index(np.where(valid,response,-np.inf).argmax(),valid.shape)
            valid[max(0,i-24):i+25,max(0,j-24):j+25]=False
            y=max(0,min(4*i-size//2,x.shape[0]-size))
            u=max(0,min(4*j-size//2,x.shape[1]-size))
            patch=x[y:y+size,u:u+size]
            centers.append([u/x.shape[1],y/x.shape[0],(u+patch.shape[1])/x.shape[1],(y+patch.shape[0])/x.shape[0]])
            views.append(np.asarray(Image.fromarray(patch).resize((196,196),Image.Resampling.BICUBIC)))
    return views,centers

def extract(rows,tag):
    key=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    net=vc.vit.load("cuda" if torch.cuda.is_available() else "cpu")
    folder=CACHE/"small-v1"
    folder.mkdir(exist_ok=True)
    print(tag,len(rows),net["cls_token"].device)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0,len(rows),128):
            dst=folder/f"{tag}-{key[:16]}-{start}.pt"
            if dst.exists():continue
            boxes=[]; vec=[]
            batch=rows[start:start+128]
            items=pool.map(patches,batch)
            for i in range(0,len(batch),8):
                images=[]
                for _ in batch[i:i+8]:
                    a,b=next(items)
                    images.extend(a)
                    boxes.append(b)
                z=vc.vit.encode(net,images,detail=True).reshape(-1,4,3,4,384)
                vec.append(z[:,:,1:,:2].flatten(2).half())
            x=torch.cat(vec)
            if not x.isfinite().all():raise ValueError("Invalid descriptors")
            tmp=dst.with_suffix(".tmp")
            torch.save(dict(key=key,x=x,boxes=torch.tensor(boxes)),tmp)
            tmp.replace(dst)
            print(tag,start+len(batch),flush=True)

def read(rows,tag):
    key=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    blocks=[torch.load(CACHE/"small-v1"/f"{tag}-{key[:16]}-{i}.pt",weights_only=True,map_location="cpu") for i in range(0,len(rows),128)]
    if any(b["key"]!=key for b in blocks):raise ValueError("Changed manifest")
    return torch.cat([b["x"] for b in blocks]).float(),torch.cat([b["boxes"] for b in blocks])

def external(tag):
    from mammo_transfer import BASE as transfer_base
    folder=transfer_base/"mias_png" if tag=="mias" else BASE
    rows=json.loads((folder/"cases.json").read_text())
    return [dict(path=(folder/(r["name"]+".png")).relative_to(OUT.parent).as_posix(),digest=r["digest"]) for r in rows]

if __name__=="__main__":
    torch.set_num_threads(3)
    for tag in sys.argv[1:]:
        rows=[r for r in Dataset().rows if r["split"]=="dev"] if tag=="dev" else external(tag)
        extract(rows,tag)
