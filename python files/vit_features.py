"""Frozen ViT-S/14 patch descriptors. No labels or annotations used."""
import sys,hashlib,json
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import malignancy_features as mf
WEIGHT=mf.PRETRAINED.parent/"dinov2_vits14_pretrain.pth"

BIG=WEIGHT.parent/"dinov2_vitb14_pretrain.pth"

def load(device,large=False):
    return torch.load(BIG if large else WEIGHT,map_location=device,weights_only=True)

def read(path,large=False):
    with Image.open(path) as im:
        return np.asarray(im.convert("F").resize((420,840) if large else (364,728),Image.Resampling.BICUBIC),dtype=np.float32)/65535

@torch.inference_mode()
def encode(w,arrays,flip=False,detail=False,grid=False,prefix_only=False):
    x=torch.tensor(np.stack(arrays),device=w["cls_token"].device).unsqueeze(1)
    if detail:
        def smooth(radius):
            width=radius*2+1
            a=F.avg_pool2d(F.pad(x,(radius,radius,0,0),mode="reflect"),(1,width),stride=1)
            return F.avg_pool2d(F.pad(a,(0,0,radius,radius),mode="reflect"),(width,1),stride=1)
        coarse=smooth(20)
        fine=smooth(4)
        x=torch.cat([(x-.46)*1.85, .5+3*(x-coarse), .5+6*(x-fine)],1).clamp(0,1)
    if flip:x=x.flip(-1)
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    x=F.conv2d(x,w["patch_embed.proj.weight"],w["patch_embed.proj.bias"],stride=14)
    b,c,h,t=x.shape
    pos=w["pos_embed"]
    pe=F.interpolate(pos[:,1:].transpose(1,2).reshape(1,c,37,37),scale_factor=((h+.1)/37,(t+.1)/37),mode="bicubic",align_corners=False)
    x=torch.cat([(w["cls_token"]+pos[:,:1]).expand(b,-1,-1),(x+pe).flatten(2).transpose(1,2)],1)
    out=[]
    with torch.autocast(device_type=x.device.type,enabled=x.is_cuda):
        for i in range(12):
            if prefix_only and i==11:return x.half().cpu()
            prefix=f"blocks.{i}."
            def linear(z,name):
                return F.linear(z,w[prefix+name+".weight"],w[prefix+name+".bias"])
            def norm(z,name):
                return F.layer_norm(z,(c,),w[prefix+name+".weight"],w[prefix+name+".bias"],1e-6)
            q,k,v=linear(norm(x,"norm1"),"attn.qkv").reshape(b,-1,3,c//64,64).permute(2,0,3,1,4).unbind()
            z=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,-1,c)
            x=x+linear(z,"attn.proj")*w[prefix+"ls1.gamma"]
            x=x+linear(F.gelu(linear(norm(x,"norm2"),"mlp.fc1")),"mlp.fc2")*w[prefix+"ls2.gamma"]
            if i in (5,8,11):
                z=F.layer_norm(x,(c,),w["norm.weight"],w["norm.bias"],1e-6).float()
                if grid:
                    if i>=8:
                        tokens=z[:,1:].transpose(1,2).reshape(b,c,h,t)
                        out.append(F.avg_pool2d(tokens,2).flatten(2).transpose(1,2))
                    continue
                out.extend([z[:,0],z[:,1:].mean(1),z[:,1:].std(1),z[:,1:].amax(1)])
    if grid:return torch.cat(out,2).half().cpu()
    return torch.cat(out,1).cpu()

def extract(flip=False,large=False,cpu=False,detail=False):
    rows=mf.rows()
    key=mf.fingerprint(rows)
    tag="detail" if detail else "big" if large else "vit"
    dest=mf.CACHE/f"{tag}_{int(flip)}_{key[:12]}.pt"
    if dest.exists():return dest
    device="cuda" if not cpu and torch.cuda.is_available() else "cpu"
    w=load(device,large)
    def checked(r):
        p=mf.path(r)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=json.loads(p.with_suffix(".json").read_text())["png"]:raise ValueError(p)
        return read(p,large or detail)
    batches=[]
    with ThreadPoolExecutor(3) as pool:
        batch=4 if large else 6
        for i in range(0,len(rows),batch):
            feat=encode(w,list(pool.map(checked,rows[i:i+batch])),flip,detail)
            if not feat.isfinite().all():raise ValueError("invalid feature")
            batches.append(feat)
            if i%300==0:print(i,len(rows),flush=True)
    tmp=dest.with_suffix(".tmp")
    torch.save(dict(key=key,features=torch.cat(batches),weights=hashlib.sha256((BIG if large else WEIGHT).read_bytes()).hexdigest()),tmp)
    tmp.replace(dest)
    return dest

if __name__=="__main__":
    print(extract("--flip" in sys.argv,"--large" in sys.argv,detail="--detail" in sys.argv))
