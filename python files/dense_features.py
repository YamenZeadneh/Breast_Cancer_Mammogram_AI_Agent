"""Additional frozen backbones. No target fields or ROI masks enter extraction."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import densenet121, DenseNet121_Weights, convnext_tiny, ConvNeXt_Tiny_Weights
from PIL import Image
import malignancy_features as mf

WEIGHT = mf.PRETRAINED.parent / "densenet121-a639ec97.pth"


CONV_WEIGHT = WEIGHT.parent / ConvNeXt_Tiny_Weights.DEFAULT.url.split("/")[-1]


def backbone(device,conv=False):
    torch.hub.set_dir(str(WEIGHT.parents[1]))
    if conv:
        if CONV_WEIGHT.exists() and not hashlib.sha256(CONV_WEIGHT.read_bytes()).hexdigest().startswith(CONV_WEIGHT.stem.split("-")[-1]):
            raise ValueError("ConvNeXt weights do not match")
        return convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features.eval().to(device,memory_format=torch.channels_last)
    if WEIGHT.exists() and not hashlib.sha256(WEIGHT.read_bytes()).hexdigest().startswith("a639ec97"):
        raise ValueError("DenseNet weights do not match")
    return densenet121(weights=DenseNet121_Weights.DEFAULT).features.eval().to(device,memory_format=torch.channels_last)


def read(p):
    with Image.open(p) as im:
        if im.mode not in ("I;16","I"):
            raise ValueError("Expected processed 16-bit PNG")
        return np.asarray(im.convert("F").resize((512,1024),Image.Resampling.BILINEAR),dtype=np.float32)/65535


@torch.inference_mode()
def encode(net,arrays,device,flip=False,conv=False):
    x=torch.tensor(np.stack(arrays),device=device).unsqueeze(1)
    if conv:
        x=F.interpolate(x,(768,384),mode="bilinear",align_corners=False)
    if flip:
        x=x.flip(-1)
    mean=x.new_tensor([.485,.456,.406]).view(1,3,1,1)
    std=x.new_tensor([.229,.224,.225]).view(1,3,1,1)
    x=((x-mean)/std).contiguous(memory_format=torch.channels_last)
    with torch.autocast(device_type=device,enabled=device=="cuda"):
        z=net(x).float().flatten(2)
        if not conv:
            z=z.relu()
    return torch.cat([z.mean(2),z.std(2),z.amax(2)],1).cpu()


def extract(cpu=False,flip=False,conv=False):
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() and not cpu else "cpu"
    rows=mf.rows()
    net=backbone(device,conv)
    h=hashlib.sha256((CONV_WEIGHT if conv else WEIGHT).read_bytes()).hexdigest()
    key=mf.fingerprint(rows)
    mf.CACHE.mkdir(exist_ok=True)
    source="denseFlip1024" if flip else "dense1024"
    if conv:
        source="convFlip768" if flip else "conv768"
    dest=mf.CACHE/f"{source}_{key[:12]}_{h[:12]}.pt"
    if dest.exists():
        return dest
    def checked(r):
        p=mf.path(r)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=json.loads(p.with_suffix(".json").read_text())["png"]:
            raise ValueError(f"PNG mismatch {p}")
        return read(p)
    batches=[]
    with ThreadPoolExecutor(3) as pool:
        for start in mf.cv.track(range(0,len(rows),6),source):
            chunk=list(pool.map(checked,rows[start:start+6]))
            batches.append(encode(net,chunk,device,flip,conv))
            if not mf.cv.console.is_terminal and start%300==0:
                print(start,len(rows),flush=True)
    features=torch.cat(batches)
    if not features.isfinite().all():
        raise ValueError("Nonfinite features")
    tmp=dest.with_suffix(".tmp")
    torch.save(dict(key=key,weights=h,features=features),tmp)
    tmp.replace(dest)
    return dest


if __name__=="__main__":
    import sys
    print(extract(flip='--flip' in sys.argv,conv='--conv' in sys.argv))
