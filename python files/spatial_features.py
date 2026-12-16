"""Local feature grid from frozen EfficientNet. Inputs are processed images only."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from PIL import Image
import malignancy_features as mf


def read(p):
    with Image.open(p) as im:
        return np.asarray(im.convert("F").resize((512,1024),Image.Resampling.BILINEAR),dtype=np.float32)/65535


@torch.inference_mode()
def encode(net,arrays,device):
    x=torch.tensor(np.stack(arrays),device=device).unsqueeze(1)
    with torch.autocast(device_type=device,enabled=device=="cuda"):
        z=(x-net.mean)/net.std
        for i,block in enumerate(net.encoder):
            z=block(z)
            if i==5:
                mid=torch.nn.functional.avg_pool2d(z,2)
            if i==7:
                late=z
        grid=torch.cat([mid,late,z],1).float()
    return grid.permute(0,2,3,1).contiguous().half().cpu()


def location(rows):
    return mf.CACHE/("local_grid_"+mf.fingerprint(rows)[:12])


def extract(cpu=False):
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() and not cpu else "cpu"
    rows=mf.rows()
    net=mf.cv.build_model(2,pretrained=True).to(device,memory_format=torch.channels_last).eval()
    folder=location(rows)
    folder.mkdir(parents=True,exist_ok=True)
    def checked(r):
        p=mf.path(r)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=__import__('json').loads(p.with_suffix(".json").read_text())["png"]:
            raise ValueError("Invalid PNG")
        return read(p)
    with ThreadPoolExecutor(3) as pool:
        for start in mf.cv.track(range(0,len(rows),6),"Spatial features"):
            batch=rows[start:start+6]
            if all((folder/(r["ID"]+".pt")).exists() for r in batch):
                continue
            z=encode(net,list(pool.map(checked,batch)),device)
            if not z.isfinite().all():
                raise ValueError("Nonfinite features")
            for r,v in zip(batch,z):
                dest=folder/(r["ID"]+".pt")
                tmp=dest.with_suffix(".tmp")
                torch.save(v.clone(),tmp)
                tmp.replace(dest)
            if not mf.cv.console.is_terminal and start%300==0:
                print(start,len(rows),flush=True)


if __name__=="__main__":
    extract()
