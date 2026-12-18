"""Transfer NYU GMIC global and local encoders to project PNGs, with custom pooling."""
import torch,numpy as np,hashlib
from torch.nn import functional as F
from torchvision.models import resnet18
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from merged_data import Dataset,OUT,CACHE
BASE=OUT.parent/"Datasets/Sources/local/independent"
SHA="3b792e6de22fdccd34a43b4c1cc87a94f5f4fa8aed42722dce4e4badac347991"

def read(path):
    with Image.open(path) as im:
        x=np.asarray(im.convert("F").resize((960,1472),Image.Resampling.BILINEAR))
    if x[:,:480].mean()<x[:,480:].mean():x=x[:,::-1]
    return (x-x.mean())/max(float(x.std()),1.)

class Mammogram:
    def __init__(self,device):
        p=BASE/"gmic.p"
        if hashlib.sha256(p.read_bytes()).hexdigest()!=SHA:raise ValueError("Unexpected GMIC weights")
        w=torch.load(p,map_location="cpu",weights_only=True)
        local=resnet18(weights=None)
        local.fc=torch.nn.Identity()
        local.load_state_dict({k[len("dn_resnet."):]:v for k,v in w.items() if k.startswith("dn_resnet.")})
        self.local=local.eval().to(device)
        self.w={k[7:]:v.to(device) for k,v in w.items() if k.startswith("ds_net.")}
        self.saliency=w["left_postprocess_net.gn_conv_last.weight"].to(device)
        self.device=device

    @torch.inference_mode()
    def encode(self,arrays):
        x=torch.tensor(np.stack(arrays),device=self.device)[:,None]
        w=self.w
        def norm(a,k):
            return F.relu(F.batch_norm(a,w[k+".running_mean"],w[k+".running_var"],w[k+".weight"],w[k+".bias"]))
        with torch.autocast(device_type=x.device.type,enabled=x.is_cuda):
            h=F.max_pool2d(F.conv2d(x,w["first_conv.weight"],stride=2,padding=3),3,2)
            for i in range(5):
                for j in range(2):
                    k=f"layer_list.{i}.{j}."
                    stride=2 if i and not j else 1
                    a=norm(h,k+"bn1")
                    skip=F.conv2d(a,w[k+"downsample.0.weight"],stride=stride) if not j else h
                    b=F.conv2d(a,w[k+"conv1.weight"],stride=stride,padding=1)
                    h=skip+F.conv2d(norm(b,k+"bn2"),w[k+"conv2.weight"],padding=1)
            h=norm(h,"final_bn").float()
            attn=F.conv2d(h,self.saliency).float()
            result=[h.mean((2,3)),h.amax((2,3)),h.std((2,3))]
            for c in (0,1):
                prob=attn[:,c].flatten(1).softmax(1)
                result.append((h.flatten(2)*prob[:,None]).sum(2))
            peaks=F.avg_pool2d(attn.sigmoid(),3,1,1).flatten(2).argmax(2)
            patches=[]
            for i,centers in enumerate(peaks.tolist()):
                for value in centers:
                    y,u=divmod(value,h.shape[-1])
                    y=max(0,min(x.shape[2]-256,y*64-96))
                    u=max(0,min(x.shape[3]-256,u*64-96))
                    patches.append(x[i,:,y:y+256,u:u+256])
            crops=torch.stack(patches).expand(-1,3,-1,-1)
            local=self.local(crops).float().reshape(len(x),-1)
            return torch.cat(result+[local],1).cpu()

if __name__=="__main__":
    torch.set_num_threads(3)
    ds=Dataset()
    net=Mammogram("cuda" if torch.cuda.is_available() else "cpu")
    def checked(r):
        p=OUT.parent/r["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r["digest"]:raise ValueError(p)
        return read(p)
    out=[]
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(ds.rows),4):
            z=net.encode(list(pool.map(checked,ds.rows[i:i+4])))
            if not z.isfinite().all():raise ValueError(i)
            if i%400==0:print(i,z.shape,flush=True)
            out.append(z)
    torch.save(torch.cat(out),ds.path("mammo_0"))
