"""Fine-tune ViT-S/14 block 12 with within-fold hard example mining."""
import sys,torch,numpy as np
from torch import nn
from torch.nn import functional as F
from tune_cache import path
from merged_data import Dataset,CACHE,vc
from train_malignancy import combine,auc

class Last(nn.Module):
    def __init__(self,weights):
        super().__init__()
        self.block=nn.ParameterDict({k.replace(".","_"):nn.Parameter(t.clone()) for k,t in weights.items() if k.startswith(("blocks.11.","norm."))})
        self.head=nn.Sequential(nn.LayerNorm(1152),nn.Dropout(.35),nn.Linear(1152,2))
    def forward(self,x):
        b,n,c=x.shape
        w=self.block
        def linear(a,s):
            return F.linear(a,w["blocks_11_"+s+"_weight"],w["blocks_11_"+s+"_bias"])
        def norm(a,s):
            return F.layer_norm(a,(c,),w[s+"_weight"],w[s+"_bias"],1e-6)
        q,k,v=linear(norm(x,"blocks_11_norm1"),"attn_qkv").reshape(b,n,3,6,64).permute(2,0,3,1,4).unbind()
        h=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,c)
        x=x+linear(h,"attn_proj")*w["blocks_11_ls1_gamma"]
        x=x+linear(F.gelu(linear(norm(x,"blocks_11_norm2"),"mlp_fc1")),"mlp_fc2")*w["blocks_11_ls2_gamma"]
        x=norm(x,"norm")
        return self.head(torch.cat((x[:,0],x[:,1:].mean(1),x[:,1:].std(1)),1))

def logits(model,x):
    with torch.autocast(device_type=x.device.type,enabled=x.is_cuda,dtype=torch.bfloat16):
        return model(x.float()).float()

@torch.no_grad()
def predict(net,x):
    return torch.cat([logits(net,part) for part in x.split(24)])

def train(x,y,site,inside,w,epochs,hard):
    torch.manual_seed(190)
    model=Last(w).to(x.device)
    opt=torch.optim.AdamW([dict(params=model.block.parameters(),lr=2.e-5),
                           dict(params=model.head.parameters(),lr=4.e-4)],weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    base=torch.ones_like(y)
    for c in (0,1):
        group=inside[site[inside]==c]
        rate=y[group].mean()
        base[group]=torch.where(y[group]>0,.5/rate,.5/(1-rate))
    weights=base.clone()
    for epoch in range(epochs):
        model.train()
        for ix in inside[torch.randperm(len(inside))].split(24):
            opt.zero_grad(set_to_none=True)
            score=logits(model,x[ix]).gather(1,site[ix,None]).flatten()
            loss=F.binary_cross_entropy_with_logits(score,y[ix],weight=weights[ix])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        sched.step()
        if hard and epoch in (0,2):
            model.eval()
            with torch.no_grad():
                margin=torch.cat([predict(model,x[ix]).gather(1,site[ix,None]).flatten() for ix in inside.split(96)])
                fp=(y[inside]==0)&(margin>=0)
                fn=(y[inside]==1)&(margin<0)
                weights[inside]=base[inside]*(1.+.65*fp.float()+.45*fn.float())
                print("epoch",epoch+1,"hard benign",int(fp.sum()),"missed",int(fn.sum()),flush=True)
    delta=(model.block["blocks_11_attn_qkv_weight"].detach().cpu()-w["blocks.11.attn.qkv.weight"]).norm().item()
    if not delta>0:raise ValueError("Frozen block")
    print("QKV weight change",round(delta,5),flush=True)
    return model.eval()

def run(hard):
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() else "cpu"
    ds=Dataset()
    x=torch.as_tensor(np.load(path(ds),mmap_mode="r")[ds.dev],device=device)
    y=ds.labels()
    f=ds.folds[ds.dev]
    records=[r for r in ds.rows if r["split"]=="dev"]
    site=torch.tensor((ds.sites[ds.dev]=="CBIS").astype(int),device=device)
    target=torch.tensor(y,device=device,dtype=torch.float32)
    w=vc.vit.load("cpu")
    oof=torch.zeros(len(y),2)
    for k in range(6):
        idx=torch.as_tensor(np.where(f!=k)[0],device=device)
        print("fit",k,len(idx),flush=True)
        model=train(x,target,site,idx,w,5,hard)
        if k<5:oof[f==k]=predict(model,x[f==k]).cpu()
        model.cpu()
    pooled=combine(oof,records)
    for c in (0,1):
        ix=site.cpu().numpy()==c
        print("OOF AUC",c,auc(y[ix],pooled[ix,c].numpy()))
    dest=CACHE/("tune_hard.pt" if hard else "tune_plain.pt")
    tmp=dest.with_suffix(".tmp")
    torch.save(dict(key=ds.key,network=model.state_dict(),oof=pooled),tmp)
    tmp.replace(dest)

if __name__=="__main__":run("--plain" not in sys.argv)
