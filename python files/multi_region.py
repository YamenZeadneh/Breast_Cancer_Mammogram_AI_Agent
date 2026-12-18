"""Joint localization and breast classification, patient-grouped out-of-fold logits."""
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from merged_data import Dataset,CACHE
from train_regions import labels
from region_features import location
from train_malignancy import combine,auc

class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(768,128),nn.LayerNorm(128),nn.GELU())
        self.attn=nn.Sequential(nn.Dropout(.25),nn.Linear(128,1))
        self.head=nn.Sequential(nn.LayerNorm(256),nn.Dropout(.45),nn.Linear(256,2))
    def forward(self,x):
        h=self.project(x)
        attn=self.attn(h).squeeze(-1)
        avg=(attn.softmax(1).unsqueeze(-1)*h).sum(1)
        return self.head(torch.cat((avg,h.mean(1)),1)),attn

@torch.inference_mode()
def predict(model,x):
    return torch.cat([model(batch.float())[0].cpu() for batch in x.split(32)])

def train(x,y,sites,boxes,idx,seed):
    device=x.device
    torch.manual_seed(seed)
    model=Joint().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.03)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10)
    mask=(boxes.sum(1)>0).float()
    pos=torch.tensor(15.,device=device)
    weight=torch.ones(len(y),device=device)
    for c in [0,1]:
        group=idx[sites[idx]==c]
        prevalence=y[group].mean()
        weight[sites==c]=torch.where(y[sites==c]>0,.5/prevalence,.5/(1-prevalence))
    for epoch in range(10):
        for batch in idx[torch.randperm(len(idx))].split(48):
            opt.zero_grad(set_to_none=True)
            a=x[batch].float()
            a=a*F.dropout(torch.ones_like(a[:,:1]),.12,training=True)
            logits,roi=model(a)
            cls=logits.gather(1,sites[batch,None]).squeeze(1)
            loc=F.binary_cross_entropy_with_logits(roi,boxes[batch],pos_weight=pos,reduction="none").mean(1)
            loss=F.binary_cross_entropy_with_logits(cls,y[batch],weight=weight[batch])+.7*(loc*mask[batch]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        schedule.step()
    return model.eval()

def run():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    ds=Dataset()
    device="cuda" if torch.cuda.is_available() else "cpu"
    f=ds.folds[ds.dev]
    records=[r for r in ds.rows if r["split"]=="dev"]
    src=np.load(location(ds),mmap_mode="r")
    x=torch.as_tensor(src[ds.dev],device=device)
    boxes=torch.zeros((len(ds.rows),338))
    boxes[:len(ds.cbis)]=labels(ds)
    boxes=boxes[ds.dev].to(device)
    y=ds.labels()
    target=torch.tensor(y,device=device,dtype=torch.float32)
    site=torch.tensor((ds.sites[ds.dev]=="CBIS").astype(int),device=device)
    for seed in [102,206,310]:
        oof=torch.zeros(len(y),2)
        for k in range(6):
            idx=torch.as_tensor(np.where(f!=k)[0],device=device)
            model=train(x,target,site,boxes,idx,seed)
            if k<5:
                oof[f==k]=predict(model,x[f==k])
            print(seed,k,flush=True)
        pooled=combine(oof,records)
        print("OOF ranking",*[auc(y[ix],pooled[ix,c].numpy()) for c in range(2) for ix in [site.cpu().numpy()==c]])
        torch.save(dict(key=ds.key,net=model.cpu().state_dict(),oof=pooled),CACHE/f"multi-{seed}.pt")
def cache():
    torch.set_num_threads(3)
    ds=Dataset()
    device="cuda" if torch.cuda.is_available() else "cpu"
    src=np.load(location(ds),mmap_mode="r")
    nets=[]
    for seed in [102,206,310]:
        saved=torch.load(CACHE/f"multi-{seed}.pt",map_location="cpu",weights_only=True)
        if saved["key"]!=ds.key:raise ValueError("Changed cohort")
        m=Joint()
        m.load_state_dict(saved["net"])
        nets.append(m.eval().to(device))
    batches=[]
    for i in range(0,len(src),48):
        x=torch.as_tensor(np.array(src[i:i+48]),device=device)
        batches.append(sum(predict(m,x) for m in nets)/len(nets))
    torch.save(torch.cat(batches),ds.path("multi_0"))

if __name__=="__main__":
    import sys
    if "--cache" in sys.argv:cache()
    else:run()
