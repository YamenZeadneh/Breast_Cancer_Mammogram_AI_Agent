"""Auxiliary localization with training boxes only. Predict from unannotated grids."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import spatial_features as sf
import malignancy_features as mf
import breast_ensemble as be
from train_malignancy import targets,report,auc,combine

DEST=mf.OUT/"spatial_candidate.pth"


def reduce_grid(grid):
    return grid.float().reshape(-1,16,2,8,2,1712).mean((2,4)).reshape(-1,128,1712)


def load_grid(rows,device):
    folder=sf.location(rows)
    result=torch.empty((len(rows),128,1712),dtype=torch.float16,device=device)
    for i in mf.cv.track(range(0,len(rows),12),"Loading grids"):
        batch=[torch.load(folder/(r["ID"]+".pt"),map_location="cpu",weights_only=True) for r in rows[i:i+12]]
        result[i:i+len(batch)]=reduce_grid(torch.stack(batch).to(device))
    return result


def train_boxes(rows):
    inputs=mf.cv.table(mf.OUT/"cv_input.csv")
    labels=mf.cv.table(mf.OUT/"cv_output.csv")
    boxes=np.zeros((len(rows),16,8),np.float32)
    for i,r in enumerate(rows):
        if r["split"]!="training":
            continue
        entry=inputs[r["ID"]]
        w,h=int(entry["Columns"]),int(entry["Rows"])
        for ann in json.loads(labels[r["ID"]]["annotated_findings"]):
            if ann.get("localization_verified",True) and ann["bbox_xyxy"]:
                x,y,u,v=ann["bbox_xyxy"]
                boxes[i,int(y*16/h):int(np.ceil(v*16/h)),int(x*8/w):int(np.ceil(u*8/w))]=1
    return torch.from_numpy(boxes.reshape(len(rows),128))


class LocalHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(1712,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.35))
        self.attention=nn.Linear(96,1)
        self.output=nn.Linear(192,1)

    def forward(self,x):
        h=self.project(x)
        loc=self.attention(h).squeeze(-1)
        focus=(h*loc.softmax(1).unsqueeze(-1)).sum(1)
        return self.output(torch.cat([focus,h.mean(1)],1)).flatten(),loc


def normalize(x,mean,std):
    return ((x.float()-mean)/std).clamp(-5,5)


@torch.no_grad()
def infer(model,x,mean,std):
    model.eval()
    return torch.cat([model(normalize(z,mean,std))[0] for z in x.split(32)])


def fit_one(x,y,boxes,inside,seed):
    torch.manual_seed(seed)
    device=x.device
    ids=torch.where(inside)[0]
    sub=x[ids,::13,:].float()
    std,mean=torch.std_mean(sub,dim=(0,1))
    std=std.clamp_min(1e-4)
    del sub
    net=LocalHead().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.03)
    weights=[]
    for epoch in range(10):
        net.train()
        for batch in ids[torch.randperm(len(ids),device=device)].split(48):
            a=normalize(x[batch],mean,std)
            a=F.dropout(a,.15,True)
            logits,loc=net(a)
            mask=boxes[batch]
            valid=mask.sum(1)>0
            positive=-(loc.log_softmax(1)*mask).sum(1)/mask.sum(1).clamp_min(1)
            loss=F.binary_cross_entropy_with_logits(logits,y[batch])+0.55*(positive*valid).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2)
            opt.step()
        if epoch in (4,6,9):
            weights.append({k:v.detach().clone() for k,v in net.state_dict().items()})
    net.load_state_dict({k:torch.stack([w[k] for w in weights]).mean(0) for k in weights[0]})
    pred=infer(net,x,mean,std)
    return pred.cpu(),dict(weights=net.cpu().state_dict(),mean=mean.cpu(),std=std.cpu())


def train():
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() else "cpu"
    rows=mf.rows()
    x=load_grid(rows,device)
    boxes=train_boxes(rows).to(device)
    idx=np.array([r["split"]=="training" for r in rows])
    va=np.array([r["split"]=="validation" for r in rows])
    y=targets(rows,"training")
    val=targets(rows,"validation")
    labels=torch.zeros(len(rows),device=device)
    labels[idx]=torch.tensor(y,device=device,dtype=torch.float32)
    fold=np.array([r["fold"] for r in rows])
    pooled=torch.zeros(len(rows))
    learned=[]
    for f in ("0","1","2","3","4","all"):
        inside=torch.tensor(idx&(fold!=f),device=device)
        score,model=fit_one(x,labels,boxes,inside,42)
        pred=combine(score[:,None],rows).flatten()
        if f=="all":
            pooled[~idx]=pred[~idx]
            learned.append(model)
        else:
            pooled[fold==f]=pred[fold==f]
        print(f,"val AUC",auc(val,pred.numpy()[va]),flush=True)
    s=pooled.numpy()
    print("OOF",auc(y,s[idx]),"val",auc(val,s[va]),flush=True)
    torch.save(dict(models=learned,source_key=mf.fingerprint(rows),dev_scores=pooled[idx|va]),DEST)


if __name__=="__main__":
    train()
    import computer_vision
    computer_vision.finish_training()
