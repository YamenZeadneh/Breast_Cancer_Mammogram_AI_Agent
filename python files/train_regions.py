"""Cross-fitted localization using only development boxes, never as input features."""
import numpy as np,json,torch
from torch import nn
from merged_data import Dataset,CACHE,OUT,vc
from region_features import location
from source_heads import ridge
from precision_heads import logistic

def labels(ds):
    inputs=vc.mf.cv.table(OUT/"cv_input.csv")
    annotations=vc.mf.cv.table(OUT/"cv_output.csv")
    boxes=np.zeros((len(ds.cbis),26,13),dtype=np.float32)
    for i,r in enumerate(ds.cbis):
        if not ds.dev[i]:continue
        meta=inputs[r["ID"]]
        w,h=int(meta["Columns"]),int(meta["Rows"])
        for entry in json.loads(annotations[r["ID"]]["annotated_findings"]):
            if entry.get("localization_verified",True) and entry.get("bbox_xyxy"):
                x,y,u,v=entry["bbox_xyxy"]
                boxes[i,int(y*26/h):int(np.ceil(v*26/h)),int(x*13/w):int(np.ceil(u*13/w))]=1.
    return torch.from_numpy(boxes.reshape(len(boxes),-1))

def network(lesion=False):
    if lesion:
        return nn.Sequential(nn.Linear(768,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,3))
    return nn.Sequential(nn.Linear(768,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.2),nn.Linear(96,1))

def train(grid,labels,idx,device):
    torch.manual_seed(256)
    lesion=labels.dtype==torch.long
    model=network(lesion).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([15.],device=device))
    if lesion:loss=nn.CrossEntropyLoss(weight=torch.tensor([1.,12.,12.],device=device))
    for _ in range(6):
        perm=idx[torch.randperm(len(idx))]
        for a in perm.split(32):
            x=grid[a].float()
            target=labels[a]
            opt.zero_grad(set_to_none=True)
            pred=model(x).squeeze(-1)
            value=loss(pred.transpose(1,2) if lesion else pred,target)
            value.backward()
            opt.step()
    return model.eval()

@torch.inference_mode()
def describe(model,grid):
    features=[]
    for subset in grid.split(32):
        x=subset.to(next(model.parameters()).device,dtype=torch.float32)
        logits=model(x).squeeze(-1)
        if logits.ndim==3:
            logits=logits[:,:,1:].logsumexp(2)-logits[:,:,0]
        parts=[]
        for temp in (.6,1.5):
            w=(logits/temp).softmax(1).unsqueeze(-1)
            parts.append((x*w).sum(1))
        selected=logits.topk(12,dim=1).indices
        parts.append(x.gather(1,selected[:,:,None].expand(-1,-1,x.shape[-1])).amax(1))
        features.append(torch.cat(parts,1).cpu())
    return torch.cat(features)

def run(lesion=False):
    name='lesion' if lesion else 'region'
    torch.set_num_threads(3)
    device="cuda" if torch.cuda.is_available() else "cpu"
    ds=Dataset()
    src=np.load(location(ds),mmap_mode="r")
    ybox=labels(ds).to(device)
    # Only CBIS fitting rows can supervise lesion localization.
    n=len(ds.cbis)
    cbis=torch.as_tensor(np.array(src[:n]),device=device)
    cmmd=torch.as_tensor(np.array(src[n:]))
    valid=np.where(ds.dev[:n] & (ybox.sum(1).cpu().numpy()>0))[0]
    if lesion:
        outcomes=vc.mf.cv.table(OUT/"processed_output.csv")
        ybox=ybox.long()
        for i in valid:
            classes={p=="MALIGNANT" for p in json.loads(outcomes[ds.cbis[i]["ID"]]["pathology"])}
            if len(classes)!=1:
                ybox[i].zero_()
            elif True in classes:
                ybox[i]*=2
        valid=valid[ybox[valid].sum(1).cpu().numpy()>0]
    print("Localization rows",len(valid),flush=True)
    dev=[r for r in ds.rows if r["split"]=="dev"]
    folds=ds.folds[ds.dev]
    sites=ds.sites[ds.dev]
    y=ds.labels()
    stats=[{},{}]
    for k in range(6):
        train_idx=valid[ds.folds[valid]!=k]
        model=train(cbis,ybox,torch.tensor(train_idx,device=device),device)
        print("Fitted localization",k,len(train_idx),flush=True)
        for c,g in [(1,cbis),(0,cmmd)]:
            ix=(sites=="CBIS")==bool(c)
            rows=[r for r,b in zip(dev,ix) if b]
            f=folds[ix]
            keep=ds.dev[:n] if c else ds.dev[n:]
            desc=describe(model,g)
            if k==5:
                if c:final=desc
                else:final=torch.cat([final,desc])
            z=desc[keep]
            for part in ("region","peak","wide","top"):
                a=region(z,part)
                for solver in ("logit","ridge"):
                    args=(a,rows,f!=k,y[ix][f!=k])
                    pred,head=logistic(*args) if solver=="logit" else ridge(*args,.2)
                    slot=stats[c].setdefault((part,solver),dict(scores=np.zeros(len(f))))
                    slot["scores"][f==k]=pred[f==k]
                    if k==5:slot["model"]=dict(head,source=name+"_0",part=part,solver=solver)
    blocks=[]
    for values in stats:
        blocks.append(dict(models=[v["model"] for v in values.values()],z=torch.from_numpy(np.column_stack([v["scores"] for v in values.values()]))))
    torch.save(final,ds.path(name+"_0"))
    torch.save(dict(key=ds.key,branches=blocks,detector=model.cpu().state_dict()),CACHE/(name+"_heads.pt"))

def region(x,part):
    if part=="region":return x
    return x.chunk(3,1)[("peak","wide","top").index(part)]

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--lesion",action="store_true")
    run(parser.parse_args().lesion)
