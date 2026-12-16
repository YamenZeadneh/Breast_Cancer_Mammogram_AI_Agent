"""CBIS-DDSM image-level malignancy research classifier."""
import json
import torch
import train_computer_vision as cv


def fit(inputs,targets,dest,epochs):
    """Predict any annotated malignancy in one image. Not a screening model."""
    xs,ys,roles=[],[],[]
    schema=None
    for i,row in inputs.items():
        if (row["patient_id"],row["view"])!=(targets[i]["patient_id"],targets[i]["view"]):
            raise ValueError("Invalid feature and target pairing")
        scores=json.loads(row["Images_Description"])
        features={group+"/"+k:v for group in ("density_scores","finding_scores") for k,v in scores[group].items()}
        if schema is None:
            schema=sorted(features)
        if sorted(features)!=schema:
            raise ValueError("Inconsistent score schema")
        xs.append([features[k] for k in schema])
        ys.append(int(targets[i]["malignant"]))
        roles.append(row["split"])
    x,y=torch.tensor(xs,dtype=torch.float32),torch.tensor(ys)
    train,val,test=[torch.tensor([s==role for s in roles]) for role in ("training","validation","test")]
    mean=x[train].mean(0)
    std=x[train].std(0,unbiased=False).clamp_min(1e-4)
    x=(x-mean)/std
    torch.manual_seed(42)
    model=torch.nn.Linear(len(schema),2)
    opt=torch.optim.AdamW(model.parameters(),lr=.02)
    loss=torch.nn.CrossEntropyLoss()
    best=float("inf")
    for epoch in cv.track(range(1,epochs+1),"ML epochs"):
        opt.zero_grad()
        loss(model(x[train]),y[train]).backward()
        opt.step()
        with torch.no_grad():
            score=loss(model(x[val]),y[val]).item()
            if score<best:
                best,chosen=score,epoch
                state={k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    with torch.no_grad():
        predicted=model(x[test]).argmax(1)
        cm=torch.bincount(2*y[test]+predicted,minlength=4).reshape(2,2)
    tmp=dest.with_suffix(".tmp")
    torch.save(dict(architecture="cbis_image_linear",state_dict=state,features=schema,mean=mean,std=std,
                    epoch=chosen,classes=["nonmalignant","malignant"],test_confusion=cm.tolist(),
                    research_only=True),tmp)
    torch.load(tmp,map_location="cpu",weights_only=True)
    tmp.replace(dest)
    cv.console.print("CBIS image-level test confusion matrix (actual rows, predicted columns)",cm.tolist())


if __name__=="__main__":
    import sys
    import computer_vision as pipeline
    pipeline.main(["--only","ml",*sys.argv[1:]])
    pipeline.finish_training()
