"""Research-only breast-level linear heads. No cancer or pathology labels."""
import json
from collections import Counter
import torch
from torch import nn
from torch.nn import functional as F

import train_computer_vision as cv

OUT = cv.MODEL.parent
HEADS = {"Density":list("ABCD"), "BIRADS":list("12345"),
         "Masses":["absent","present"], "Calcifications":["absent","present"]}


def features(row, side):
    scores = json.loads(row["Images_Description"])
    age = row["Patience_Age"]
    values = {"age":float(age or 0), "age_missing":float(not age)}
    for prefix, breast in (("same",side),("opposite","R" if side=="L" else "L")):
        for view in ("CC","MLO"):
            data = scores[breast+"-"+view]
            for kind in ("density_scores","finding_scores"):
                for name, value in data[kind].items():
                    values[f"{prefix}/{view}/{kind}/{name}"] = float(value)
    return values


def targets(row, side):
    result = [HEADS[k].index(row[side+"_"+k]) for k in ("Density","BIRADS")]
    for name in ("Masses","Calcifications"):
        result.append(int(any(f["view"].startswith(side+"-") for f in json.loads(row[name]))))
    return result


def dataset(inputs, labels):
    if inputs.keys() != labels.keys():
        raise ValueError("Input and output IDs do not match")
    if Counter(r["split"] for r in inputs.values()) .keys() != {"ml","validation","test"}:
        raise ValueError("Missing or invalid partition")
    schema = sorted(features(next(r for r in inputs.values() if r["split"]=="ml"),"L"))
    xs, ys, splits = [], [], []
    for key, row in inputs.items():
        for side in ("L","R"):
            values = features(row, side)
            if sorted(values) != schema:
                raise ValueError("Inconsistent CV scores")
            xs.append([values[k] for k in schema])
            ys.append(targets(labels[key],side))
            splits.append(row["split"])
    x, y = torch.tensor(xs), torch.tensor(ys)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite features")
    masks = {s:torch.tensor([a==s for a in splits]) for s in set(splits)}
    return schema,x,y,masks


def fit(inputs, labels, destination, epochs=150):
    schema,x,y,masks = dataset(inputs,labels)
    train,val,test = (masks[s] for s in ("ml","validation","test"))
    mean = x[train].mean(0)
    std = x[train].std(0).clamp_min(1e-4)
    x = (x-mean)/std
    torch.manual_seed(42)
    widths = [len(v) for v in HEADS.values()]
    model = nn.Linear(len(schema),sum(widths))
    optim = torch.optim.AdamW(model.parameters(),lr=0.02,weight_decay=0.1)
    counts = [torch.bincount(y[train,j],minlength=w) for j,w in enumerate(widths)]
    weights = [c.float().clamp_min(1).rsqrt() for c in counts]

    def loss(mask, weighted=False):
        parts = model(x[mask]).split(widths,dim=1)
        return sum(F.cross_entropy(pred,y[mask,j],weight=weights[j] if weighted else None)
                   for j,pred in enumerate(parts))

    best = float("inf")
    state = None
    for epoch in cv.track(range(1,epochs+1), "ML epochs"):
        optim.zero_grad()
        loss(train, True).backward()
        optim.step()
        with torch.no_grad():
            score = loss(val).item()
        if score < best:
            best, chosen = score, epoch
            state = {k:v.detach().clone() for k,v in model.state_dict().items()}
        elif state is not None and epoch-chosen >= 15:
            break
    if state is None:
        raise ValueError("No valid model")
    model.load_state_dict(state)
    with torch.inference_mode():
        logits = model(x[test]).split(widths,dim=1)
        metrics = {}
        for j,(name,pred) in enumerate(zip(HEADS,logits)):
            result = pred.argmax(1)
            actual = y[test,j]
            w = widths[j]
            matrix = torch.bincount(actual*w+result,minlength=w*w).reshape(w,w)
            metrics[name] = dict(confusion=matrix.tolist(), correct=int((result==actual).sum()),
                                 total=len(actual), training_counts=counts[j].tolist())
    ck = dict(architecture="breast_linear_v1",state_dict=state,features=schema,mean=mean,std=std,
              heads=HEADS,epoch=chosen,validation_loss=best,test_metrics=metrics,
              study_ids={s:[k for k,r in inputs.items() if r["split"]==s] for s in masks},
              research_only=True)
    tmp = destination.with_suffix(".pth.tmp")
    try:
        torch.save(ck,tmp)
        model.load_state_dict(torch.load(tmp,map_location="cpu",weights_only=True)["state_dict"])
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    from rich.table import Table
    report = Table(title=f"Test results  |  {int(test.sum())//2} studies", header_style="bold cyan")
    report.add_column("Target")
    report.add_column("Correct", justify="right")
    report.add_column("Accuracy", justify="right")
    for name, row in metrics.items():
        report.add_row(name, f"{row['correct']}/{row['total']}", f"{row['correct']/row['total']:.1%}")
    cv.console.print(report)
    cv.console.print(f"[green]Saved {destination.name}[/]  Best epoch {chosen}")


if __name__ == "__main__":
    from computer_vision import manifest, finish_training
    partitions = cv.table(OUT/"study_partitions.csv")
    cohort = next(iter(partitions.values()))["cohort"]
    inputs = cv.table(OUT/"processed_input.csv")
    expected = {str(i):e["split"] for i,e in manifest(cohort).items() if e["split"]!="cv"}
    if {k:r.get("split") for k,r in inputs.items()} != expected:
        raise SystemExit("Stale ML tables. Run Model_Preparation.sh first.")
    torch.set_num_threads(1)
    fit(inputs,cv.table(OUT/"processed_output.csv"),OUT/"ML.pth")

    finish_training()
