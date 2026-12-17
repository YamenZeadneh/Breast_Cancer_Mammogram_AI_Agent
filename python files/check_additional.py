"""Evaluate frozen checkpoints on the previously unused patients, without retraining."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from hybrid import Predictor
import vit_candidate as vc

def cases():
    out=vc.mf.OUT
    rows=json.loads((out/"additional_test/cases.json").read_text())
    main=vc.mf.rows()
    existing={r["patient_id"] for r in main}
    old=[json.loads(vc.mf.path(r).with_suffix(".json").read_text()) for r in main]
    png={r["png"] for r in old}
    source={r["source"] for r in old}
    if len(rows)!=116 or len(set(r["patient_id"] for r in rows))!=32:
        raise ValueError("Incomplete follow-up set")
    for r in rows:
        if r["patient_id"] in existing or r["digest"] in png or r["source"] in source:
            raise ValueError("Follow-up cohort overlap")
        path=(out/r["png"]).resolve()
        if not path.is_relative_to((out/"additional_test").resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=r["digest"]:
            raise ValueError("PNG mismatch")
    # Identical image pixels can have separate pathology records for separate lesions.
    merged={}
    for row in rows:
        r=merged.setdefault(row["digest"],dict(row,pathology=[]))
        if (r["patient_id"],r["view"])!=(row["patient_id"],row["view"]):
            raise ValueError("Identity conflict")
        if not set(row["pathology"]) <= {"BENIGN","BENIGN_WITHOUT_CALLBACK","MALIGNANT"}:
            raise ValueError("Unknown pathology")
        r["pathology"].extend(row["pathology"])
    return list(merged.values())

def evaluate(path,cpu=False):
    rows=cases()
    for row in rows:
        row["split"]="additional_test"
    predictor=Predictor(cpu,path)
    data={k:[] for k in predictor.sources}
    for i in range(0,len(rows),4):
        raw=predictor.features([vc.mf.OUT/r["png"] for r in rows[i:i+4]])
        for k,x in raw.items():data[k].append(x)
    s=vc.score(rows,predictor.state,{k:torch.cat(v) for k,v in data.items()})
    y=np.array([int("MALIGNANT" in r["pathology"]) for r in rows])
    print(path.name,vc.report(y,s,predictor.state["threshold"]))
    unique={}
    for i,r in enumerate(rows):
        unique.setdefault((r["patient_id"],r["view"][0]),[]).append(i)
    breast_y=np.array([y[ix].max() for ix in unique.values()])
    breast_s=np.array([s[ix].mean() for ix in unique.values()])
    print("Breasts",len(unique),vc.report(breast_y,breast_s,predictor.state["threshold"]))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--model",default="hybrid.pth")
    args=p.parse_args()
    torch.set_num_threads(4)
    evaluate(vc.mf.OUT/args.model,args.cpu)
