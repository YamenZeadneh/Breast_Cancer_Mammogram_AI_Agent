"""D1 mixed-label benchmark, excluding duplicate images before patient split."""
import json,hashlib,collections,torch
import vit_candidate as vc
from hybrid import Predictor
ROOT=vc.mf.OUT.parent/"Datasets"/"CMMD"
def key(p):return hashlib.sha256(("cmmd-research-01:"+p).encode()).hexdigest()

def cohort(prefix="D1-"):
    allrows=[row for p in sorted((ROOT/"index").glob("*.json")) for row in json.loads(p.read_text())]
    if len(allrows)!=3744:raise ValueError("Incomplete CMMD")
    counts=collections.Counter(r["digest"] for r in allrows)
    bad={r["patient_id"] for r in allrows if counts[r["digest"]]>1}
    patients=sorted({r["patient_id"] for r in allrows if r["patient_id"].startswith(prefix)}-bad,key=key)
    split={p:("test" if i%5==0 else "dev") for i,p in enumerate(patients)}
    rows=[dict(r,split=split[r["patient_id"]]) for r in allrows if r["patient_id"] in split]
    groups=collections.defaultdict(list)
    for r in rows:groups[r["patient_id"],r["view"][0]].append(r)
    for pair in groups.values():
        if sorted(r["view"][2:] for r in pair)!=["CC","MLO"] or len(set(r["malignant"] for r in pair))!=1:raise ValueError("Invalid views")
    return rows

def extract(d2=False,extra=False):
    rows=cohort("D2-" if d2 else "D1-")
    tag=("extra" if extra else "hybrid")+("-D2" if d2 else "")
    print(collections.Counter(r["split"] for r in rows),flush=True)
    if extra:
        from hybrid import checkpoint
        model=Predictor(checkpoint=checkpoint("blend"))
        model.sources=[k for k in model.sources if k.startswith(("big","detail"))]
    else:
        model=Predictor()
    for start in range(0,len(rows),120):
        dest=ROOT/f"{tag}-{start}.pt"
        subset=rows[start:start+120]
        if dest.exists() and torch.load(dest,weights_only=True)["rows"]==subset:continue
        data=collections.defaultdict(list)
        for i in range(0,len(subset),6):
            paths=[]
            for r in subset[i:i+6]:
                p=ROOT/"PNG"/r["png"]
                if hashlib.sha256(p.read_bytes()).hexdigest()!=r["digest"]:raise ValueError(p)
                paths.append(p)
            for name,x in model.features(paths).items():data[name].append(x)
        tmp=dest.with_suffix(".tmp")
        torch.save(dict(rows=subset,data={k:torch.cat(v) for k,v in data.items()}),tmp)
        tmp.replace(dest)
        print(start+len(subset),flush=True)

if __name__=="__main__":
    torch.set_num_threads(4)
    import sys
    extract("--d2" in sys.argv,"--extra" in sys.argv)
