"""Check the merged snapshot and compare direct PNG inference with the saved features."""
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import sys,torch,numpy as np
from merged_data import Dataset,OUT,vc
from hybrid import Predictor,checkpoint

def verify(r):
    path=OUT.parent/r["path"]
    if sha256(path.read_bytes()).hexdigest()!=r["digest"]:raise ValueError("Image changed: "+str(path))
    return 1

def run():
    torch.set_num_threads(3)
    ds=Dataset()
    if "--hash" in sys.argv:
        with ThreadPoolExecutor(4) as pool:
            print("Verified PNGs",sum(pool.map(verify,ds.rows)))
    if "--data-only" in sys.argv:return
    pred=Predictor("--cpu" in sys.argv,checkpoint("transfer" if "--transfer" in sys.argv else "merged"))
    if pred.state["merged_key"]!=ds.key:raise ValueError("Snapshot changed")
    selected=[]
    for site in ("CBIS","D1","D2"):
        first=next(r for r in ds.rows if r["site"]==site and r["split"]=="test")
        selected.append([i for i,r in enumerate(ds.rows) if r["patient_id"]==first["patient_id"] and r["view"][0]==first["view"][0]])
    flat=sum(selected,[])
    raw={k:ds.get(k)[flat] for k in pred.sources}
    saved=vc.score([ds.rows[i] for i in flat],pred.state,raw)
    for ix in selected:
        paths=[OUT.parent/ds.rows[i]["path"] for i in ix]
        score,cut=pred.predict(paths)
        cached=saved[flat.index(ix[0])]
        print(ds.rows[ix[0]]["site"],"views",len(ix),"absolute difference",abs(score-cached))
        if not np.isclose(score,cached,atol=.002) or (score>=cut)!=(cached>=cut):
            raise ValueError("Direct and cached prediction differ")
if __name__=="__main__":run()
