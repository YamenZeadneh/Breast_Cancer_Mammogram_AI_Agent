"""Fixed checkpoint comparison. No selection or refitting here."""
import numpy as np
import torch,sys
from evaluate_merged import bootstrap,load
from merged_data import Dataset,OUT,vc
from train_malignancy import report

def compare(candidate,reference="merged_fused_candidate.pth"):
    ds=Dataset()
    rows=[r for r in ds.rows if r["split"]=="test"]
    sites=ds.sites[~ds.dev]
    patients=np.array([r["patient_id"] for r in rows])
    y=ds.labels(True)
    outputs=[]
    for path in (reference,candidate):
        m=load(OUT/path)
        if m["merged_key"]!=ds.key:raise ValueError("Changed split")
        x={k:ds.get(k)[~ds.dev] for k in vc.sources(m)}
        outputs.append(vc.score(rows,m,x)-m["threshold"])
        del x
    passed=True
    fewer=True
    for name,ix in [("CBIS",sites=="CBIS"),("CMMD",sites!="CBIS"),("D1",sites=="D1"),("D2",sites=="D2")]:
        stats=[report(y[ix],s[ix],0.) for s in outputs]
        print(name,[(r["cm"],*[round(r[k],5) for k in ("accuracy","sensitivity","specificity","auc")]) for r in stats])
        if name in ("CBIS","CMMD"):
            passed &= all(stats[1][m]>stats[0][m] for m in ("accuracy","sensitivity"))
            fp_change=stats[1]["cm"][0][1]-stats[0]["cm"][0][1]
            fewer &= fp_change<0
            print("Change in false positives",fp_change)
            groups={}
            for i in np.where(ix)[0]:
                groups.setdefault((patients[i],rows[i]["view"][0]),[]).append(i)
            truth=np.array([y[idx].max() for idx in groups.values()])
            breast=[report(truth,np.array([s[idx].mean() for idx in groups.values()]),0.) for s in outputs]
            print("Breasts",len(truth),[(r["cm"],r["accuracy"],r["sensitivity"]) for r in breast])
            print("Patient bootstrap",bootstrap(patients[ix],y[ix],*[s[ix]>=0 for s in outputs]))
    print("Both metrics higher in both sources",passed)
    print("Fewer false positives on both sources",fewer)
    return passed

if __name__=="__main__":
    torch.set_num_threads(4)
    compare(sys.argv[1] if len(sys.argv)>1 else "source_candidate.pth",sys.argv[2] if len(sys.argv)>2 else "merged_fused_candidate.pth")
