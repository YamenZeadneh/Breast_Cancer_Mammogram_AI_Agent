"""Combine repeated joint training runs and frozen branch predictions on development data."""
from precision_select import load,reference,original,read,logistic_stack
from merged_data import Dataset,OUT,CACHE
from select_merged import scores_by_threshold
from train_malignancy import report
import numpy as np,torch,copy,sys

def select(ds,c,state,ref0,runs):
    mask=(ds.sites[ds.dev]=="CBIS")==bool(c)
    sites=ds.sites[ds.dev][mask]
    y=ds.labels()[mask]
    f=ds.folds[ds.dev][mask]
    ref,r=reference(ds,state,c,y,f,ref0[mask])
    mil=np.stack([run["oof"].numpy()[mask,c] for run in runs],axis=1)
    blocks=[read(ds,n+".pt",c) for n in ("logit_heads","ridge-0.2","local_frame","layer_heads","contrast_heads","region_heads")]
    transfer="--transfer" in sys.argv
    if transfer:
        from transfer_train import mammography
        rows=[r for r in ds.rows if r["split"]=="dev" and (r["site"]=="CBIS")==bool(c)]
        gmic,gm_heads=mammography(ds,mask,f,y,rows)
        blocks.append(dict(z=torch.from_numpy(gmic),models=gm_heads))
        tuned=[load(CACHE/("tune_"+mode+".pt")) for mode in ["plain","hard"]]
        if any(t["key"]!=ds.key for t in tuned):raise ValueError("Mismatched fine tuning cohort")
        scores=np.column_stack([t["oof"].numpy()[mask,c] for t in tuned])
    lesion="--lesion" in sys.argv
    if lesion:blocks.append(read(ds,"lesion_heads.pt",c))
    features=np.column_stack([b["z"].numpy() for b in blocks])
    models=sum([b["models"] for b in blocks],[])
    # Average three regularization strengths before operating-point selection.
    trials=[]
    strict="--robust" in sys.argv
    print("CBIS" if c else "CMMD",flush=True)
    variants=["all","roi","new","compact"]
    if transfer:variants+=["deep","anatomy","ridge","global"]
    for variant in variants:
        keep=np.array([variant=="all" or
             (variant=="roi" and m["source"] in ("region_0","texture_0","focus_0")) or
             (variant=="new" and m.get("solver","ridge")=="logit") or
             (variant=="compact" and m["part"] in ("all","pool","region")) for m in models])
        if variant=="deep":keep=np.array([m["part"] in ("middle","late","cls","all") for m in models])
        if variant=="anatomy":keep=np.array([m["source"] in ("region_0","texture_0","focus_0") or m["part"] in ("middle","early","late") for m in models])
        if variant=="ridge":keep=np.array([m.get("solver","ridge")=="ridge" for m in models])
        if variant=="global":keep=np.array([m["part"]!="gap" and m["source"]!="region_0" for m in models])
        if transfer:keep |= np.array([m["source"]=="mammo_0" for m in models])
        if lesion:keep |= np.array([m["source"]=="lesion_0" for m in models])
        x=np.column_stack([features[:,keep],mil.mean(1)*.12])
        if transfer:x=np.column_stack([x,scores*.1])
        local=[]; weights=[]; biases=[]
        for penalty in [.001,.004,.016]:
            p,w,b=logistic_stack(x,y,f,penalty)
            local.append(p/p.std())
            weights.append(w/p.std())
            biases.append(b/p.std())
        local=np.mean(local,axis=0)
        w=np.mean(weights,axis=0)
        b=np.mean(biases)
        for mix in ([.15,.25,.4,.5,.65,.75,.9,1.] if transfer else [.25,.5,.75,1.]):
            if lesion and mix<.5:continue
            u=(1-mix)/ref.std()
            s=u*ref+mix*local
            cuts=np.unique(s)
            a,sens,spec=scores_by_threshold(y,s,f>=0,cuts)
            da=a-r["accuracy"]; dr=sens-r["sensitivity"]; dp=spec-r["specificity"]
            # Ignore single-score peaks by measuring utility over a margin around each cutoff.
            utility=da+.6*dr+.6*dp
            smooth=np.convolve(np.pad(utility,4,mode="edge"),np.ones(9)/9,mode="valid")
            feasible=(da>0)&(dr>0)
            if not c:
                feasible &= scores_by_threshold(y,s,sites=="D1",cuts)[2]>=.53
            if strict:
                # Insist on repeated gains before inspecting any test performance.
                wins=np.zeros(len(cuts),int)
                for i in range(5):
                    val=f==i
                    ra=report(y[val],ref[val],0.)
                    va,vr,vs=scores_by_threshold(y,s,val,cuts)
                    wins+=(va>ra["accuracy"]) & (vr>ra["sensitivity"])
                feasible &= (wins>=3)&(dp>0)
            if not feasible.any():continue
            preferred=feasible&(dp>0)
            smooth[~(preferred if preferred.any() else feasible)]=-np.inf
            j=int(smooth.argmax())
            trials.append(((dp[j]>0,smooth[j]),variant,mix,keep,u,w*mix,mix*b,float(cuts[j]),s))
    if not trials:
        print("No qualifying candidate")
        return None
    _,variant,mix,keep,u,w,b,cut,s=max(trials,key=lambda t:t[0])
    dev=report(y,s,cut)
    for i in range(5):
        ix=f==i
        pre=report(y[ix],ref[ix],0.)
        post=report(y[ix],s[ix],cut)
        print("fold",i,"deltas in pp",*[round(100*(post[k]-pre[k]),2) for k in ("accuracy","sensitivity","specificity")])
    if "--audit" in sys.argv:
        return None
    print(c,variant,mix,"prior",r["cm"],"development",dev)
    branch=copy.deepcopy(state["local"][c])
    branch["cut"]=branch["cut"]*float(u)+cut-float(b)
    branch["scale"]*=float(u)
    for head in branch["models"]:head["coef"]*=float(u)
    if transfer:
        branch["tuned_coef"]=(.1*w[-2:]).tolist()
        w=w[:-2]
    for m,value in zip([m for m,ok in zip(models,keep) if ok],w[:-1]):
        head=copy.deepcopy(m)
        head["coef"]*=float(value)
        branch["models"].append(head)
    branch["mil_coef"]=float(.12*w[-1])
    branch["dev"]=dev
    if "--export-oof" in sys.argv:return s-cut
    return branch

if __name__=="__main__":
    torch.set_num_threads(3)
    ds=Dataset()
    runs=[load(CACHE/f"multi-{seed}.pt") for seed in [102,206,310]]
    if any(a["key"]!=ds.key for a in runs):raise ValueError("Changed development data")
    state=load(OUT/"source_candidate.pth")
    ref=original(load(OUT/"merged_fused_candidate.pth"),ds)
    if "--export-oof" in sys.argv:
        if not {"--transfer","--robust"}.issubset(sys.argv) or "--lesion" in sys.argv:
            raise SystemExit("Use --transfer --robust --export-oof")
        released=load(OUT/"transfer_candidate.pth")
        scores=np.zeros(len(ref))
        cb=ds.sites[ds.dev]=="CBIS"
        scores[cb]=reference(ds,state,1,ds.labels()[cb],ds.folds[ds.dev][cb],ref[cb])[0]
        scores[~cb]=select(ds,0,state,ref,runs)
        for c,ix in enumerate([~cb,cb]):
            if report(ds.labels()[ix],scores[ix],0)["cm"]!=released["local"][c]["dev"]["cm"]:
                raise ValueError("Transfer score reconstruction failed")
        torch.save(dict(key=ds.key,scores=torch.tensor(scores)),CACHE/"transfer_oof.pt")
        raise SystemExit(0)
    if "--lesion" in sys.argv or "--compose" in sys.argv:
        result=load(OUT/"transfer_joint_candidate.pth")
        if result["merged_key"]!=ds.key:raise ValueError("Different cohort")
        if state["merged_key"]!=ds.key:raise ValueError("Different Enhanced cohort")
        branch=state["local"][1]
        name="transfer_candidate.pth"
        if "--lesion" in sys.argv:
            if "--robust" not in sys.argv:raise SystemExit("Use --robust")
            branch=select(ds,1,state,ref,runs)
            if branch is None:raise SystemExit("No lesion model selected")
            result["lesion"]=load(CACHE/"lesion_heads.pt")["detector"]
            name="lesion_candidate.pth"
        result["local"][1]=branch
        if "--audit" not in sys.argv:torch.save(result,OUT/name)
        raise SystemExit(0)
    state["local"]=[select(ds,c,state,ref,runs) for c in range(2)]
    if "--audit" in sys.argv:raise SystemExit(0)
    if not all(state["local"]):raise SystemExit("Rejected on development. No checkpoint written.")
    state["networks"]=[run["net"] for run in runs]
    state["detector"]=load(CACHE/"region_heads.pt")["detector"]
    if "--transfer" in sys.argv:
        state["tuned"]=[load(CACHE/f"tune_{mode}.pt")["network"] for mode in ("plain","hard")]
        torch.save(state,OUT/"transfer_joint_candidate.pth")
    else:
        torch.save(state,OUT/("robust_candidate.pth" if "--robust" in sys.argv else "stable_candidate.pth"))
