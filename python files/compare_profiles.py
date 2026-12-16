"""Paired patient bootstrap comparing the saved profiles on the same images."""
import numpy as np
import torch
import refit_development as refit


def main():
    torch.set_num_threads(4)
    rows=refit.mf.rows()
    test=np.array([r["split"]=="test" for r in rows])
    y=refit.targets(rows,"test")
    patients,ids=np.unique([r["patient_id"] for r in rows if r["split"]=="test"],return_inverse=True)
    rng=np.random.default_rng(42)
    samples=rng.integers(len(patients),size=(5000,len(patients)))
    baseline=None
    for name in ("balanced","sensitivity","equal-cost"):
        state=refit.checkpoint(name)
        if state["source_key"]!=refit.mf.fingerprint(rows):
            raise ValueError("Snapshot mismatch")
        scores=refit.be.predict(rows,state)[test]
        cut=state["threshold"]
        m=refit.report(y,scores,cut)
        cells=np.zeros((len(patients),4),dtype=int)
        np.add.at(cells,(ids,2*y+(scores>=cut)),1)
        tn,fp,fn,tp=cells[samples].sum(1).T
        boot=np.stack([(tn+tp)/(tn+fp+fn+tp),tp/(tp+fn),tn/(tn+fp)])
        if baseline is None:
            baseline=boot
        print(name,m)
        print("Paired 95% intervals for change in accuracy, sensitivity, specificity (pp)")
        print(np.round(np.quantile((boot-baseline)*100,[.025,.975],axis=1).T,2))


if __name__=="__main__":
    main()
