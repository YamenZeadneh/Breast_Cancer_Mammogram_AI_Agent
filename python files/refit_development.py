"""Build a final frozen-configuration model using all development patients."""
import hashlib
from scipy.optimize import minimize
from scipy.special import expit
import torch
import numpy as np
from train_malignancy import targets,report,load_features
import breast_ensemble as be
import malignancy_features as mf

PATH=mf.OUT/"development_refit.pth"


def fit(rows):
    order=[i for role in ("training","validation") for i,r in enumerate(rows) if r["split"]==role]
    records=[rows[i] for i in order]
    y=np.r_[targets(rows,"training"),targets(rows,"validation")]
    key=mf.fingerprint(rows)
    # Extend the same training folds deterministically, without using pathology.
    def fold(r):
        if r["split"]=="training":
            return int(r["fold"])
        return int(hashlib.sha256(r["patient_id"].encode()).hexdigest(),16)%5
    folds=np.array([fold(r) for r in records])
    held=np.zeros(len(records))
    models=[]
    for source in be.SOURCES:
        raw,h=load_features(source,rows,key)
        x=raw[order]
        for k in range(5):
            train=folds!=k
            pred,_=be.fit_one(x,records,"normalized",train,y[train])
            held[~train]+=pred[~train]/len(be.SOURCES)
        _,m=be.fit_one(x,records,"normalized",np.ones(len(y),bool),y)
        models.append(dict(m,source=source,weights=h))
    cuts=np.quantile(held,np.linspace(.15,.85,141))
    cut=float(max(cuts,key=lambda t:be.utility(y,held,t)))
    # Logistic calibration uses predictions for patients excluded from the corresponding fit.
    def loss(params):
        z=params[0]*held+params[1]
        grad=expit(z)-y
        return np.logaddexp(0,z).sum()-y@z, np.array([grad@held,grad.sum()])
    fit=minimize(loss,np.array([1.,0.]),jac=True,method="BFGS")
    if not fit.success or fit.x[0]<=0:
        raise ValueError("Calibration failed")
    slope,bias=map(float,fit.x)
    equal_cost=-bias/slope
    print("Equal-cost cutoff",equal_cost,report(y,held,equal_cost))
    result=report(y,held,cut)
    print("Development",len(y),cut,result)
    return dict(architecture="multiview_ridge_all_dev",models=models,source_key=key,
                threshold=cut,calibration=[slope,bias],equal_cost=equal_cost,equal_cost_oof=report(y,held,equal_cost),oof=result,research_only=True)


def checkpoint(profile):
    if profile=="balanced":
        return torch.load(be.PATH,map_location="cpu",weights_only=True)
    if profile not in ("sensitivity","equal-cost"):
        raise ValueError("Unknown evaluation profile")
    state=torch.load(PATH,map_location="cpu",weights_only=True)
    if profile=="equal-cost":
        state["threshold"]=state["equal_cost"]
    return state


def evaluate(profile,cpu=False):
    state=checkpoint(profile)
    mf.extract(required=be.SOURCES,cpu=cpu)
    torch.set_num_threads(4)
    rows=mf.rows()
    if state["source_key"]!=mf.fingerprint(rows):
        raise ValueError("Refit dataset mismatch")
    mask=np.array([r["split"]=="test" for r in rows])
    y=targets(rows,"test")
    scores=be.predict(rows,state)[mask]
    metrics=report(y,scores,state["threshold"])
    be.ui.metrics({"Dev OOF":report_dev(state,profile),"Test":metrics})
    a,b=state["calibration"]
    brier=np.mean((y-expit(a*scores+b))**2)
    be.ui.console.print(f"Research profile   {profile}   |   Brier score {brier:.4f}",highlight=False)


def report_dev(state,profile):
    return state["equal_cost_oof"] if profile=="equal-cost" else state["oof"]


if __name__=="__main__":
    torch.set_num_threads(4)
    mf.extract(required=be.SOURCES)
    rows=mf.rows()
    state=fit(rows)
    tmp=PATH.with_suffix(".tmp")
    torch.save(state,tmp)
    torch.load(tmp,map_location="cpu",weights_only=True)
    tmp.replace(PATH)
