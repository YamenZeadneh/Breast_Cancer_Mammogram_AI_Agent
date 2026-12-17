"""Build one patient-grouped CBIS + CMMD manifest, retaining existing test assignments."""
import hashlib,json
import numpy as np
import torch
from cmmd_features import cohort,ROOT
import vit_candidate as vc
from train_malignancy import targets

OUT=vc.mf.OUT
CACHE=vc.mf.CACHE/"merged"
PAIRS=[("imagenet_1024","imagenetFlip_1024"),("imagenetCrop_768","imagenetCropFlip_768"),("vit_0","vit_1")]
EXTRA=[("detail_0","detail_1"),("big_0","big_1")]

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

class Dataset:
    def __init__(self):
        self.cbis=vc.mf.rows()
        self.cm=[cohort(prefix) for prefix in ("D1-","D2-")]
        self.rows=[]
        patients={}
        hashes={}
        for site,source in zip(("CBIS","D1","D2"),[self.cbis]+self.cm):
            for r in source:
                pid=site+"_"+r["patient_id"]
                split="test" if r["split"]=="test" else "dev"
                fold=-1
                if split=="dev":
                    if site=="CBIS":
                        fold=int(r["fold"]) if r["fold"] else int(digest(r["patient_id"]),16)%5
                    else:fold=int(digest("fold-"+r["patient_id"]),16)%5
                if site=="CBIS":
                    path=vc.mf.path(r)
                    sha=json.loads(path.with_suffix(".json").read_text())["png"]
                else:
                    path=ROOT/"PNG"/r["png"]
                    sha=r["digest"]
                if patients.setdefault(pid,(split,fold))!=(split,fold):raise ValueError("Patient overlap")
                if hashes.setdefault(sha,(site,split,fold))!=(site,split,fold):raise ValueError("PNG crosses source, split or fold")
                self.rows.append(dict(patient_id=pid,site=site,split=split,fold=fold,view=r["view"],digest=sha,
                                      path=path.relative_to(OUT.parent).as_posix()))
        self.key=digest(json.dumps(self.rows,sort_keys=True))
        self.sites=np.array([r["site"] for r in self.rows])
        self.folds=np.array([r["fold"] for r in self.rows])
        self.dev=self.folds>=0
        self.snap=vc.mf.fingerprint(self.cbis)
        if not all((self.folds[self.sites==s]==-1).any() for s in ("CBIS","D1","D2")):raise ValueError("Missing test split")

    def labels(self,test=False):
        mask=~self.dev if test else self.dev
        y=np.full(len(self.rows),-1)
        roles=["test"] if test else ["training","validation"]
        for role in roles:
            ix=[i for i,r in enumerate(self.cbis) if r["split"]==role]
            y[ix]=targets(self.cbis,role)
        for i,r in enumerate(self.cm[0]+self.cm[1],len(self.cbis)):
            if mask[i]:y[i]=r["malignant"]
        if not np.isin(y[mask],[0,1]).all():raise ValueError("Invalid target")
        return y[mask]

    def cache(self,extra=False):
        CACHE.mkdir(parents=True,exist_ok=True)
        names=[k for pair in (EXTRA if extra else PAIRS) for k in pair]
        tag="extra" if extra else "hybrid"
        parts={k:[] for k in names}
        for suffix,rows in zip(("","-D2"),self.cm):
            for i in range(0,len(rows),120):
                b=torch.load(ROOT/f"{tag}{suffix}-{i}.pt",map_location="cpu",weights_only=True)
                if b["rows"]!=rows[i:i+120]:raise ValueError("CMMD cache mismatch")
                for k in names:parts[k].append(b["data"][k])
        for k in names:
            a=torch.cat([vc.data(self.cbis,k)]+parts.pop(k))
            if len(a)!=len(self.rows) or not a.isfinite().all():raise ValueError(k)
            p=self.path(k)
            tmp=p.with_suffix(".tmp")
            torch.save(a,tmp)
            tmp.replace(p)
        (CACHE/"manifest.json").write_text(json.dumps(self.rows))
    def path(self,k):
        return CACHE/(self.key[:16]+"-"+k+".pt")
    def get(self,k):
        return torch.load(self.path(k),weights_only=True,map_location="cpu")
    def info(self):
        for site in ["CBIS","D1","D2"]:
            for split in ["dev","test"]:
                rows=[r for r in self.rows if r["site"]==site and r["split"]==split]
                print(site,split,len(rows),len({r["patient_id"] for r in rows}),flush=True)

if __name__=="__main__":
    import sys
    torch.set_num_threads(3)
    ds=Dataset()
    ds.info()
    if "--cache" in sys.argv:ds.cache("--extra" in sys.argv)
