"""Image-only inference for the frozen dual-backbone malignancy model."""
import hashlib
import numpy as np
import torch
import vit_candidate as vc
import malignancy_features as mf
import vit_features as vit
import terminal_ui as ui
from train_malignancy import targets,report


def checkpoint(profile):
    return {"transfer":mf.OUT/"transfer_candidate.pth","enhanced":mf.OUT/"source_candidate.pth","merged":mf.OUT/"merged_fused_candidate.pth","paired":mf.OUT/"paired_candidate.pth","hybrid":vc.PATH,"blend":mf.OUT/"blend_candidate.pth"}[profile]


class Predictor:
    def __init__(self,cpu=False,checkpoint=vc.PATH):
        self.device="cuda" if torch.cuda.is_available() and not cpu else "cpu"
        self.state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        for path,digest in ((mf.PRETRAINED,self.state["efficientnet_sha256"]),(vit.WEIGHT,self.state["vit_sha256"])):
            if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Unexpected weights for {path.name}")
        self.encoder=mf.cv.build_model(2,pretrained=True).to(self.device).eval()
        self.vit=vit.load(self.device)
        if "big_sha256" in self.state:
            if hashlib.sha256(vit.BIG.read_bytes()).hexdigest()!=self.state["big_sha256"]:
                raise ValueError("Unexpected ViT-B weights")
            self.big=vit.load(self.device,True)
        self.sources=sorted(vc.sources(self.state))
        if "mammo_0" in self.sources:
            from mammo_transfer import Mammogram
            self.mammo=Mammogram(self.device)
        if "tuned_0" in self.sources:
            from finetune_last import Last
            self.tuned=[]
            for weights in self.state["tuned"]:
                model=Last(vit.load("cpu"))
                model.load_state_dict(weights)
                self.tuned.append(model.to(self.device).eval())
        if "multi_0" in self.sources:
            from multi_region import Joint
            self.networks=[]
            for weights in self.state["networks"]:
                net=Joint()
                net.load_state_dict(weights)
                self.networks.append(net.to(self.device).eval())
        if "lesion_0" in self.sources:
            from train_regions import network
            self.lesion=network(lesion=True)
            self.lesion.load_state_dict(self.state["lesion"])
            self.lesion.to(self.device).eval()
        if "region_0" in self.sources:
            from train_regions import network
            self.detector=network()
            self.detector.load_state_dict(self.state["detector"])
            self.detector.to(self.device).eval()

    @torch.inference_mode()
    def features(self,paths):
        x=torch.from_numpy(np.stack([mf.cv.read_png(p,1024)[0] for p in paths])).to(self.device,dtype=torch.float32)
        a=[vit.read(p) for p in paths]
        out={}
        if "multi_0" in self.sources or "region_0" in self.sources or "lesion_0" in self.sources:
            grid=vit.encode(self.vit,a,grid=True)
        for k in self.sources:
            name,size=k.rsplit("_",1)
            if name=="mammo":
                import mammo_transfer
                out[k]=self.mammo.encode([mammo_transfer.read(p) for p in paths])
            elif name=="tuned":
                import tune_cache,finetune_last
                tokens=vit.encode(self.vit,[tune_cache.image(p) for p in paths],prefix_only=True).to(self.device)
                out[k]=torch.cat([finetune_last.predict(m,tokens).cpu() for m in self.tuned],1)
            elif name=="multi":
                from multi_region import predict
                out[k]=sum(predict(net,grid.to(self.device)) for net in self.networks)/len(self.networks)
            elif name in ("region","lesion"):
                from train_regions import describe
                out[k]=describe(self.detector if name=="region" else self.lesion,grid)
            elif name=="texture":
                import focus_features
                out[k]=focus_features.texture_encode(self.big,[focus_features.frame(p) for p in paths])
            elif name=="focus":
                import focus_features
                out[k]=focus_features.encode(self.vit,[focus_features.frame(p) for p in paths])
            elif name=="detail":
                out[k]=vit.encode(self.vit,[vit.read(p,True) for p in paths],bool(int(size)),detail=True)
            elif name=="big":
                out[k]=vit.encode(self.big,[vit.read(p,True) for p in paths],bool(int(size)))
            elif name=="vit":
                out[k]=vit.encode(self.vit,a,bool(int(size)))
            else:
                out[k]=mf.encode(self.encoder,x,paths,name,int(size)).cpu()
        return out

    def predict(self,paths):
        rows=[dict(patient_id="one",view="X",split="new") for _ in paths]
        return float(vc.score(rows,self.state,self.features(paths))[0]),self.state["threshold"]


def evaluate(cpu=False,checkpoint=vc.PATH):
    torch.set_num_threads(4)
    predictor=Predictor(cpu,checkpoint)
    rows=mf.rows()
    if mf.fingerprint(rows)!=predictor.state["source_key"]:
        raise ValueError("Image snapshot changed")
    test=[r for r in rows if r["split"]=="test"]
    data={k:[] for k in predictor.sources}
    for i in mf.cv.track(range(0,len(test),4),"Scoring test PNGs"):
        paths=[mf.path(r) for r in test[i:i+4]]
        for k,x in predictor.features(paths).items():
            data[k].append(x)
        if i%120==0 and not ui.console.is_terminal:
            print(i,len(test),flush=True)
    s=vc.score(test,predictor.state,{k:torch.cat(v) for k,v in data.items()})
    y=targets(rows,"test")
    metrics=report(y,s,predictor.state["threshold"])
    ui.metrics({"Test":metrics})
    return metrics
