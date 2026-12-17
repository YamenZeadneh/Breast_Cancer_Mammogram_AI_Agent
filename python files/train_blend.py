"""Train a detail-enhanced challenger without touching the reference checkpoint."""
import torch
import vit_candidate as vc

PATH=vc.mf.OUT/"blend_candidate.pth"

if __name__=="__main__":
    torch.set_num_threads(4)
    rows=vc.mf.rows()
    baseline=torch.load(vc.PATH,map_location="cpu",weights_only=True)
    vc.mf.extract(required=vc.be.SOURCES)
    for flip in (False,True):
        vc.vit.extract(flip)
        vc.vit.extract(flip,detail=True)
        vc.vit.extract(flip,large=True)
    sources=vc.be.SOURCES+["vit_0","vit_1","detail_0","detail_1","big_0","big_1"]
    state=vc.fit(rows,sources,baseline=baseline,blend=True)
    state["architecture"]="hybrid_blend_v1"
    from hybrid_plus import DIGEST
    if vc.hashlib.sha256(vc.vit.BIG.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Unexpected ViT-B weights")
    state["big_sha256"]=DIGEST
    tmp=PATH.with_suffix(".tmp")
    torch.save(state,tmp)
    torch.load(tmp,map_location="cpu",weights_only=True)
    tmp.replace(PATH)
