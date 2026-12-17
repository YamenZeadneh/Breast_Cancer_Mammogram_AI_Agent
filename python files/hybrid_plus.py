"""Refit on development patients and lock the operating point before evaluation."""
import hashlib
import torch
import vit_candidate as vc

PATH=vc.mf.OUT/"hybrid_plus.pth"
DIGEST="0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"

def fit():
    if hashlib.sha256(vc.vit.BIG.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("ViT-B weights differ")
    rows=vc.mf.rows()
    sources=vc.be.SOURCES+["vit_0","vit_1","big_0","big_1"]
    torch.set_num_threads(4)
    state=vc.fit(rows,sources,robust=True)
    state.update(architecture="hybrid_plus_v1",big_sha256=DIGEST)
    tmp=PATH.with_suffix(".tmp")
    torch.save(state,tmp)
    torch.load(tmp,map_location="cpu",weights_only=True)
    tmp.replace(PATH)

if __name__=="__main__":
    vc.mf.extract(required=vc.be.SOURCES)
    for big in (False,True):
        for flip in (False,True):
            vc.vit.extract(flip,big)
    fit()
