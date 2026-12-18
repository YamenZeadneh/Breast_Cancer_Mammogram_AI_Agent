"""External-only MIAS v1.21 image evaluation. No use for fitting or threshold choice."""
from pathlib import Path
import hashlib,json,io,re,sys,zipfile,collections
import numpy as np,torch
from PIL import Image
from mammo_transfer import BASE
from merged_data import OUT,vc,Dataset
ROOT=BASE/"mias_png"

def parse(z):
    sys.path.insert(0,str(BASE/"lib"))
    from pypdf import PdfReader
    reader=PdfReader(io.BytesIO(z.read("MIASDBv1.21/00README.pdf")))
    labels=collections.defaultdict(list)
    codes={"CIRC","CALC","SPIC","MISC","ARCH","ASYM"}
    key=None
    for page in reader.pages[1:]:
        for line in page.extract_text().splitlines():
            words=line.split()
            if not words:continue
            if words[0].startswith("mdb"):
                key=words[0]
                words=words[2:]
                if words[0]=="NORM":
                    labels[key].append("N")
                    continue
            if key and words[0] in codes:
                if words[1] not in ("B","M"):raise ValueError(line)
                labels[key].append(words[1])
    names={Path(n).stem:n for n in z.namelist() if n.endswith(".pgm")}
    print("Annotations",len(labels),"Missing",names.keys()-labels.keys(),"Unmatched",labels.keys()-names.keys())
    if len(names)!=322 or names.keys()!=labels.keys():raise ValueError("Label mismatch")
    return names,labels

def prepare():
    import os
    os.environ["MAMMO_DEVICE"]="cpu"
    import image_processing as ip
    ROOT.mkdir(exist_ok=True)
    old={r["digest"] for r in Dataset().rows}
    old.update(r["digest"] for r in json.loads((OUT/"additional_test/cases.json").read_text()))
    rows=[]
    with zipfile.ZipFile(BASE/"mias.zip") as z:
        names,labels=parse(z)
        for name,member in sorted(names.items()):
            m=re.fullmatch(r"mdb(\d{3})([lr])[smlx]",name)
            if not m:raise ValueError(name)
            number=int(m[1])
            side=m[2].upper()
            if side!=("L" if number%2 else "R"):raise ValueError(name)
            with Image.open(io.BytesIO(z.read(member))) as im:
                # Full MIAS films are landscape, chest wall along the upper edge.
                im=im.transpose(Image.Transpose.ROTATE_90 if side=="L" else Image.Transpose.ROTATE_270).convert("F")
                im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                image=ip.prepare_image(np.asarray(im))
            path=ROOT/(name+".png")
            image.save(path,compress_level=2)
            h=hashlib.sha256(path.read_bytes()).hexdigest()
            if h in old:raise ValueError("Image overlap")
            old.add(h)
            rows.append(dict(patient_id=f"MIAS-{(number+1)//2}",view=side+"-MLO",split="external",name=name,
                        label="M" if "M" in labels[name] else "B" if "B" in labels[name] else "N",digest=h))
    print(collections.Counter(r["label"] for r in rows),len({r["patient_id"] for r in rows}))
    (ROOT/"cases.json").write_text(json.dumps(rows))

def evaluate(models):
    from hybrid import Predictor
    rows=json.loads((ROOT/"cases.json").read_text())
    if len(rows)!=322:raise ValueError("Incomplete MIAS")
    paths=[ROOT/(r["name"]+".png") for r in rows]
    if any(hashlib.sha256(p.read_bytes()).hexdigest()!=r["digest"] for p,r in zip(paths,rows)):raise ValueError("PNG mismatch")
    y=np.array([r["label"]=="M" for r in rows],dtype=int)
    abnormal=np.array([r["label"]!="N" for r in rows])
    for model in models:
        predictor=Predictor(False,OUT/model)
        features=collections.defaultdict(list)
        for i in range(0,len(rows),4):
            for k,x in predictor.features(paths[i:i+4]).items():features[k].append(x)
            if i%80==0:print(model,i,flush=True)
        score=vc.score(rows,predictor.state,{k:torch.cat(v) for k,v in features.items()})
        for tag,ix in [("Lesions",abnormal),("All",y>=0)]:
            print(tag,model,vc.report(y[ix],score[ix],predictor.state["threshold"]))
        del predictor

if __name__=="__main__":
    torch.set_num_threads(3)
    if "--prepare" in sys.argv:prepare()
    else:evaluate(sys.argv[1:] or ["source_candidate.pth"])
