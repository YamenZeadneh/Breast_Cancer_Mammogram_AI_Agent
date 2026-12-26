"""Pair TCIA labels with the CDD low-energy JPEGs, retaining concordant breasts."""
import os,io,json,zipfile,hashlib,collections,re
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from cdd_download import BASE
import image_processing as ip

def labels():
    with zipfile.ZipFile(BASE/"labels.xlsx") as z:
        strings=["".join(x.itertext()) for x in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        data=ET.fromstring(z.read("xl/worksheets/sheet1.xml")).find("{*}sheetData")
        for row in data[1:]:
            d={x.get("r")[0]:strings[int(v)] if x.get("t")=="s" else v for x in row if (v:=x.findtext("{*}v"))}
            if d.get("D")=="DM":yield {k:v.strip() for k,v in d.items()}

def run():
    os.environ["MAMMO_DEVICE"]="cpu"
    groups=collections.defaultdict(list)
    for r in labels():groups[(r["B"],r["C"])].append(r)
    selected=[]
    for group in groups.values():
        if len(group)!=2 or {r["I"] for r in group}!={"CC","MLO"} or len({r["L"] for r in group})!=1:continue
        if group[0]["L"]=="Normal" and any(r["G"]!="1" for r in group):continue
        if any(r["A"]!=f'P{r["B"]}_{r["C"]}_DM_{r["I"]}' for r in group):continue
        selected.extend(group)
    print("Selected",collections.Counter(r["L"] for r in selected))
    with zipfile.ZipFile(BASE/"images.zip") as z:
        files={Path(n).stem:n for n in z.namelist() if "_DM_" in n}
        sums={Path(n).stem:h for h,n in (line.split(" ",1) for line in z.read("CDD-CESM.sums").decode().splitlines() if "_DM_" in line)}
        def one(r):
            name=r["A"]
            if name!=f'P{r["B"]}_{r["C"]}_DM_{r["I"]}' or not re.fullmatch(r"P\d+_[RL]_DM_(CC|MLO)",name):raise ValueError(name)
            raw=z.read(files[name])
            if hashlib.md5(raw).hexdigest()!=sums[name]:raise ValueError("Digest mismatch "+name)
            dst=BASE/(name+".png")
            with Image.open(io.BytesIO(raw)) as im:
                im.draft("L",(850,1024))
                im=im.convert("L")
                im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
                out=ip.prepare_image(np.asarray(im))
            out.save(dst,compress_level=1)
            return dict(name=name,label=r["L"][0],patient_id="CDD-"+r["B"],view=r["C"]+"-"+r["I"],digest=hashlib.sha256(dst.read_bytes()).hexdigest())
        with ThreadPoolExecutor(4) as pool:
            rows=list(pool.map(one,selected))
    print("PNGs",len(rows),"unique",len({r["digest"] for r in rows}),"normal patients",len({r["patient_id"] for r in rows if r["label"]=="N"}))
    (BASE/"cases.json").write_text(json.dumps(rows))
if __name__=="__main__":run()
