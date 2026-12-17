"""Convert only patients with matching CMMD clinical side labels. Keep outside CBIS."""
import csv,io,json,os,sys,zipfile,hashlib,shutil,time,collections
from xml.etree import ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from cmmd import ROOT,save
import pydicom
import numpy as np
from PIL import Image
sys.path.insert(0,str(ROOT.parent.parent/"python files"))
os.environ["MAMMO_DEVICE"]="cpu"
from image_processing import prepare_image

def labels():
    with zipfile.ZipFile(ROOT/"clinical.xlsx") as z:
        shared=["".join(e.itertext()) for e in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rows=ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}sheetData/{*}row")
    out={}
    for row in rows:
        d={}
        for c in row.findall("{*}c"):
            txt=c.findtext("{*}v")
            if txt:d[c.get("r")[0]]=shared[int(txt)] if c.get("t")=="s" else txt
        if not d:continue
        if d.get("A")=="ID1":
            assert d["B"]=="LeftRight" and d["F"]=="classification"
            continue
        key=d["A"].strip(),d["B"].strip()
        val=d["F"].strip()
        if key[1] not in ("L","R") or val not in ("Malignant","Benign"):raise ValueError((key,val))
        if key in out and out[key]!=val:raise ValueError("contradictory label")
        out[key]=val
    return out

def process(path):
    pid=path.stem
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=path.with_suffix(".sha256").read_text():raise ValueError("archive integrity")
    result=[]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for n in z.namelist():
            if not n.endswith(".dcm"):continue
            ds=pydicom.dcmread(io.BytesIO(z.read(n)))
            side=str(ds.ImageLaterality)
            if ds.PatientID!=pid or side not in ("L","R"):raise ValueError("identity")
            if (pid,side) not in truth:continue
            view={"cranio-caudal":"CC","medio-lateral oblique":"MLO"}[ds.ViewCodeSequence[0].CodeMeaning]
            if ds.PhotometricInterpretation not in ("MONOCHROME1","MONOCHROME2"):raise ValueError("color")
            uid=hashlib.sha256(ds.SOPInstanceUID.encode()).hexdigest()[:20]
            dest=ROOT/"PNG"/(pid+"_"+side+"_"+view+"_"+uid+".png")
            a=Image.fromarray(ds.pixel_array).convert("F")
            a.thumbnail((1024,1024),Image.Resampling.LANCZOS)
            x=np.asarray(a)
            im=prepare_image(-x if ds.PhotometricInterpretation=="MONOCHROME1" else x)
            buf=io.BytesIO()
            im.save(buf,format="PNG",compress_level=2)
            b=buf.getvalue()
            save(dest,b)
            with Image.open(dest) as check:
                if not np.array_equal(np.asarray(check),np.asarray(im)):raise ValueError("PNG round trip")
            result.append(dict(patient_id=pid,view=side+"-"+view,split="external",png=dest.name,digest=hashlib.sha256(b).hexdigest(),malignant=int(truth[pid,side]=="Malignant")))
    save(ROOT/"index"/(pid+".json"),json.dumps(result).encode())
    return len(result)

def safe(path):
    try:return process(path)
    except Exception as e:
        print(path.stem,type(e).__name__,str(e)[:100],flush=True)
        return 0
if __name__=="__main__":
    truth=labels()
    print(len(truth),collections.Counter(truth.values()),flush=True)
    for d in ("PNG","index"):(ROOT/d).mkdir(exist_ok=True)
    seen={p.stem for p in (ROOT/"index").glob("*.json")}
    while True:
        if shutil.disk_usage(ROOT).free<11*2**30:raise OSError("reserve")
        todo=[p.with_suffix(".zip") for p in ROOT.glob("*.sha256") if p.stem not in seen]
        if todo:
            with ThreadPoolExecutor(3) as pool:
                print("processed",len(seen),len(todo),sum(pool.map(safe,todo)),flush=True)
            seen.update(p.stem for p in todo)
        if len(seen)>=1775 or "--watch" not in sys.argv or (ROOT/"errors.json").exists():break
        time.sleep(12)

