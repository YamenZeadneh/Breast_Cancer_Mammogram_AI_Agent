"""Download only previously excluded CBIS patients to a patient-isolated evaluation set."""
import csv,json,os,time,shutil,sys,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import pydicom,numpy as np
import cbis_data as d,download_cbis as worker
sys.path.insert(0,str(d.ROOT.parent/"python files"))
os.environ["MAMMO_DEVICE"]="cpu"
from cbis_pipeline import prepare

def plan():
    known=d.read_plan()
    patients={r["patient"] for r in known}
    seen={r["full"]["uid"] for r in known}
    registry={r["SeriesInstanceUID"]:r for r in json.loads((d.CACHE/"series.json").read_text())}
    new={}
    for f in sorted(d.CACHE.glob("*case_description*set.csv")):
        for a in csv.DictReader(f.open(encoding="utf-8-sig")):
            pid=a["patient_id"]
            if pid in patients:continue
            uid=a["image file path"].strip().split("/")[-2]
            ref=registry[uid]
            if uid in seen or pid not in ref["PatientID"] or ref["Collection"]!="CBIS-DDSM":raise ValueError(uid)
            view=a["left or right breast"][0]+"-"+a["image view"]
            if view not in ("L-CC","R-CC","L-MLO","R-MLO"):raise ValueError(view)
            r=new.setdefault(uid,dict(patient_id=pid,view=view,full=dict(uid=uid,study=ref["StudyInstanceUID"],patient=ref["PatientID"],size=int(ref["FileSize"])),pathology=[]))
            if (pid,view)!=(r["patient_id"],r["view"]):raise ValueError(uid)
            r["pathology"].append(a["pathology"])
    return [dict(r,ID=f"extra{i:04d}",split="additional_test") for i,r in enumerate(new.values(),1)]

def download(r):
    name=r["ID"]
    path=d.CACHE/"additional_originals"/(name+".dcm")
    path.parent.mkdir(parents=True,exist_ok=True)
    png=d.OUT/"additional_test"/r["view"]/(name+".png")
    png.parent.mkdir(exist_ok=True,parents=True)
    for attempt in range(4):
        if shutil.disk_usage(d.ROOT).free<11*d.GIB:raise OSError("Reserve reached")
        try:
            if not path.exists():
                [(ds,raw)]=list(worker.series(r["full"]))
                tmp=path.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(path)
                del ds,raw
            ds=pydicom.dcmread(path,stop_before_pixels=True)
            if ds.SeriesInstanceUID!=r["full"]["uid"] or ds.StudyInstanceUID!=r["full"]["study"]:raise ValueError(name)
            image=prepare(dict(dest=path.relative_to(d.ROOT),desc=dict(height=ds.Rows,width=ds.Columns)),1024)
            tmp=png.with_suffix(".part")
            image.save(tmp,format="PNG",compress_level=2)
            with Image.open(tmp) as check:
                if not np.array_equal(np.asarray(image),np.asarray(check)):raise ValueError(name)
            tmp.replace(png)
            return dict(r,png=png.relative_to(d.OUT).as_posix(),digest=worker.digest(png),source=worker.digest(path))
        except Exception as exc:
            print(name,type(exc).__name__,str(exc)[:90],flush=True)
            if attempt==3:raise
            time.sleep(2**attempt)

if __name__=="__main__":
    rows=plan()
    print(len(rows),len({r["patient_id"] for r in rows}),sum(r["full"]["size"] for r in rows)/d.GIB)
    old={json.loads(p.read_text())["png"] for p in (d.OUT/"Images").glob("*/*.json")}
    with ThreadPoolExecutor(3) as pool:
        out=[]
        for r in pool.map(download,rows):
            if r["digest"] in old:raise ValueError("Existing PNG overlap")
            out.append(r)
            if len(out)%10==0:print(len(out),len(rows),flush=True)
    d.save(d.OUT/"additional_test"/"cases.json",out)
    print("Verified",len(out),len({r["digest"] for r in out}))
