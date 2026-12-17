"""TCIA CMMD. One verified ZIP per patient, resumable without extracting DICOMs."""
from pathlib import Path
import io,json,time,shutil,hashlib,zipfile,re
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests,pydicom
ROOT=Path(__file__).resolve().parents[1]/"CMMD"
API="https://services.cancerimagingarchive.net/nbia-api/services/v1/"
CLIN="https://www.cancerimagingarchive.net/wp-content/uploads/CMMD_clinicaldata_revision.xlsx"

def fetch(url):
    r=requests.get(url,timeout=(15,90))
    r.raise_for_status()
    return r.content

def save(p,b):
    tmp=p.with_suffix(p.suffix+".part")
    tmp.write_bytes(b)
    tmp.replace(p)

def verify(raw,row):
    ids=set()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for name in z.namelist():
            if not name.lower().endswith(".dcm"):continue
            d=pydicom.dcmread(io.BytesIO(z.read(name)),stop_before_pixels=True)
            if (d.PatientID,d.SeriesInstanceUID,d.StudyInstanceUID)!=(row["PatientID"],row["SeriesInstanceUID"],row["StudyInstanceUID"]):
                raise ValueError("identity mismatch")
            ids.add(d.SOPInstanceUID)
    if len(ids)!=int(row["ImageCount"]):raise ValueError("count mismatch")

def one(row):
    p=ROOT/(row["PatientID"]+".zip")
    receipt=p.with_suffix(".sha256")
    if p.exists() and receipt.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==receipt.read_text():
        return int(row["ImageCount"])
    for i in range(5):
        if shutil.disk_usage(ROOT).free<11*2**30:raise OSError("disk reserve")
        try:
            raw=fetch(API+"getImage?SeriesInstanceUID="+row["SeriesInstanceUID"])
            verify(raw,row)
            save(p,raw)
            save(receipt,hashlib.sha256(raw).hexdigest().encode())
            return int(row["ImageCount"])
        except Exception:
            if i==4:raise
            time.sleep(2**i)

def main():
    ROOT.mkdir(exist_ok=True)
    for name,url in [("clinical.xlsx",CLIN),("series.json",API+"getSeries?Collection=CMMD")]:
        p=ROOT/name
        if not p.exists():save(p,fetch(url))
    rows=json.loads((ROOT/"series.json").read_bytes())
    if len(rows)!=1775 or len({r["PatientID"] for r in rows})!=1775 or sum(int(r["ImageCount"]) for r in rows)!=5202:raise ValueError("unexpected cohort")
    if not all(re.fullmatch(r"D[12]-[0-9]+",r["PatientID"]) and r["Collection"]=="CMMD" for r in rows):raise ValueError("invalid series")
    total=0
    errors={}
    with ThreadPoolExecutor(5) as pool:
        jobs={pool.submit(one,r):r for r in rows}
        for i,f in enumerate(as_completed(jobs),1):
            try:total+=f.result()
            except Exception as e:
                errors[jobs[f]["PatientID"]]=str(e)
                if len(errors)<4:print(str(e))
            if i%25==0 or i==1:print(i,total,len(errors),flush=True)
    save(ROOT/"errors.json",json.dumps(errors).encode())
    print("Verified",total)
    if total!=5202:raise SystemExit(1)

if __name__=="__main__":main()
