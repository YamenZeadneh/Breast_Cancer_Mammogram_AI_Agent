"""Official TCIA series downloader. Resume completed images and masks by receipt."""
import re
import io, time, zipfile, shutil, threading, msvcrt, csv
from concurrent.futures import ThreadPoolExecutor,as_completed
from urllib.request import urlopen,Request
import numpy as np
import pydicom
from PIL import Image
from cbis_data import OUT,CACHE,ROOT, GIB, plan, save, result_path, review_path, tables, hashlib, json

API="https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage?SeriesInstanceUID="
stop=threading.Event()
mutex=threading.Lock()
total=0
start=time.monotonic()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def series(ref):
    global total
    if not all(x.isdigit() for x in ref["uid"].split(".")):
        raise ValueError("Invalid UID")
    data=io.BytesIO()
    with urlopen(Request(API+ref["uid"],headers={"User-Agent":"CBIS-DDSM research downloader"}),timeout=60) as res:
        while block:=res.read(128*1024):
            if stop.is_set():
                raise InterruptedError()
            data.write(block)
            with mutex:
                total+=len(block)
    found=False
    with zipfile.ZipFile(data) as z:
        for name in z.namelist():
            if not name.lower().endswith(".dcm"):
                continue
            raw=z.read(name)
            ds=pydicom.dcmread(io.BytesIO(raw))
            # Calc-Test sometimes encodes P_#####_SIDE_VIEW[_N].dcm.
            # Require the same complete patient, side, view and lesion suffix.
            allowed = {ref["patient"]}
            match = re.fullmatch(r"(?:Calc|Mass)-(?:Test|Training)_(P_\d+_(?:LEFT|RIGHT)_(?:CC|MLO)(?:_\d+)?)",ref["patient"])
            if match:
                allowed.update([match[1],match[1]+".dcm"])
            if ds.SeriesInstanceUID!=ref["uid"] or ds.StudyInstanceUID!=ref["study"] or ds.PatientID not in allowed:
                raise ValueError("DICOM identity mismatch")
            found=True
            yield ds,raw
    if not found:
        raise ValueError("No DICOM objects")


def find_mask(lesion,shape):
    for ref in [lesion["roi"],lesion["fallback"]]:
        if not ref:
            continue
        masks=[]
        for ds,_ in series(ref):
            if (ds.Rows,ds.Columns)!=shape:
                continue
            a=ds.pixel_array
            if a.ndim!=2 or a.min()!=0 or a.max()==0:
                continue
            on=a!=0
            if np.all(a[on]==a.max()):
                masks.append(on)
        if len(masks)==1:
            return masks[0]
    raise ValueError("Missing or ambiguous full-size binary ROI")


def fetch(row):
    path=ROOT/row["path"]
    if not path.resolve().is_relative_to(ROOT/"Images"):
        raise ValueError("Unsafe path")
    receipt=result_path(row)
    # Restore released originals without discarding verified mask registrations.
    prior = receipt if receipt.exists() else review_path(row)
    if not path.exists() and prior.exists():
        info = json.loads(prior.read_text())
        [(ds,raw)] = list(series(row["full"]))
        if hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError("Restored DICOM differs from original")
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(path)
    if receipt.exists():
        info=json.loads(receipt.read_text())
        if path.exists() and digest(path)==info["sha256"] and all((OUT/f["mask"]).exists() and digest(OUT/f["mask"])==f["sha256"] for f in info["findings"]):
            return
        receipt.unlink()
    path.parent.mkdir(parents=True,exist_ok=True)
    if review_path(row).exists() and path.exists():
        review=json.loads(review_path(row).read_text())
        if digest(path)==review["sha256"]:
            return
    if not path.exists():
        [(ds,raw)]=list(series(row["full"]))
        if not ds.get("PixelData"):
            raise ValueError("Missing pixels")
        tmp=path.with_suffix(".part")
        tmp.write_bytes(raw)
        tmp.replace(path)
        del raw,ds
    ds=pydicom.dcmread(path,stop_before_pixels=True)
    if ds.SeriesInstanceUID!=row["full"]["uid"] or ds.StudyInstanceUID!=row["full"]["study"]:
        raise ValueError("Unexpected image")
    findings=[]
    for j,lesion in enumerate(row["lesions"]):
        try:
            mask=find_mask(lesion,(ds.Rows,ds.Columns))
        except ValueError as exc:
            if str(exc)!="Missing or ambiguous full-size binary ROI":
                raise
            from roi_alignment import repair
            return repair(row,download=True)
        y,x=np.nonzero(mask)
        box=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]
        if row["view"] not in ("L-CC","L-MLO","R-CC","R-MLO") or not row["ID"].isdecimal():
            raise ValueError("Invalid mask destination")
        dest=OUT/"Heatmap"/row["view"]/(row["ID"]+"_"+str(j)+".png")
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(".part")
        Image.fromarray(mask).save(tmp,format="PNG")
        tmp.replace(dest)
        findings.append(dict(categories=[lesion["category"]],bbox_xyxy=box,mask=dest.relative_to(OUT).as_posix(),sha256=digest(dest)))
    save(receipt,dict(height=ds.Rows,width=ds.Columns,sha256=digest(path),findings=findings))


def work(row):
    for k in range(4):
        if stop.is_set():
            return False
        if shutil.disk_usage(ROOT).free<10.5*GIB:
            stop.set()
            raise OSError("10 GiB disk reserve reached")
        try:
            fetch(row)
            return True
        except Exception as exc:
            print(time.ctime(),row["ID"],type(exc).__name__,str(exc)[:120],flush=True)
            if k==3 or isinstance(exc,ValueError):
                return False
            stop.wait(2**(k+1))


def main():
    rows=plan()
    (OUT/"Heatmap").mkdir(exist_ok=True)
    (CACHE/"verified").mkdir(exist_ok=True)
    with (CACHE/"download.lock").open("a+b") as f:
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        tables(rows)
        print("TCIA starting",len(rows),flush=True)
        done=0
        failures=[]
        save(CACHE/"failed.json",failures)
        with ThreadPoolExecutor(3) as pool:
            # Start missing images immediately, then revalidate already downloaded files.
            ordered=sorted(rows,key=lambda r:result_path(r).exists() or review_path(r).exists())
            jobs={pool.submit(work,r):r for r in ordered}
            try:
                for job in as_completed(jobs):
                    if job.result():
                        done+=1
                        if done<=5 or done%10==0:
                            print(time.ctime(),done,"verified",round(total/2**20/(time.monotonic()-start),2),"MiB/s",flush=True)
                            try: tables(rows)
                            except PermissionError: print("Close open CSV to refresh",flush=True)
                    else:
                        failures.append(jobs[job]["ID"])
                        save(CACHE/"failed.json",failures)
                    if len(failures)>=10 and not done:
                        raise RuntimeError("No valid downloads. Check log.")
            finally:
                stop.set()
                for job in jobs:
                    job.cancel()
                save(CACHE/"failed.json",failures)
                tables(rows)
        flagged=sum(review_path(r).exists() for r in rows)
        print("Verified",done-flagged,"Review",flagged,"unresolved",len(failures))


if __name__=="__main__":
    main()
