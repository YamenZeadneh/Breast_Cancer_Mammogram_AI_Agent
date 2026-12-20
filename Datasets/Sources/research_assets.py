"""Download NYU GMIC weights with repository checksums."""
from pathlib import Path
import requests,hashlib,shutil,time
BASE=Path(__file__).resolve().parents[1]/"Sources"/"local"/"independent"
BASE.mkdir(exist_ok=True,parents=True)
def fetch(label,url,size,algorithm,expected):
    dest=BASE/label
    tmp=dest.with_suffix(".part")
    if shutil.disk_usage(BASE).free<14*2**30:raise OSError("insufficient reserve")
    for n in range(4):
        try:
            offset=tmp.stat().st_size if tmp.exists() else 0
            if not dest.exists() and offset<size:
                with requests.get(url,headers={"Range":f"bytes={offset}-"} if offset else {},stream=True,timeout=(25,100)) as r:
                    r.raise_for_status()
                    with tmp.open("ab" if r.status_code==206 else "wb") as f:
                        for chunk in r.iter_content(1024*512):f.write(chunk)
            path=dest if dest.exists() else tmp
            h=hashlib.new(algorithm)
            if label.endswith(".p"):h.update(f"blob {size}\0".encode())
            with path.open("rb") as f:
                while b:=f.read(1024*1024):h.update(b)
            if path.stat().st_size!=size or h.hexdigest()!=expected:
                print(label,path.stat().st_size,"mismatch",flush=True)
                if path==tmp and path.stat().st_size>=size:tmp.unlink()
                raise ValueError("Checksum mismatch")
            if path==tmp:tmp.replace(dest)
            print("Verified",label,size,flush=True)
            return
        except Exception as e:
            print(str(e)[:180],flush=True)
            if n==3:raise
            time.sleep(2**n)
def gmic():
    info=requests.get("https://api.github.com/repos/nyukat/GMIC/git/trees/master?recursive=1",timeout=30).json()
    row=next(x for x in info["tree"] if x["path"]=="models/sample_model_1.p")
    fetch("gmic.p","https://raw.githubusercontent.com/nyukat/GMIC/master/"+row["path"],row["size"],"sha1",row["sha"])
if __name__=="__main__":
    gmic()
