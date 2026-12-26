"""Download CDD-CESM JPEG mirror and original TCIA labels for local research."""
from pathlib import Path
import requests,zipfile,shutil,time
BASE=Path(__file__).resolve().parents[1]/"Datasets/Sources/local/independent/cdd"
def fetch(name,url):
    BASE.mkdir(parents=True,exist_ok=True)
    dst=BASE/name
    if dst.exists():return
    tmp=dst.with_suffix(".part")
    for attempt in range(4):
        offset=tmp.stat().st_size if tmp.exists() else 0
        try:
            with requests.get(url,stream=True,timeout=(20,90),headers={"Range":f"bytes={offset}-"} if offset else {}) as r:
                print(name,r.status_code,r.headers.get("Content-Type"),r.headers.get("Content-Length"))
                r.raise_for_status()
                if r.status_code==206 and not r.headers["Content-Range"].startswith(f"bytes {offset}-"):raise ValueError("Unexpected range")
                with tmp.open("ab" if r.status_code==206 else "wb") as out:
                    for i,b in enumerate(r.iter_content(2**20)):
                        if i%100==0:
                            if shutil.disk_usage(BASE).free<11*2**30:raise OSError("Disk reserve")
                            print(out.tell()//2**20,"MiB")
                        if not out.tell() and not b.startswith(b"PK"):raise ValueError("No ZIP received")
                        out.write(b)
            with zipfile.ZipFile(tmp) as z:
                print(len(z.namelist()),z.namelist()[:3])
                if z.testzip():raise ValueError("Bad CRC")
            tmp.replace(dst)
            return
        except requests.RequestException as e:
            print(type(e).__name__)
            time.sleep(3)
    raise RuntimeError(name)
if __name__=="__main__":
    fetch("labels.xlsx","https://www.cancerimagingarchive.net/wp-content/uploads/Radiology-manual-annotations.xlsx")
    fetch("images.zip","https://www.kaggle.com/api/v1/datasets/download/hanaraafatt/cdd-cesm")
