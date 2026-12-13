"""Download the 48 referenced CBIS-DDSM full mammograms locally.

Uses the public TCIA NBIA API. Does not download crops as mammograms,
invent missing images, change labels, or upload data to GitHub.
"""
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pydicom

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "Sources" / "source_manifest.csv"
LOG = ROOT / "Sources" / "download_results.csv"
API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"


def request(endpoint, **params):
    url = API + endpoint + "?" + urlencode(params)
    return urlopen(Request(url, headers={"User-Agent": "CBIS-DDSM research downloader"}), timeout=180)


def source_patient(row):
    match = re.search(r"/((?:Mass|Calc)-Training_P_\d+_(?:LEFT|RIGHT)_(?:CC|MLO))/", row["source_image_path"])
    if not match:
        raise ValueError("Unsupported source path")
    return match.group(1)


def validate(ds, patient, uid):
    if str(ds.get("PatientID", "")) != patient:
        raise ValueError("PatientID does not match")
    if str(ds.get("SeriesInstanceUID", "")) != uid:
        raise ValueError("SeriesInstanceUID does not match")
    if "full mammogram" not in str(ds.get("SeriesDescription", "")).lower():
        raise ValueError("Not a full mammogram series")
    if not ds.get("Rows") or not ds.get("Columns") or "PixelData" not in ds:
        raise ValueError("Missing image pixels")


def download(row):
    patient = source_patient(row)
    destination = (ROOT / row["destination_path"]).resolve()
    if ROOT.resolve() not in destination.parents or destination.suffix.lower() != ".dcm":
        raise ValueError("Invalid destination path")
    with request("getSeries", Collection="CBIS-DDSM", PatientID=patient) as response:
        series = json.load(response)
    full = [
        s for s in series
        if s.get("PatientID") == patient
        and "full mammogram" in str(s.get("SeriesDescription", "")).lower()
        and s.get("SeriesInstanceUID")
    ]
    uids = {s["SeriesInstanceUID"] for s in full}
    if len(uids) != 1:
        raise ValueError(f"Expected one matching full mammogram series; got {len(uids)}")
    uid = next(iter(uids))
    if destination.exists():
        try:
            validate(pydicom.dcmread(destination), patient, uid)
            return uid, hashlib.sha256(destination.read_bytes()).hexdigest(), "existing_validated"
        except Exception:
            raise ValueError("Existing file did not validate; inspect it before replacing")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "series.zip"
        with request("getImage", SeriesInstanceUID=uid) as response, archive.open("wb") as f:
            shutil.copyfileobj(response, f)
        with zipfile.ZipFile(archive) as z:
            members = [m for m in z.infolist() if not m.is_dir() and m.filename.lower().endswith(".dcm")]
            if len(members) != 1:
                raise ValueError(f"Expected one DICOM in series; got {len(members)}")
            data = z.read(members[0])
        validate(pydicom.dcmread(io.BytesIO(data)), patient, uid)
        pending = destination.with_suffix(".dcm.part")
        pending.write_bytes(data)
        pending.replace(destination)
    return uid, hashlib.sha256(data).hexdigest(), "downloaded_validated"


def main():
    with MANIFEST.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    successes = 0
    with LOG.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "view", "destination_path", "series_uid", "sha256", "status", "error"])
        for i, row in enumerate(rows, 1):
            try:
                uid, digest, status = download(row)
                writer.writerow([row["ID"], row["view"], row["destination_path"], uid, digest, status, ""])
                successes += 1
                print(f"{i}/{len(rows)}: {status}: {row['destination_path']}", flush=True)
            except Exception as exc:
                writer.writerow([row["ID"], row["view"], row["destination_path"], "", "", "failed", str(exc)])
                print(f"{i}/{len(rows)}: FAILED: {row['destination_path']}: {exc}", flush=True)
            f.flush()
    print(f"Validated files: {successes}/{len(rows)}. See {LOG}.")
    return 0 if successes == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
