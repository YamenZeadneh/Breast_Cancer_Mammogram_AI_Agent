"""Export source masks for review. Accept calcifications only with exact crop registration."""
import json
import msvcrt
import numpy as np
import pydicom
from PIL import Image
from cbis_data import OUT,CACHE, ROOT, read_plan, result_path, review_path, tables, save
from download_cbis import digest, series


def write_png(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    Image.fromarray(mask).save(temp, format="PNG")
    with Image.open(temp) as check:
        if not np.array_equal(np.asarray(check), mask):
            raise ValueError("PNG verification failed")
    temp.replace(path)
    return path.relative_to(OUT).as_posix()


def binary(ds):
    pixels = ds.pixel_array
    if pixels.ndim != 2 or len(np.unique(pixels)) != 2 or pixels.min() != 0:
        raise ValueError("Expected binary source mask")
    return pixels != 0


def resolve(row):
    i, view = row["ID"], row["view"]
    meta = json.loads(review_path(row).read_text())
    path = ROOT / row["path"]
    if digest(path) != meta["sha256"]:
        raise ValueError("Full image checksum changed")
    archive = CACHE / "roi_review"
    if "alignment" in meta:
        info = meta["alignment"]
        src = archive / info["source_mask"]
        ds = pydicom.dcmread(src)
        if digest(src) != info["mask_sha256"] or ds.SeriesInstanceUID != row["lesions"][0]["roi"]["uid"]:
            raise ValueError("Source mask changed")
        dest = OUT / "Heatmap" / "Review" / view / f"{i}_0.png"
        info["native_mask"] = write_png(dest, binary(ds))
        info["native_mask_sha256"] = digest(dest)
        full = pydicom.dcmread(path)
        crop_path = archive / info["source_crop"]
        crop = pydicom.dcmread(crop_path)
        if (len(row["lesions"]) != 1 or row["lesions"][0]["category"] != "Mass"
                or full.SeriesInstanceUID != row["full"]["uid"]
                or full.StudyInstanceUID != row["full"]["study"]
                or ds.StudyInstanceUID != row["lesions"][0]["roi"]["study"]
                or crop.SeriesInstanceUID != row["lesions"][0]["fallback"]["uid"]
                or crop.StudyInstanceUID != row["lesions"][0]["fallback"]["study"]
                or digest(crop_path) != info["crop_sha256"]):
            raise ValueError("Review source identity mismatch")
        from roi_alignment import scaled
        mask, match = scaled(full.pixel_array, crop.pixel_array, ds.pixel_array)
        if match["crop_box"] != info["crop_box"] or match["correlation"] < .99999:
            raise ValueError("Cannot confirm image-level crop")
        x,y,u,v = match["crop_box"]
        region = full.pixel_array[y:v,x:u].astype(float)
        if region.max() <= 0 or np.ptp(region) == 0:
            raise ValueError("Constant crop")
        error = np.max(np.abs(np.rint(region * 65535 / region.max()) - crop.pixel_array))
        if error > 1:
            raise ValueError("Unexpected crop intensity differences")
        candidate = dest.with_name(f"{i}_0_full.png")
        meta["findings"] = [dict(categories=["Mass"], bbox_xyxy=None,
            mask=write_png(candidate,mask), sha256=digest(candidate),
            localization_verified=False, crop_box=match["crop_box"],
            normalized_max_error=int(error))]
        meta["image_only"] = True
        save(review_path(row), meta)
        print(i, "classification ready, localization withheld")
        return
    if not all(l["category"]=="Calcification" for l in row["lesions"]):
        return
    full = pydicom.dcmread(path)
    if (full.SeriesInstanceUID,full.StudyInstanceUID) != (row["full"]["uid"],row["full"]["study"]):
        raise ValueError("Full image identity mismatch")
    image = full.pixel_array
    h,w = image.shape
    validated = []
    for j,lesion in enumerate(row["lesions"]):
        ref = lesion["roi"]
        paths = list(archive.glob(f"{i}_{j}_roi_*.dcm"))
        if not paths:
            for ds,raw in series(ref):
                dest = archive / f"{i}_{j}_roi_{ds.Rows}x{ds.Columns}.dcm"
                dest.write_bytes(raw)
                paths.append(dest)
        crop,source = sorted([pydicom.dcmread(p) for p in paths],key=lambda ds:ds.Rows*ds.Columns)
        for ds in (crop,source):
            if (ds.SeriesInstanceUID,ds.StudyInstanceUID) != (ref["uid"],ref["study"]):
                raise ValueError("ROI identity mismatch")
        mask = binary(source)
        y,x = np.nonzero(mask)
        x0,y0,x1,y1 = int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1
        # For these paired series the crop has exactly 20 pixels of context on all sides.
        if not (20<=x0<x1<=w-20 and 20<=y0<y1<=h-20):
            raise ValueError("ROI outside shared canvas")
        # Source crops are independently normalized to the full uint16 range.
        region = image[y0-20:y1+20,x0-20:x1+20].astype(np.float64)
        if region.max() <= 0 or region.min() == region.max():
            raise ValueError("Constant crop")
        normalized = np.rint(region * 65535 / region.max()).astype(np.uint16)
        if not np.array_equal(normalized,crop.pixel_array):
            raise ValueError(f"{i}/{j}: crop pixels differ")
        aligned = np.zeros((h,w),dtype=bool)
        aligned[y,x] = True
        validated.append((aligned,dict(categories=["Calcification"],bbox_xyxy=[x0,y0,x1,y1],
              registration="unchanged coordinates, exact uint16 peak-normalized crop pixels with 20 px margin",
              source_shape=list(mask.shape),source_uid=str(source.SOPInstanceUID),crop_uid=str(crop.SOPInstanceUID))))
    findings = []
    for j,(mask,info) in enumerate(validated):
        dest = OUT / "Heatmap" / view / f"{i}_{j}.png"
        info["mask"] = write_png(dest,mask)
        info["sha256"] = digest(dest)
        findings.append(info)
    meta.pop("reason",None)
    save(result_path(row),dict(meta,findings=findings))
    review_path(row).unlink()
    print(i,len(findings),"verified")


if __name__ == "__main__":
    with (CACHE/"download.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        rows = read_plan()
        for row in rows:
            if review_path(row).exists() and not result_path(row).exists():
                resolve(row)
        tables(rows)
