import numpy as np
from PIL import Image
from skimage.feature import match_template


def locate(a, crop, mask):
    # Use the independently supplied crop to localize the finding in the full image.
    h,w=crop.shape
    y,x=np.nonzero(mask)
    step=max(2,min(h,w)//70)
    top,left=max(0,int(y.min())-h),max(0,int(x.min())-w)
    end,right=min(a.shape[0],int(y.max())+h),min(a.shape[1],int(x.max())+w)
    def shrink(im):
        height,width=im.shape
        return np.asarray(Image.fromarray(im[:height//step*step,:width//step*step]).convert("F").resize(
            (width//step,height//step),Image.Resampling.BOX),dtype=np.float64)
    scores=match_template(shrink(a[top:end,left:right]),shrink(crop))
    yy,xx=np.unravel_index(scores.argmax(),scores.shape)
    i,j=int(top+yy*step), int(left+xx*step)
    # Refine on the native grid using sparse samples.
    stride=max(1,min(h,w)//48)
    ref=crop[::stride,::stride].astype(float)
    ref-=ref.mean()
    ref/=np.linalg.norm(ref)
    best=-1.
    pos=(i,j)
    for dy in range(max(0,i-step),min(i+step,a.shape[0]-h)+1):
        for dx in range(max(0,j-step),min(j+step,a.shape[1]-w)+1):
            t=a[dy:dy+h:stride,dx:dx+w:stride].astype(float)
            t-=t.mean()
            corr=float(np.sum(ref*t)/max(np.linalg.norm(t),1e-12))
            if corr>best:
                best,pos=corr,(dy,dx)
    i,j=pos
    match=a[i:i+h,j:j+w]
    if match.shape!=crop.shape:
        raise ValueError("Crop outside image")
    best=float(np.corrcoef(match.ravel(),crop.ravel())[0,1])
    if not np.isfinite(best):
        raise ValueError("No reliable crop match")
    coverage=float(np.mean((y>=i)&(y<i+h)&(x>=j)&(x<j+w)))
    return dict(correlation=round(best,5),coverage=round(coverage,5),crop_box=[j,i,j+w,i+h],
                center_inside=bool(i<=y.mean()<i+h and j<=x.mean()<j+w))


def scaled(a,crop,raw):
    if raw.ndim!=2 or raw.min()!=0 or raw.max()==0 or not np.all(raw[raw>0]==raw.max()):
        raise ValueError("Not a binary ROI")
    if max(abs(m/n-.87) for m,n in zip(raw.shape,a.shape))>.0005:
        raise ValueError("Unexpected ROI scale")
    mask=np.asarray(Image.fromarray(raw!=0).resize(a.shape[::-1],Image.Resampling.NEAREST))
    return mask,locate(a,crop,mask)


def repair(row,download=False):
    """Resolve the known 87% mass masks. Keep originals and audit every transform."""
    import json
    import pydicom
    import download_cbis as worker
    from cbis_data import OUT,CACHE,ROOT,save,result_path,review_path
    if len(row["lesions"])!=1 or row["lesions"][0]["category"]!="Mass":
        if not download:
            raise ValueError("Unsupported mask requires confirmation from the source series")
        path = ROOT / row["path"]
        full = pydicom.dcmread(path, stop_before_pixels=True)
        if full.SeriesInstanceUID != row["full"]["uid"] or full.StudyInstanceUID != row["full"]["study"]:
            raise ValueError("Unexpected image")
        review_path(row).parent.mkdir(exist_ok=True)
        save(review_path(row), dict(height=full.Rows, width=full.Columns, sha256=worker.digest(path),
             reason="Missing or ambiguous full-size ROI. Automatic alignment supports single masses only."))
        return
    idx=row["ID"]
    path=ROOT/row["path"]
    full=pydicom.dcmread(path)
    if (full.SeriesInstanceUID,full.StudyInstanceUID)!=(row["full"]["uid"],row["full"]["study"]):
        raise ValueError("Unexpected full image")
    archive=CACHE/"roi_review"
    archive.mkdir(exist_ok=True)
    lesion=row["lesions"][0]
    datasets=[]
    for key in ("roi","fallback"):
        ref=lesion[key]
        if not ref:
            continue
        paths=list(archive.glob(f"{idx}_{key}_*.dcm"))
        if not paths and download:
            for ds,raw in worker.series(ref):
                local=archive/f"{idx}_{key}_{ds.Rows}x{ds.Columns}.dcm"
                if local.exists():
                    raise ValueError("Ambiguous ROI series")
                local.write_bytes(raw)
                paths.append(local)
        for local in paths:
            ds=pydicom.dcmread(local)
            if (ds.SeriesInstanceUID,ds.StudyInstanceUID)!=(ref["uid"],ref["study"]):
                raise ValueError("Unexpected mask or crop series")
            datasets.append((ds,local))
    if len(datasets)!=2:
        raise ValueError("Expected a source mask and an independent crop")
    (crop,cp),(raw,rp)=sorted(datasets,key=lambda t:t[0].Rows*t[0].Columns)
    mask,alignment=scaled(full.pixel_array,crop.pixel_array,raw.pixel_array)
    accepted=alignment["center_inside"] and alignment["correlation"]>=.99 and alignment["coverage"]>=.90
    alignment.update(method="nearest-neighbor",source_shape=[raw.Rows,raw.Columns],
                     source_mask=rp.name,source_crop=cp.name,mask_sha256=worker.digest(rp),
                     crop_sha256=worker.digest(cp),accepted=accepted)
    meta=dict(height=full.Rows,width=full.Columns,sha256=worker.digest(path),alignment=alignment)
    if not accepted:
        review_path(row).parent.mkdir(exist_ok=True)
        save(review_path(row),meta)
        return
    target=OUT/"Heatmap"/row["view"]/f"{idx}_0.png"
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix(".part")
    Image.fromarray(mask).save(temp,format="PNG")
    with Image.open(temp) as check:
        if not np.array_equal(np.asarray(check),mask):
            raise ValueError("PNG round trip failed")
    temp.replace(target)
    y,x=np.nonzero(mask)
    box=[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]
    meta["findings"]=[dict(categories=["Mass"],bbox_xyxy=box,
                           mask=target.relative_to(OUT).as_posix(),sha256=worker.digest(target))]
    save(result_path(row),meta)
    review_path(row).unlink(missing_ok=True)


if __name__=="__main__":
    import msvcrt
    from cbis_data import OUT,CACHE,read_plan,save,tables,result_path,review_path
    with (CACHE/"download.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        rows=read_plan()
        for row in rows:
            if not result_path(row).exists() and not review_path(row).exists():
                repair(row)
        unresolved=[r["ID"] for r in rows if not result_path(r).exists() and not review_path(r).exists()]
        save(CACHE/"failed.json",unresolved)
        tables(rows)
        print("Ready",sum(result_path(r).exists() for r in rows),"Review",sum(review_path(r).exists() for r in rows),"Failed",len(unresolved))
