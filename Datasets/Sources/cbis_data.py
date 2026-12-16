"""CBIS-DDSM, Lee et al., TCIA, DOI 10.7937/K9/TCIA.2016.7O02S9CY, CC BY 3.0.
Local derivatives: patient-level subset and binary ROI PNGs.
"""
from pathlib import Path
import csv, json, random, hashlib
from collections import defaultdict,Counter

HERE=Path(__file__).resolve().parent
CACHE=HERE/"local/CBIS_DDSM"
ROOT=HERE.parent
OUT=HERE.parents[1]/"processed Dataset"
PLAN=CACHE/"plan.json"
GIB=2**30


def save(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,separators=(",",":")),encoding="utf8")
    tmp.replace(path)


def read_plan():
    return json.loads(PLAN.read_text(encoding="utf8"))


def plan(extend=False,preview=False):
    ROOT.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    if PLAN.exists() and not extend:
        return read_plan()
    registry={r["SeriesInstanceUID"]:r for r in json.loads((CACHE/"series.json").read_text())}
    people=defaultdict(dict)
    roles=defaultdict(set)
    def ref(value):
        uid=value.strip().split("/")[-2]
        series=registry[uid]
        if series["Collection"]!="CBIS-DDSM" or series["StudyInstanceUID"]!=value.strip().split("/")[-3]:
            raise ValueError("Series mismatch")
        return dict(uid=uid,study=series["StudyInstanceUID"],patient=series["PatientID"],size=int(series["FileSize"]))
    for kind in ("mass","calc"):
        for role in ("train","test"):
            with (CACHE/f"{kind}_case_description_{role}_set.csv").open(encoding="utf-8-sig",newline="") as f:
                for r in csv.DictReader(f):
                    pid=r["patient_id"]
                    roles[pid].add(role)
                    full=ref(r["image file path"])
                    roi=ref(r["ROI mask file path"])
                    crop=ref(r["cropped image file path"])
                    view=r["left or right breast"][0]+"-"+r["image view"]
                    if pid not in full["patient"] or pid not in roi["patient"]:
                        raise ValueError("Patient mismatch")
                    density=int(r.get("breast_density",r.get("breast density")))
                    item=people[pid].setdefault(full["uid"],dict(patient=pid,view=view,full=full,
                               density="ABCD"[density-1] if density in range(1,5) else "",lesions=[]))
                    item["lesions"].append(dict(category="Mass" if kind=="mass" else "Calcification",
                        assessment=int(r["assessment"]),pathology=r["pathology"],roi=roi,
                        fallback=crop if crop!=roi else None))
    rng=random.Random(42)
    groups=defaultdict(list)
    for pid,items in people.items():
        if len(roles[pid])!=1 or any(not x["density"] for x in items.values()):
            continue
        targets=[l for x in items.values() for l in x["lesions"]]
        groups[next(iter(roles[pid])),tuple(sorted({l["category"] for l in targets})),
               any(l["pathology"]=="MALIGNANT" for l in targets)].append(pid)
    patients=[]
    for key,ids in sorted(groups.items()):
        rng.shuffle(ids)
        for j,pid in enumerate(ids):
            part="test" if key[0]=="test" else "validation" if j%10==0 else "training"
            patients.append((pid,part))
    rng.shuffle(patients)
    import shutil
    rows=read_plan() if PLAN.exists() else []
    previous=len(rows)
    known={r["patient"] for r in rows}
    if any(not (ROOT/r["path"]).is_file() for r in rows):
        raise ValueError("Resume the current batch first")
    budget=shutil.disk_usage(ROOT).free-10.75*GIB
    if not extend:
        budget=min(70*GIB,budget)
    size=0
    remaining=0
    eligible=0
    folds=Counter(int(r["fold"]) for r in rows if r["split"]=="training")
    for pid,part in patients:
        total=sum(x["full"]["size"] for x in people[pid].values())
        if pid in known:
            continue
        eligible+=len(people[pid])
        remaining+=total
        if size+total>budget:
            continue
        size+=total
        fold=""
        if part=="training":
            fold=str(min(range(5),key=lambda j:folds[j]))
            folds[int(fold)]+=len(people[pid])
        for item in people[pid].values():
            i=len(rows)+1
            rows.append(dict(item,ID=str(i),split=part,fold=fold,path=f"Images/{item['view']}/{i}.dcm"))
    if not rows or len({r["full"]["uid"] for r in rows})!=len(rows):
        raise ValueError("Empty or duplicate selection")
    print("Eligible remaining",eligible,round(remaining/GIB,2),"GiB. Added",len(rows)-previous,
          "images",round(size/GIB,2),"GiB. Total",len(rows),"images",len({r["patient"] for r in rows}),"patients.")
    if not preview:
        if previous:
            original=read_plan()
            if original!=rows[:previous]:
                raise ValueError("Original plan changed")
            save(CACHE/f"plan_before_{previous}.json",original)
        save(PLAN,rows)
    return rows


def result_path(row):
    return CACHE/"verified"/(row["ID"]+".json")


def review_path(row):
    return CACHE/"review"/(row["ID"]+".json")


CV_INPUT = "ID patient_id view laterality projection split fold image processed_image Rows Columns sha256".split()
CV_OUTPUT = "ID patient_id view density lesion_count mass_count calcification_count annotated_findings".split()


def raw_pair(row, status, meta):
    key = dict(ID=row["ID"], patient_id=row["patient"], view=row["view"])
    features = dict(key, split=row["split"], fold=row["fold"], image=row["path"],
                    Download_Status=status, Rows=str(meta.get("height","")), Columns=str(meta.get("width","")))
    target = dict(key, density=row["density"])
    for field, column in (("pathology","pathology"), ("assessment","assessment"), ("category","categories")):
        target[column] = json.dumps([lesion[field] for lesion in row["lesions"]])
    return features, target


def cv_pair(row, meta):
    i, view = row["ID"], row["view"]
    side, projection = view.split("-")
    key = dict(ID=i, patient_id=row["patient"], view=view)
    w, h = meta["width"], meta["height"]
    findings = meta["findings"]
    categories = [lesion["category"] for lesion in row["lesions"]]
    if not categories or len(findings) != len(categories) or set(categories) - {"Mass", "Calcification"}:
        raise ValueError(f"Unexpected lesions for image {i}")
    for j, finding in enumerate(findings):
        if meta.get("image_only"):
            if (categories != ["Mass"] or finding["categories"] != categories
                    or finding["localization_verified"] is not False or finding["bbox_xyxy"] is not None
                    or finding["mask"] != f"Heatmap/Review/{view}/{i}_0_full.png"
                    or finding["crop_box"] != meta["alignment"]["crop_box"]
                    or not 0 <= finding["normalized_max_error"] <= 1):
                raise ValueError(f"Invalid image-only target for {i}")
            continue
        x0,y0,x1,y1 = finding["bbox_xyxy"]
        if (finding["categories"] != [categories[j]] or
                finding["mask"] != f"Heatmap/{view}/{i}_{j}.png" or
                not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h)):
            raise ValueError(f"Invalid ROI {j} for image {i}")
    features = dict(key, laterality=side, projection=projection, split=row["split"], fold=row["fold"],
                    image=row["path"], processed_image=f"Images/{view}/{i}.png",
                    Rows=str(h), Columns=str(w), sha256=meta["sha256"])
    labels = dict(key, density=row["density"], lesion_count=str(len(findings)),
                  mass_count=str(categories.count("Mass")), calcification_count=str(categories.count("Calcification")),
                  annotated_findings=json.dumps(findings, separators=(",",":")))
    return features, labels


def processed_path(row):
    return OUT / "Images" / row["view"] / (row["ID"] + ".png")


def has_processed(row):
    path = processed_path(row)
    return path.is_file() and path.with_suffix(".json").is_file()


def tables(rows):
    OUT.mkdir(exist_ok=True, parents=True)
    raw, targets, images, labels = [], [], [], []
    for row in rows:
        verified, review = result_path(row), review_path(row)
        status = "ready" if verified.is_file() else "review" if review.is_file() else "pending"
        meta = json.loads((verified if status=="ready" else review).read_text()) if status!="pending" else {}
        if status == "review" and meta.get("image_only"):
            status = "image_only"
        if status in ("ready","image_only") and ((not (ROOT/row["path"]).is_file() and not has_processed(row)) or
                any(not (OUT/f["mask"]).is_file() for f in meta["findings"])):
            status, meta = "pending", {}
        features, target = raw_pair(row, status, meta)
        raw.append(features)
        targets.append(target)
        if status in ("ready","image_only"):
            image, label = cv_pair(row, meta)
            images.append(image)
            labels.append(label)
    # Publish the status index last, including when no image is ready yet.
    for path, records, fields in (
            (ROOT/"Output.csv", targets, list(targets[0])),
            (OUT/"cv_output.csv", labels, CV_OUTPUT),
            (OUT/"cv_input.csv", images, CV_INPUT),
            (ROOT/"Input.csv", raw, list(raw[0]))):
        tmp = path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(path)


if __name__=="__main__":
    import sys,msvcrt
    with (CACHE/"download.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        dry="--preview" in sys.argv
        rows=plan(extend="--extend" in sys.argv,preview=dry)
        if not dry:
            tables(rows)
    print(len(rows),len({x["patient"] for x in rows}),Counter(x["split"] for x in rows),
          sum(x["full"]["size"] for x in rows)/GIB)
