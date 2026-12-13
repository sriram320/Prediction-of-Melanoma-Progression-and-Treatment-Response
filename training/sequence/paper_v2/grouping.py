"""Paper v2, item 1a-1c. Finds images of the same lesion or patient and builds a split that keeps each group together.

Images: all 2,150 of ISIC 2017 (the U-Net and the classifier trained on its training part) and the 1,357 ISIC 2019/2020
images of the sequence model's pool.

Two images are linked when any of these holds:
  1. near-duplicate pictures: at least MIN_POINTS distinct SIFT points match under one shift/rotation/zoom (RANSAC).
     Colour does not matter. Candidates: each image's 25 nearest by grey thumbnail (8 orientations) and 25 nearest by
     classifier embedding, plus every pair that shares an id.
  2. the ISIC Archive or the ISIC 2019/2020 tables give them the same lesion id, or
  3. the same patient id, or
  4. they were already in one RECOD near-duplicate group (the v0.1.0 groups).
Linked images form one group.

MIN_POINTS = 15 was picked on pairs WITHOUT any test image: all 32 such pairs with 15 or more points show the same lesion
(checked by eye); the best-matching wrong pair has 14 points, all on the ruler.

Split rule: the 430 ISIC 2017 test images stay the test set. Images of the other partitions that share a group with a
test image are excluded, as in make_splits.py. A group spread over train/val/cal goes to the partition holding most of
its images (tie: the first in the order train, val, cal). Everything else keeps its v0.1.0 partition.

  grouping.py fetch    thumbnails, lesion and patient ids from the public ISIC Archive -> training/data/paper_v2/
  grouping.py match    compares the pictures -> training/data/paper_v2/matches.csv
  grouping.py split    -> split_grouped.csv (committed; group numbers only, no lesion or patient ids)
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from lib import DATA, MODEL_DIR, OUT, REPO, SPLIT_CSV, T, WORK, save_json, text_sha256

ML = REPO / "training" / "melanotrack_ml"
THUMBS, META, SIBLINGS, MATCHES = DATA / "thumbs", DATA / "archive_meta.jsonl", DATA / "archive_siblings.json", DATA / "matches.csv"
API = "https://api.isic-archive.com/api/v2/images"
MIN_POINTS, NEIGHBOURS = 15, 25
ORDER = ["train", "val", "cal"]


def images():
    s17 = pd.read_csv(ML / "splits" / "isic2017_splits.csv").assign(source="isic2017", recod=lambda d: "17:" + d.group)
    pool = pd.read_csv(WORK / "index.csv").assign(recod=lambda d: d.group)
    x = pd.concat([s17[["image_id", "source", "recod"]], pool[pool.source != "isic2017"][["image_id", "source", "recod"]]], ignore_index=True)
    x["image_model_split"] = x.image_id.map(dict(zip(s17.image_id, s17.split)))  # U-Net and classifier, ISIC 2017 part
    x["split_v1"] = x.image_id.map(dict(zip(pool.image_id, pool.split)))         # sequence model
    return x


# ------------------------------------------------------------------ fetch
def fetch():
    import requests
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))

    def get(url):
        for k in range(6):
            try:
                r = s.get(url, timeout=40)
                if r.status_code == 200:
                    return r
                if r.status_code == 404:
                    raise SystemExit(f"STOPPED: not found: {url}")
            except requests.RequestException:
                pass
            time.sleep(2 ** k)
        raise SystemExit(f"STOPPED: no answer from {url}")

    def one(image_id):
        j = get(f"{API}/{image_id.replace('_downsampled', '')}/").json()  # ISIC 2019 renamed some files
        clinical, thumb = j["metadata"].get("clinical", {}), THUMBS / f"{image_id}.jpg"
        if not thumb.exists():
            thumb.write_bytes(get(j["files"]["thumbnail_256"]["url"]).content)
        return dict(id=image_id, status="ok", lesion=clinical.get("lesion_id"), patient=clinical.get("patient_id"))

    THUMBS.mkdir(parents=True, exist_ok=True)
    x = images()
    if not META.exists():
        with ThreadPoolExecutor(10) as ex:
            META.write_text("\n".join(json.dumps(r) for r in ex.map(one, x.image_id)) + "\n", encoding="utf-8")
    if not SIBLINGS.exists():  # other archive images of the test lesions and patients
        m = pd.DataFrame(json.loads(v) for v in open(META)).set_index("id").loc[x.image_id[x.split_v1 == "test"]]

        def search(kv):
            url, found = f"{API}/search/?query={kv[0]}:{kv[1]}&limit=100", []
            while url:
                j = get(url).json()
                found += [v["isic_id"] for v in j["results"]]
                url = j.get("next")
            return dict(kind=kv[0], v=kv[1], ok=True, images=found)

        jobs = [("lesion_id", v) for v in m.lesion.dropna().unique()] + [("patient_id", v) for v in m.patient.dropna().unique()]
        with ThreadPoolExecutor(8) as ex:
            SIBLINGS.write_text(json.dumps(list(ex.map(search, jobs))), encoding="utf-8")


def with_ids():
    x = images()
    m = pd.DataFrame(json.loads(v) for v in open(META)).set_index("id")
    assert (m.status == "ok").all() and set(x.image_id) <= set(m.index)
    m19 = pd.read_csv(WORK / "raw" / "ISIC_2019_Training_Metadata.csv").set_index("image").lesion_id
    m20 = pd.read_csv(WORK / "raw" / "ISIC_2020_Training_GroundTruth_v2.csv").set_index("image_name")
    x["lesion"], x["patient"] = x.image_id.map(m.lesion), x.image_id.map(m.patient)
    x["lesion19"] = x.image_id.map(m19)
    x["lesion20"], x["patient20"] = x.image_id.map(m20.lesion_id), x.image_id.map(m20.patient_id)
    return x


# ------------------------------------------------------------------ match
_points = {}


def points(image_id):
    if image_id not in _points:
        g = cv2.imread(str(THUMBS / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        s = 384 / max(g.shape)
        g = cv2.createCLAHE(3, (8, 8)).apply(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC))
        k, d = cv2.SIFT_create(600, contrastThreshold=0.01).detectAndCompute(g, None)
        if d is not None:
            d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6))  # RootSIFT
        _points[image_id] = np.float32([q.pt for q in k]).reshape(-1, 2), d
    return _points[image_id]


def matched_points(pair):
    """Number of distinct places (8 px cells) that agree on one shift/rotation/zoom between the two pictures."""
    (pa, da), (pb, db) = points(pair[0]), points(pair[1])
    if da is None or db is None or min(len(da), len(db)) < 8:
        return 0
    good = [m for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2) if m.distance < 0.8 * n.distance]
    if len(good) < 5:
        return 0
    a, b = np.float32([pa[m.queryIdx] for m in good]), np.float32([pb[m.trainIdx] for m in good])
    t, inlier = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=4, maxIters=2000, confidence=0.999)
    if t is None or not 1 / 3 < np.hypot(t[0, 0], t[1, 0]) < 3:
        return 0
    return len({(int(u) // 8, int(v) // 8) for u, v in a[inlier.ravel() > 0]})


def chunk(pairs):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    return [matched_points(p) for p in pairs]


def match():
    from app.longitudinal.vision import Vision
    x, n = with_ids(), len(images())
    cache = DATA / "emb_thumb.npy"  # classifier embedding of each thumbnail, upright view
    if not cache.exists():
        vision = Vision(MODEL_DIR, threads=4)
        np.save(cache, np.stack([vision.encode(cv2.cvtColor(cv2.imread(str(THUMBS / f"{i}.jpg")), cv2.COLOR_BGR2RGB), views=1)[1][0]
                                 for i in x.image_id]))
    e = np.load(cache)
    e = e - e.mean(0)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    small = [cv2.resize(cv2.imread(str(THUMBS / f"{i}.jpg"), 0), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32) for i in x.image_id]

    def unit(a):
        return ((a - a.mean()) / (a.std() + 1e-3)).ravel() / 32

    upright, grey = np.stack([unit(a) for a in small]), np.zeros((n, n), np.float32)
    for k in range(4):
        for flip in (False, True):
            grey = np.maximum(grey, upright @ np.stack([unit(np.rot90(a, k)[:, ::-1] if flip else np.rot90(a, k)) for a in small]).T)
    pairs = set()
    for sim in (np.maximum(grey, grey.T), e @ e.T):
        sim = sim.copy()
        np.fill_diagonal(sim, -1)
        for i, row in enumerate(np.argpartition(-sim, NEIGHBOURS, axis=1)[:, :NEIGHBOURS]):
            pairs |= {(min(i, int(j)), max(i, int(j))) for j in row}
    for col in ("recod", "lesion", "patient"):
        for _, g in x[x[col].notna()].groupby(col):
            pairs |= {(a, b) for k, a in enumerate(g.index) for b in g.index[k + 1:]}
    pairs, ids = sorted(pairs), x.image_id.to_numpy()
    named = [(ids[a], ids[b]) for a, b in pairs]
    with ProcessPoolExecutor(6) as ex:
        found = [v for c in ex.map(chunk, [named[i:i + 400] for i in range(0, len(named), 400)]) for v in c]
    d = pd.DataFrame(named, columns=["a", "b"]).assign(points=found)
    d.to_csv(MATCHES, index=False)
    print(len(d), "pairs compared;", int((d.points >= MIN_POINTS).sum()), "with at least", MIN_POINTS, "matched points")


# ------------------------------------------------------------------ split
def join(ids, links):
    """Union-find: {image_id: group number}; groups are numbered in the order of their first image."""
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in links:
        parent[root(a)] = root(b)
    number = {}
    return {i: number.setdefault(root(i), len(number) + 1) for i in ids}


def crossing(x, group, col, parts):
    """Groups with images in more than one of the partitions, and the images they hold there."""
    d = x[x[col].isin(parts)].assign(g=x.image_id.map(group))
    n = d.groupby("g")[col].nunique()
    bad = d[d.g.isin(n[n > 1].index)]
    with_test = bad.groupby("g")[col].transform(lambda s: s.eq("test").any()).astype(bool) if len(bad) else pd.Series(dtype=bool)
    return {"groups": int((n > 1).sum()), "images": int(len(bad)), "groups_with_test": int(bad[with_test].g.nunique()),
            "test_images": int((bad[with_test][col] == "test").sum()), "other_images_next_to_test": int((bad[with_test][col] != "test").sum())}


def split():
    x, d = with_ids(), pd.read_csv(MATCHES)
    ids = list(x.image_id)
    pictures = list(d[d.points >= MIN_POINTS][["a", "b"]].itertuples(index=False, name=None))

    def chain(cols):
        return [(a, b) for c in cols for _, g in x[x[c].notna()].groupby(c) for a, b in zip(g.image_id, g.image_id[1:])]

    lesion, patient, recod = chain(["lesion", "lesion19", "lesion20"]), chain(["patient", "patient20"]), chain(["recod"])
    near, full = join(ids, pictures + recod), join(ids, pictures + recod + lesion + patient)
    x["group"] = x.image_id.map(full)
    seq = x[x.split_v1.notna()]

    test_groups = set(seq.group[seq.split_v1 == "test"])
    new = {}
    for g, part in seq.groupby("group"):
        if g in test_groups:
            new.update({i: "test" if s == "test" else "excluded" for i, s in zip(part.image_id, part.split_v1)})
        else:
            home = max(ORDER, key=lambda s: ((part.split_v1 == s).sum(), -ORDER.index(s)))
            new.update({i: home for i in part.image_id})
    x["split_v2"] = x.image_id.map(new)

    # test images whose lesion or patient the image models (U-Net, classifier) saw in training or model selection
    siblings, test_ids = json.loads(SIBLINGS.read_text(encoding="utf-8")), set(x.image_id[x.split_v1 == "test"])
    held_out = {i.replace("_downsampled", "") for i in pd.read_csv(MODEL_DIR / "classifier_test_per_image.csv").image_id}
    public = {i.replace("_downsampled", "") for i in pd.read_csv(WORK / "raw" / "ISIC_2019_Training_Metadata.csv").image}
    public |= set(pd.read_csv(WORK / "raw" / "ISIC_2020_Training_GroundTruth_v2.csv").image_name)
    seen17 = set(x.group[x.image_model_split.isin(["train", "val"])])
    key = {"lesion_id": "lesion", "patient_id": "patient"}
    seen_ids = {(key[s["kind"]], s["v"]) for s in siblings if (set(s["images"]) & public) - held_out - test_ids}
    x["image_models_saw_group"] = [bool(s == "test" and (g in seen17 or ("lesion", a) in seen_ids or ("patient", b) in seen_ids))
                                   for s, g, a, b in zip(x.split_v1, x.group, x.lesion, x.patient)]

    assert (x[x.split_v2.isin([*ORDER, "test"])].groupby("group").split_v2.nunique() == 1).all()
    out = x[["image_id", "source", "group", "image_model_split", "split_v1", "split_v2", "image_models_saw_group"]]
    out.to_csv(SPLIT_CSV, index=False, lineterminator="\n")

    used = set(T.Visits(str(WORK / "visits.npz")).lesions.image_id)
    u = x[x.image_id.isin(used)]
    moved = u[(u.split_v1 != u.split_v2)]
    wrong = {"known_pair_in_one_group": full["ISIC_0012756"] == full["ISIC_0013184"],
             "known_pair_in_one_group_by_picture_or_recod_only": near["ISIC_0012756"] == near["ISIC_0013184"],
             "known_pair_matched_points": int(d[(d.a == "ISIC_0012756") & (d.b == "ISIC_0013184")].points.max())}
    count = lambda g: {"images": len(g), "groups": len(set(g.values())), "groups_of_2_or_more": int((pd.Series(g).value_counts() > 1).sum())}  # noqa: E731
    report = {
        "method": "SIFT + RANSAC on 256 px thumbnails, plus ISIC lesion and patient ids, plus the earlier RECOD groups",
        "threshold_matched_points": MIN_POINTS, "pairs_compared": len(d), "pairs_above_threshold": len(pictures),
        "pairs_above_threshold_list": [list(p) for p in pictures],
        "ids_available": {c: int(x[c].notna().sum()) for c in ("lesion", "patient", "lesion19", "lesion20", "patient20")},
        "test_images_with_archive_lesion_id": int(x.lesion[x.split_v1 == "test"].notna().sum()),
        "test_images_with_archive_patient_id": int(x.patient[x.split_v1 == "test"].notna().sum()),
        "groups_by_picture_and_recod": count(near), "groups_with_ids": count(full), "known_pair": wrong,
        "test_groups": int(u.group[u.split_v2 == "test"].nunique()),
        "v1_split_crossing": {"pictures_and_recod_only": crossing(u, near, "split_v1", [*ORDER, "test"]),
                              "with_lesion_and_patient_ids": crossing(u, full, "split_v1", [*ORDER, "test"])},
        "v2_split_crossing": crossing(u, full, "split_v2", [*ORDER, "test"]),
        "image_models": {"test_images_sharing_a_group_with_isic2017_train_or_val": int(u.group[u.split_v1 == "test"].isin(seen17).sum()),
                         "test_images_flagged": int(u.image_models_saw_group.sum())},
        "sizes_v1": u.split_v1.value_counts().to_dict(), "sizes_v2": u.split_v2.value_counts().to_dict(),
        "moved": [dict(image_id=r.image_id, source=r.source, v1=r.split_v1, v2=r.split_v2) for r in moved.itertuples()],
        "split_file": SPLIT_CSV.relative_to(REPO).as_posix(), "split_sha256": text_sha256(SPLIT_CSV)}
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "grouping.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "pairs_above_threshold_list"}, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "match": match, "split": split}[sys.argv[1]]()
