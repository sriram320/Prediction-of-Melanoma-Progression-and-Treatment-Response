"""Reproduces the pool and split counts in training/v3/PROTOCOL.md (read-only: reads the ISIC metadata, writes nothing).

  D:\ml-venv\Scripts\python training/v3/count_pools.py      (needs pandas + pyarrow; run from the repository root)
"""
import hashlib, numpy as np, pandas as pd
M = "training/data/isic_serial/meta/"
m = pd.read_parquet(M + "ISIC_metadata.parquet")
d = m[m.lesion_id.notna() & m.acquisition_day.notna() & (m.image_type == "dermoscopic")]
days = d.groupby("lesion_id").acquisition_day.nunique(); d = d[d.lesion_id.isin(days[days >= 2].index)].copy()
dx3 = d.diagnosis_3.fillna("").str.lower(); d["lab"] = np.nan
d.loc[d.diagnosis_1.eq("Benign"), "lab"] = 0; d.loc[dx3.str.contains("melanoma") & ~dx3.str.contains("atypical"), "lab"] = 1
g20 = pd.read_csv(M + "ISIC_2020_Training_GroundTruth_v2.csv"); pat20 = dict(zip(g20.image_name, g20.patient_id))
h = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)
d["trained"] = [i in pat20 and h("20:" + pat20[i]) % 10 >= 2 for i in d.isic_id]
L = d.groupby("lesion_id").agg(patient=("patient_id", "first"), trained=("trained", "any"), lab=("lab", "max"), images=("isic_id", "size"),
                                visits=("acquisition_day", "nunique"), site=("anatom_site_1", "first"), age=("age_approx", "first"), sex=("sex", "first"),
                                fitz=("fitzpatrick_skin_type", "first"), attribution=("attribution", "first"))
test = set(pd.read_csv("vyshnavi/results/real_followup_isic_2026-12-20/lesions.csv").lesion_id)
L["her_test"] = L.index.isin(test); tp = set(L[L.her_test].patient)
P = L.groupby("patient").agg(trained=("trained", "any"), mel=("lab", "max"))
L["pool"] = np.where(L.patient.isin(tp), "A test patients", np.where(L.patient.map(P.trained), "C non-test, classifier trained on an image", "B non-test, no image the classifier trained on"))
def summ(x): return pd.Series(dict(patients=x.patient.nunique(), lesions=len(x), melanomas=int((x.lab == 1).sum()), mel_patients=x[x.lab == 1].patient.nunique(), images=int(x.images.sum())))
print(L.groupby("pool")[list(L.columns)].apply(summ).to_string())
# candidate patient split of pool A, stratified by melanoma patient, by hash order (seed string fixed in the protocol)
A = P[P.index.isin(tp)].copy(); A["h"] = [h("v3-split:" + p) for p in A.index]
A = A.sort_values(["mel", "h"]); A["half"] = np.arange(len(A)) % 2
A["half"] = (A.groupby("mel").cumcount() % 3 != 0).astype(int)
L["half"] = L.patient.map(A.half)
a = L[L.pool.str.startswith("A")]
for k, name in ((0, "A, one third (calibration)"), (1, "A, two thirds (test)")):
    x = a[a.half == k]; xt = x[x.her_test]
    print(name, "all lesions:", summ(x).to_dict(), "| of which her 634:", summ(xt).to_dict())

# (c) images used by v2's (and v0.1.0's) sequence model, against pools A and B
sg = pd.read_csv("training/sequence/paper_v2/split_grouped.csv")
print("v2 sequence split file: rows", len(sg), "sources", sg.source.value_counts().to_dict(), "| with a split_v2:", int(sg.split_v2.notna().sum()))
seq_ids = set(sg[sg.split_v2.notna()].image_id)
img_pool = d[["isic_id", "lesion_id"]].assign(pool=d.lesion_id.map(L.pool))
for p in sorted(img_pool.pool.unique()):
    x = img_pool[img_pool.pool == p]
    print(f"  {p}: images in v2's sequence data {int(x.isic_id.isin(seq_ids).sum())}; any split-file row {int(x.isic_id.isin(set(sg.image_id)).sum())}")
seqsplit = dict(zip(sg.image_id, sg.split_v2))
for p in sorted(img_pool.pool.unique()):
    x = img_pool[(img_pool.pool == p) & img_pool.isic_id.isin(seq_ids)]
    if len(x):
        les = L.loc[x.lesion_id.unique()]
        print(f"  {p}: by v2 sequence split {x.isic_id.map(seqsplit).value_counts().to_dict()}; lesions {len(les)}, melanomas {int((les.lab == 1).sum())}, patients {les.patient.nunique()}")
