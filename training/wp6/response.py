"""WP6 (training/wp6/PROTOCOL.md): response to anti-PD-1 from pre-treatment tumour data. Run with D:\\ml-venv Python.

    response.py download | counts | fit | test
"""
import json
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA, OUT = Path("D:/datasets/cbioportal"), REPO / "results" / "wp6_2026-12-24"
FROZEN, API = Path(__file__).with_name("frozen_model.json"), "https://www.cbioportal.org/api/"
STUDIES = {"Liu 2019": "mel_iatlas_liu_2019", "Riaz 2017": "mel_iatlas_riaz_nivolumab_2017", "Hugo 2016": "mel_iatlas_hugo_ucla_2016"}
ORIGINAL_LIU = "mel_dfci_2019"
SIGNATURES = ["IglesiaVincent_CD8", "Module3_IFN_Score", "MHC_Class_II", "TGFB_Score"]
INPUTS = ["log2(TMB + 1)", *SIGNATURES]
CS, TOLERANCE, REPEATS, N_BOOT = (0.001, 0.01, 0.1, 1.0, 10.0), 0.005, 20, 2000


def call(path, body=None):
    req = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Accept": "application/json", "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    for s in (*STUDIES.values(), ORIGINAL_LIU):
        d = {k: call(f"studies/{s}/{k}?pageSize=10000") for k in ("patients", "samples")}
        for k in ("patient", "sample"):
            d[k] = call(f"studies/{s}/clinical-data?clinicalDataType={k.upper()}&pageSize=1000000")
        if s != ORIGINAL_LIU:
            d["signatures"] = call(f"generic_assay_data/{s}_gene_signatures/fetch",
                                   {"sampleIds": [x["sampleId"] for x in d["samples"]], "genericAssayStableIds": SIGNATURES})
        (DATA / f"wp6_{s}.json").write_text(json.dumps(d), encoding="utf-8")
        print(s, len(d["patients"]), "patients,", len(d["samples"]), "samples")


def read(study):
    d = json.loads((DATA / f"wp6_{study}.json").read_text(encoding="utf-8"))
    rows = {x["sampleId"]: {"patient": x["patientId"]} for x in d["samples"]}
    for r in d["sample"]:
        rows[r["sampleId"]][r["clinicalAttributeId"]] = r["value"]
    for r in d.get("signatures", []):
        rows[r["sampleId"]][r["genericAssayStableId"]] = float(r["value"])
    return rows


def cohort(name):
    """(inputs standardised within the study, response 0/1, log2(TMB+1), counts)"""
    rows = list(read(STUDIES[name]).values())
    n = dict(patients=len({r["patient"] for r in rows}), samples=len(rows))
    during = set()
    if name == "Liu 2019":
        d = json.loads((DATA / f"wp6_{ORIGINAL_LIU}.json").read_text(encoding="utf-8"))
        during = {r["patientId"] for r in d["patient"] if r["clinicalAttributeId"] == "BIOPSY_CONTEXT" and r["value"] == "On-PD1"}
    pre = [r for r in rows if r["SAMPLE_TREATMENT"] == "Pre" and r["patient"] not in during]
    assert len({r["patient"] for r in pre}) == len(pre), "more than one pre-treatment sample for a patient"
    n["pre_treatment_patients"] = len(pre)
    n["missing_response"] = sum("RESPONSE" not in r for r in pre)
    n["missing_tmb"] = sum("TMB_NONSYNONYMOUS" not in r for r in pre)
    n["missing_expression"] = sum(any(s not in r for s in SIGNATURES) for r in pre)
    use = sorted((r for r in pre if "RESPONSE" in r and "TMB_NONSYNONYMOUS" in r and all(s in r for s in SIGNATURES)), key=lambda r: r["patient"])
    kinds = Counter(r["RESPONSE"] for r in use)
    assert set(kinds) <= {"Complete Response", "Partial Response", "Stable Disease", "Progressive Disease"}, kinds
    y = np.array([r["RESPONSE"] in ("Complete Response", "Partial Response") for r in use], int)
    X = np.array([[np.log2(float(r["TMB_NONSYNONYMOUS"]) + 1), *(r[s] for s in SIGNATURES)] for r in use], float)
    n.update(included=len(use), responders=int(y.sum()), non_responders=int((1 - y).sum()), best_response=dict(kinds))
    return (X - X.mean(0)) / X.std(0), y, n


def auroc(y, s):
    a, b = s[y == 1], s[y == 0]
    return float(((a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum()) / (len(a) * len(b)))


def counts():
    OUT.mkdir(parents=True, exist_ok=True)
    c = {k: cohort(k)[2] for k in STUDIES}
    (OUT / "counts.json").write_text(json.dumps(c, indent=1), encoding="utf-8")
    print(json.dumps(c, indent=1))


def fit():
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    assert not FROZEN.exists(), "already frozen"
    X, y, n = cohort("Liu 2019")
    make = lambda C: LogisticRegression(C=C, class_weight="balanced", max_iter=10000)  # noqa: E731
    cv = {}
    for C in CS:
        each = []
        for seed in range(REPEATS):
            o = np.zeros(len(y))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
                o[b] = make(C).fit(X[a], y[a]).decision_function(X[b])
            each.append(auroc(y, o))
        cv[C] = [float(np.mean(each)), float(np.std(each))]
    C = min(c for c in CS if cv[c][0] >= max(v[0] for v in cv.values()) - TOLERANCE)
    m = make(C).fit(X, y)
    FROZEN.write_text(json.dumps(dict(
        model="L2 logistic regression, inputs standardised within the study", inputs=INPUTS, coef=m.coef_[0].tolist(), intercept=float(m.intercept_[0]),
        C=C, cv_auroc_mean_sd={str(k): v for k, v in cv.items()}, liu_tmb_auroc=auroc(y, X[:, 0]), trained_on=n, sklearn=sklearn.__version__), indent=1), encoding="utf-8")
    print(FROZEN.read_text(encoding="utf-8"))


def test():
    result = OUT / "test.json"
    if result.exists():
        raise SystemExit("already tested; it is not tested again")
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(FROZEN), str(Path(__file__)), str(Path(__file__).with_name("PROTOCOL.md"))],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert FROZEN.exists() and not dirty, "commit the frozen model first"
    f = json.loads(FROZEN.read_text(encoding="utf-8"))
    parts = {}
    for k in ("Riaz 2017", "Hugo 2016"):
        X, y, n = cohort(k)
        parts[k] = (y, X @ np.array(f["coef"]) + f["intercept"], X[:, 0], n)
    rng, res = np.random.default_rng(0), {}
    for name, use in {"Riaz 2017": ["Riaz 2017"], "Hugo 2016": ["Hugo 2016"], "Both (primary)": list(parts)}.items():
        y, s, t = (np.concatenate([parts[k][i] for k in use]) for i in range(3))
        study = np.concatenate([[k] * len(parts[k][0]) for k in use])
        groups = [np.flatnonzero((study == k) & (y == v)) for k in use for v in (0, 1)]
        boot = []
        for _ in range(N_BOOT):
            i = np.concatenate([rng.choice(g, len(g)) for g in groups])
            a, b = auroc(y[i], s[i]), auroc(y[i], t[i])
            boot.append((a, b, a - b))
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        a, b = auroc(y, s), auroc(y, t)
        res[name] = dict(patients=len(y), responders=int(y.sum()), **{k: dict(value=v, ci=[float(lo[j]), float(hi[j])]) for j, (k, v) in
                                                                    enumerate({"model": a, "tmb": b, "difference": a - b}.items())})
    p = res["Both (primary)"]
    verdict = ["The model was shown to be better than chance." if p["model"]["ci"][0] > 0.5 else "The model was not shown to be better than chance.",
               "It was shown to be better than mutation burden alone." if p["difference"]["ci"][0] > 0 else "It was not shown to be better than mutation burden alone."]
    result.write_text(json.dumps(dict(results=res, verdict=verdict), indent=1), encoding="utf-8")
    c = {k: cohort(k)[2] for k in STUDIES}
    v = lambda d, sign="": f"{d['value']:{sign}.2f} ({d['ci'][0]:{sign}.2f} to {d['ci'][1]:{sign}.2f})"  # noqa: E731
    L = ["# WP6 results: response to anti-PD-1 treatment", "", "Protocol: `training/wp6/PROTOCOL.md`. Trained on Liu only, frozen and committed, then tested once.", "",
         "**" + " ".join(verdict) + "**", "", "| Test study | Patients | Responders | Model AUROC (95 %) | Mutation burden alone (95 %) | Difference (95 %) |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {r['patients']} | {r['responders']} | {v(r['model'])} | {v(r['tmb'])} | {v(r['difference'], '+')} |" for k, r in res.items()]
    cvb = f["cv_auroc_mean_sd"][str(f["C"])][0]
    L += ["", f"Liu, cross-validation: model {cvb:.2f} (C = {f['C']}); mutation burden alone {f['liu_tmb_auroc']:.2f}.", "",
          "Weights (standardised inputs): " + ", ".join(f"{i} {w:+.2f}" for i, w in zip(f["inputs"], f["coef"])) + ".", "", "## Patients", "",
          "| Study | Patients | Pre-treatment sample | No response recorded | No mutation burden | No expression | Included | Responders | Non-responders |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {n['patients']} | {n['pre_treatment_patients']} | {n['missing_response']} | {n['missing_tmb']} | {n['missing_expression']} | {n['included']} | {n['responders']} | {n['non_responders']} |" for k, n in c.items()]
    L += ["", "Limits: small retrospective studies; inputs are standardised within a study, so the score has no meaning for a single new patient; Hugo has no",
          "patient with stable disease, which makes its test easier. Not connected to the website; not for clinical use.", "",
          "Data: cBioPortal and CRI iAtlas, Open Database License 1.0; Liu 2019 (PMID 31792460), Riaz 2017 (29033130), Hugo 2016 (26997480).", ""]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    {"download": download, "counts": counts, "fit": fit, "test": test}[sys.argv[1]]()
