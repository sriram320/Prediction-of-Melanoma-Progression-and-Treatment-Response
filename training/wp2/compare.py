"""WP2: does stage 1 improve with age, sex and body site? Shortcut checks and SHAP (training/wp2/PROTOCOL.md).

Steps 1-4 read pool C (the v3 training lesions) only. Step 5 reads the scored calibration lesions to explain stage 1.
No test lesion is read. Nothing frozen for v3 is written. Run from the repository root with D:\\ml-venv\\Scripts\\python.exe.
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v3"))
import train as v3  # noqa: E402  (GRID, make, ORDER, TIE, K, REPEATS, bootstrap_rows; main() is not run)
import treeshap as ts  # noqa: E402
from clinical import CLINICAL7, SOURCES, clinical  # noqa: E402
from common import REPO, WORK, Log, eta  # noqa: E402
from export import export  # noqa: E402
from features import FEAT34, folds, table  # noqa: E402

sys.path.insert(0, str(REPO / "ml_service"))
from app.longitudinal import tabular  # noqa: E402

FEAT41 = FEAT34 + CLINICAL7
OUT = REPO / "results" / "wp2_2026-12-23"
FIG = OUT / "figures"
DATA = REPO / "training" / "data" / "wp2"
N_BOOT, CLOSE = 2000, 0.05
QUICK = "--quick" in sys.argv   # dry run: small grid, 1 repeat, 50 resamples, 200 calibration lesions, output to --out
FROZEN = json.loads((HERE.parent / "v3" / "frozen.json").read_text(encoding="utf-8"))
FIXED = ("forest", FROZEN["stage1"]["setting"])


# ---------------------------------------------------------------------------------------------------- helpers
def auroc(y, s):
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_indices(groups, seed=0, n=None):
    n = n or N_BOOT
    pats = np.unique(groups)
    rows = {p: np.flatnonzero(groups == p) for p in pats}
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows[p] for p in rng.choice(pats, len(pats), replace=True)]) for _ in range(n)]


def mean_auroc(y, S, idx=None):
    if idx is None:
        return float(np.mean([auroc(y, s) for s in S]))
    return float(np.nanmean([auroc(y[idx], s[idx]) for s in S]))


def paired(y, A, B, boots):
    point = float(np.mean([auroc(y, a) - auroc(y, b) for a, b in zip(A, B)]))
    bs = [np.nanmean([auroc(y[i], a[i]) - auroc(y[i], b[i]) for a, b in zip(A, B)]) for i in boots]
    lo, hi = np.nanquantile(bs, [0.025, 0.975])
    return dict(difference=point, ci=[float(lo), float(hi)], above_zero=bool(lo > 0))


def single(y, S, boots):
    bs = [mean_auroc(y, S, i) for i in boots]
    return dict(auroc=mean_auroc(y, S), ci=[float(v) for v in np.nanquantile(bs, [0.025, 0.975])])


def cross_val(make_model, X, y, fold_of, state, line, proba_cols=1):
    """Out-of-fold scores, one row per repeat (or (repeat, n, classes) when proba_cols > 1)."""
    oof = np.zeros((len(v3.REPEATS), len(y))) if proba_cols == 1 else np.zeros((len(v3.REPEATS), len(y), proba_cols))
    for ri, r in enumerate(v3.REPEATS):
        for k in range(v3.K):
            state["line"] = f"{line} | repeat {ri + 1}/{len(v3.REPEATS)} fold {k + 1}/{v3.K}"
            trn, val = fold_of[r] != k, fold_of[r] == k
            m = make_model().fit(X[trn], y[trn])
            p = m.predict_proba(X[val])
            oof[ri, val] = p[:, 1] if proba_cols == 1 else p
    return oof


def choose(cv: pd.DataFrame):
    best = cv.loc[cv.groupby("family").cv_auroc.idxmax()].set_index("family")
    top = best.cv_auroc.max()
    family = next(f for f in v3.ORDER if best.loc[f, "cv_auroc"] >= top - v3.TIE)
    return family, json.loads(best.loc[family, "setting"]), best


def key(family, s):
    return f"{family}|{json.dumps(s)}"


# ---------------------------------------------------------------------------------------------------- main
def main():
    global OUT, FIG, DATA, N_BOOT
    if QUICK:
        OUT = Path(sys.argv[sys.argv.index("--out") + 1])
        FIG, DATA, N_BOOT = OUT / "figures", OUT / "data", 50
        v3.GRID = {f: (g[:1] + [FIXED[1]] if f == "forest" else g[:1]) for f, g in v3.GRID.items()}
        v3.REPEATS = (0,)
    log = Log("wp2_quick" if QUICK else "wp2")
    state = dict(line="starting")
    stop = threading.Event()
    threading.Thread(target=lambda: [log(state["line"]) for _ in iter(lambda: stop.wait(10), True)], daemon=True).start()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    res = dict(protocol="training/wp2/PROTOCOL.md", features34=FEAT34, clinical7=CLINICAL7)
    t_start = time.time()

    # ------------------------------------------------------------------ 1 data
    log.header("STEP 1 of 5: POOL C LESIONS AND CLINICAL INPUTS (no calibration or test lesion is read)")
    tr_all = table({"train"}, safety=False)
    tr = tr_all[tr_all.scored].reset_index(drop=True)
    cl = clinical(tr.lesion_id)
    tr = tr.merge(cl, on="lesion_id", how="left", validate="one_to_one")
    assert set(tr.source) <= set(SOURCES), f"unexpected source in pool C: {set(tr.source) - set(SOURCES)}"
    y, g, src = tr.label.to_numpy(int), tr.patient_id.to_numpy(), tr.source.to_numpy()
    X34, X41 = tr[FEAT34].to_numpy(float), tr[FEAT41].to_numpy(float)
    res["data"] = dict(lesions=len(tr_all), scored=len(tr), melanomas=int(y.sum()), patients=int(len(np.unique(g))),
                       melanoma_patients=int(tr[tr.label == 1].patient_id.nunique()),
                       missing={c: float(tr[c].isna().mean()) for c in ("age", "sex_male")} | {"site": float(tr.site_missing.mean())})
    log(f"pool C: {len(tr_all):,} lesions, {len(tr):,} scored, {int(y.sum())} melanomas, {len(np.unique(g))} patients; "
        f"missing: age {tr.age.isna().mean():.1%}, sex {tr.sex_male.isna().mean():.1%}, site {tr.site_missing.mean():.1%}")
    fold_of = {r: folds(g, y, v3.K, seed=r) for r in v3.REPEATS}
    boots = boot_indices(g)

    # ------------------------------------------------------------------ 2 cross-validation
    log.header("STEP 2 of 5: STAGE 1 CROSS-VALIDATION WITHOUT (34) AND WITH (41) CLINICAL INPUTS, v3 grid and folds")
    n_fits = 2 * sum(len(v) for v in v3.GRID.values()) * len(v3.REPEATS) * v3.K
    done, t0, oof, cvs = 0, time.time(), {}, {}
    for name, X in (("FEAT34", X34), ("FEAT41", X41)):
        rows = []
        for family in v3.ORDER:
            for s in v3.GRID[family]:
                line = f"training: {name} | model {family} | setting {v3.label(s)} | fits {done:,}/{n_fits:,} | time left {eta(done, n_fits, t0)}"
                o = cross_val(lambda: v3.make(family, s, seed=0), X, y, fold_of, state, line)
                done += len(v3.REPEATS) * v3.K
                oof[(name, key(family, s))] = o
                aucs = [roc_auc_score(y, r) for r in o]
                rows.append(dict(family=family, setting=json.dumps(s), cv_auroc=float(np.mean(aucs)),
                                 repeat_aurocs=json.dumps([round(v, 5) for v in aucs])))
                log(f"training: {name} | model {family} | setting {v3.label(s)} | cross-validation AUROC {np.mean(aucs):.4f}")
        cvs[name] = pd.DataFrame(rows)
        cvs[name].to_csv(OUT / f"cv_{name.lower()}.csv", index=False)

    ref = pd.read_csv(HERE.parent / "v3" / "cv_stage1.csv")
    m = cvs["FEAT34"].merge(ref[["family", "setting", "cv_auroc"]], on=["family", "setting"], suffixes=("", "_v3"))
    worst = float((m.cv_auroc - m.cv_auroc_v3).abs().max()) if len(m) == len(ref) == len(cvs["FEAT34"]) else np.inf
    res["reproduction_of_v3_cv"] = dict(settings=len(m), max_abs_difference=worst)
    log(f"reproduction of training/v3/cv_stage1.csv: {len(m)} of {len(ref)} settings matched, largest difference {worst:.2e}")
    if QUICK:
        sub = m[m.cv_auroc.notna()]
        log("quick run: the reproduction check is not applicable (1 repeat, small grid)")
    elif worst > 1e-9:
        log("STOPPED: the FEAT34 cross-validation does not reproduce v3 (> 1e-9). Nothing else is computed.")
        stop.set()
        sys.exit(1)

    chosen = {}
    for name in ("FEAT34", "FEAT41"):
        family, s, best = choose(cvs[name])
        chosen[name] = (family, s)
        res[f"chosen_{name}"] = dict(family=family, setting=s, cv_auroc=float(best.loc[family, "cv_auroc"]),
                                     best_per_family={f: dict(setting=json.loads(best.loc[f, "setting"]),
                                                              cv_auroc=float(best.loc[f, "cv_auroc"])) for f in v3.ORDER})
        log(f"CHOSEN {name}: {family} ({v3.label(s)}), cross-validation AUROC {best.loc[family, 'cv_auroc']:.4f}")
    A = oof[("FEAT41", key(*chosen["FEAT41"]))]
    B = oof[("FEAT34", key(*chosen["FEAT34"]))]

    # ------------------------------------------------------------------ 3 comparison
    log.header("STEP 3 of 5: PAIRED AUROC DIFFERENCE (41 minus 34), 2,000 patient-bootstrap resamples")
    state["line"] = "comparison: bootstrap of the primary difference"
    prim = paired(y, A, B, boots)
    state["line"] = "comparison: bootstrap of the fixed-setting difference"
    fixed = paired(y, oof[("FEAT41", key(*FIXED))], oof[("FEAT34", key(*FIXED))], boots)
    helps = prim["above_zero"]
    res["primary"] = prim | dict(rule="clinical data helps only if the lower end of the 95 % interval is above zero",
                                 decision="clinical data helps" if helps else "clinical data was not shown to improve stage 1")
    res["sensitivity_fixed_v3_setting"] = fixed | dict(setting=FIXED[1])
    log(f"primary: {prim['difference']:+.4f} ({prim['ci'][0]:+.4f} to {prim['ci'][1]:+.4f}) -> {res['primary']['decision'].upper()}")
    log(f"fixed v3 setting: {fixed['difference']:+.4f} ({fixed['ci'][0]:+.4f} to {fixed['ci'][1]:+.4f}) (not used for the decision)")

    # ------------------------------------------------------------------ 4 shortcut checks
    log.header("STEP 4 of 5: SHORTCUT CHECKS (image source)")
    sc = {}
    S3 = np.stack([(src == s).astype(float) for s in SOURCES], 1)
    o = cross_val(lambda: v3.make("logistic", dict(C=1.0)), S3, y, fold_of, state, "shortcut: source alone")
    sc["source_alone"] = single(y, o, boots)
    X7 = tr[CLINICAL7].to_numpy(float)
    o = cross_val(lambda: v3.make("logistic", dict(C=1.0)), X7, y, fold_of, state, "shortcut: clinical alone (logistic)")
    sc["clinical_alone_logistic"] = single(y, o, boots)
    o = cross_val(lambda: v3.make(*FIXED, seed=0), X7, y, fold_of, state, "shortcut: clinical alone (forest)")
    sc["clinical_alone_forest_v3_setting"] = single(y, o, boots)
    code = np.array([SOURCES.index(s) for s in src])
    majority = float(np.bincount(code).max() / len(code))
    for name, X in (("clinical_to_source", X7), ("change_features_to_source", X34)):
        mk = lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),  # noqa: E731
                                   LogisticRegression(C=1.0, max_iter=10000))
        P = cross_val(mk, X, code, fold_of, state, f"shortcut: {name}", proba_cols=len(SOURCES))
        acc = float(np.mean([(p.argmax(1) == code).mean() for p in P]))
        ovr = {s: float(np.mean([auroc((code == i).astype(int), p[:, i]) for p in P])) for i, s in enumerate(SOURCES)}
        sc[name] = dict(accuracy=acc, majority_baseline=majority, one_vs_rest_auroc=ovr)
    by = {}
    for s in SOURCES:
        r = src == s
        d = dict(lesions=int(r.sum()), melanomas=int(y[r].sum()), melanoma_patients=int(len(np.unique(g[r & (y == 1)]))),
                 patients=int(len(np.unique(g[r]))))
        if s != "UQ":
            d |= dict(auroc_FEAT34=mean_auroc(y[r], B[:, r]), auroc_FEAT41=mean_auroc(y[r], A[:, r]))
        by[s] = d
    msk = src == "MSK"
    state["line"] = "shortcut: within-MSK bootstrap"
    by["MSK"]["paired_difference"] = paired(y[msk], A[:, msk], B[:, msk], boot_indices(g[msk]))
    sc["by_source"] = by
    sc["site_by_source"] = {s: {c: int(v) for c, v in d.items()} for s, d in
                            pd.crosstab(tr.source, tr.anatom_site_1).to_dict(orient="index").items()}
    seen_msk = by["MSK"]["paired_difference"]["difference"] > 0
    close = sc["clinical_alone_logistic"]["auroc"] >= sc["source_alone"]["auroc"] - CLOSE
    sc["reading_rule"] = dict(seen_within_msk=bool(seen_msk), clinical_alone_close_to_source_alone=bool(close),
                              gain_may_come_from_source=bool(helps and (not seen_msk or close)))
    res["shortcuts"] = sc
    log(f"source alone AUROC {sc['source_alone']['auroc']:.3f}; clinical alone {sc['clinical_alone_logistic']['auroc']:.3f} "
        f"(forest {sc['clinical_alone_forest_v3_setting']['auroc']:.3f})")
    for name in ("clinical_to_source", "change_features_to_source"):
        log(f"{name}: accuracy {sc[name]['accuracy']:.3f} (largest-source baseline {majority:.3f}); one-vs-rest AUROC "
            + ", ".join(f"{k} {v:.3f}" for k, v in sc[name]["one_vs_rest_auroc"].items()))
    pdm = by["MSK"]["paired_difference"]
    log(f"within MSK ({by['MSK']['lesions']} lesions, {by['MSK']['melanomas']} melanomas): 34 {by['MSK']['auroc_FEAT34']:.3f}, "
        f"41 {by['MSK']['auroc_FEAT41']:.3f}, difference {pdm['difference']:+.4f} ({pdm['ci'][0]:+.4f} to {pdm['ci'][1]:+.4f})")

    # ------------------------------------------------------------------ 5 SHAP
    log.header("STEP 5 of 5: SHAP FOR THE CHOSEN STAGE 1 (explained on the scored calibration lesions)")
    if helps:
        family, setting = chosen["FEAT41"]
        feats, X_fit, which = FEAT41, X41, "FEAT41 model refitted as 5 patient-bootstrap members (explanation only, not frozen)"
    else:
        family, setting = FROZEN["stage1"]["family"], FROZEN["stage1"]["setting"]
        feats, X_fit, which = FEAT34, X34, "frozen v3 stage 1 (5 members, read-only)"
    log(f"model explained: {which}; {family} ({v3.label(setting)})")
    members, covers = [], []
    for i in range(v3.MEMBERS):
        state["line"] = f"SHAP: refitting member {i + 1}/{v3.MEMBERS} for node weights"
        idx = v3.bootstrap_rows(g, seed=i)
        mdl = v3.make(family, setting, seed=i).fit(X_fit[idx], y[idx])
        d = json.loads(json.dumps(export(mdl)))
        if not helps:
            frozen_d = json.loads((WORK / "model" / f"stage1_member_{i}.json").read_text(encoding="utf-8"))
            if d != frozen_d:
                log(f"STOPPED: the refitted member {i} is not identical to the frozen file. No SHAP is computed.")
                stop.set()
                sys.exit(1)
        if family == "forest":
            for t, est in zip(d["trees"], mdl.estimators_):
                t["cover"] = est.tree_.weighted_n_node_samples.tolist()
        elif family == "boosting":
            for t, (pred,) in zip(d["trees"], mdl._predictors):
                t["cover"] = pred.nodes["count"].astype(float).tolist()
        members.append(d)
    log("refitted members are identical to the frozen files" if not helps else "members refitted")

    cal_all = table({"calibration"}, safety=False)
    cal = cal_all[cal_all.scored].reset_index(drop=True)
    if QUICK:
        cal = cal.iloc[:200].reset_index(drop=True)
    if helps:
        cal = cal.merge(clinical(cal.lesion_id), on="lesion_id", how="left", validate="one_to_one")
    Xc = cal[feats].to_numpy(float)
    yc = cal.label.to_numpy(int)
    score = np.mean([tabular.member_proba(d, Xc) for d in members], 0)
    F = len(feats)
    t0, n_trees = time.time(), sum(len(d.get("trees", [])) for d in members)
    if family == "logistic":
        phis, bases = [], []
        for d in members:
            Z = Xc.copy()
            ind = Z[:, d["indicator_features"]]
            Z = np.where(np.isnan(Z), np.asarray(d["impute"]), Z)
            Z = np.hstack([Z, np.isnan(ind).astype(float)])
            Z = (Z - np.asarray(d["mean"])) / np.asarray(d["scale"])
            c = np.asarray(d["coef"])
            ph = c * (Z - Z.mean(0))
            phi_full = ph[:, :F].copy()
            for j, f in enumerate(d["indicator_features"]):
                phi_full[:, f] += ph[:, F + j]
            phis.append(phi_full)
            bases.append(float(d["intercept"] + c @ Z.mean(0)))
        scale_note = "log-odds (mean over members)"
        target = np.mean([np.log(p / (1 - p)) for p in (tabular.member_proba(d, Xc) for d in members)], 0)
    else:
        Xs = Xc.astype(np.float32).astype(float) if family == "forest" else Xc
        phis, bases, done = [], [], 0
        for mi, d in enumerate(members):
            acc = np.zeros((len(Xs), F))
            for t in d["trees"]:
                acc += ts.tree_shap(t, Xs, F)
                done += 1
                state["line"] = (f"SHAP: member {mi + 1}/{len(members)} | trees {done:,}/{n_trees:,} | "
                                 f"{len(Xs):,} lesions | time left {eta(done, n_trees, t0)}")
            ev = [ts.expected_value(t) for t in d["trees"]]
            if family == "forest":
                phis.append(acc / len(d["trees"]))
                bases.append(float(np.mean(ev)))
            else:
                phis.append(acc)
                bases.append(float(d["baseline"] + np.sum(ev)))
        scale_note = "probability" if family == "forest" else "log-odds (mean over members)"
        target = score if family == "forest" else np.mean(
            [np.log(p / (1 - p)) for p in (tabular.member_proba(d, Xc) for d in members)], 0)
    phi, base = np.mean(phis, 0), float(np.mean(bases))
    local = float(np.abs(base + phi.sum(1) - target).max())
    log(f"SHAP done in {time.time() - t0:.0f} s; local accuracy: largest |base + sum(SHAP) - model output| = {local:.2e}")
    brute = None
    if family in ("forest", "boosting"):
        picks = [t for t in members[0]["trees"] if len({f for f, l in zip(t["feature"], t["left"]) if l >= 0}) <= 14][:3]
        Xb = (Xc.astype(np.float32).astype(float) if family == "forest" else Xc)[:5]
        brute = 0.0
        for k, t in enumerate(picks):
            state["line"] = f"SHAP check: brute force on tree {k + 1}/3"
            for s in range(len(Xb)):
                brute = max(brute, float(np.abs(ts.tree_shap(t, Xb[s:s + 1], F)[0] - ts.brute_force(t, Xb[s], F)).max()))
        log(f"brute-force check on 3 trees x 5 lesions: largest difference {brute:.2e}")
    if local > 1e-9 or (brute is not None and brute > 1e-12):
        log("STOPPED: a SHAP check failed. No figure is drawn.")
        stop.set()
        sys.exit(1)
    pd.DataFrame(phi, columns=feats).assign(lesion_id=cal.lesion_id, label=yc, score=score).to_csv(DATA / "shap_calibration.csv", index=False)

    mean_abs = pd.Series(np.abs(phi).mean(0), index=feats).sort_values(ascending=False)
    ex_ids = dict(highest_scored_melanoma=int(np.flatnonzero(yc == 1)[np.argmax(score[yc == 1])]),
                  lowest_scored_melanoma=int(np.flatnonzero(yc == 1)[np.argmin(score[yc == 1])]),
                  highest_scored_benign=int(np.flatnonzero(yc == 0)[np.argmax(score[yc == 0])]))
    examples = {}
    for name, r in ex_ids.items():
        top = np.argsort(-np.abs(phi[r]))[:10]
        examples[name] = dict(lesion_id=cal.lesion_id[r], label=int(yc[r]), stage1_score=float(score[r]),
                              top10=[dict(feature=feats[j], value=None if np.isnan(Xc[r, j]) else float(Xc[r, j]),
                                          shap=float(phi[r, j])) for j in top])
    res["shap"] = dict(model=which, family=family, setting=setting, scale=scale_note, lesions=len(cal),
                       melanomas=int(yc.sum()), base_value=base, local_accuracy_max_error=local,
                       brute_force_max_error=brute, mean_abs_shap=mean_abs.round(6).to_dict(), examples=examples)
    figures(phi, Xc, feats, mean_abs, examples, ex_ids, base, scale_note, log)

    res["run_seconds"] = round(time.time() - t_start)
    (OUT / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_md(res)
    stop.set()
    log.header("WP2 SUMMARY")
    log(f"decision: {res['primary']['decision']} | difference {prim['difference']:+.4f} ({prim['ci'][0]:+.4f} to {prim['ci'][1]:+.4f})")
    log(f"gain may come from source: {sc['reading_rule']['gain_may_come_from_source']} | results in {OUT}")


# ---------------------------------------------------------------------------------------------------- figures
def figures(phi, X, feats, mean_abs, examples, ex_ids, base, scale_note, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    ink, blue, orange, grey = "#1F2421", "#0072B2", "#D55E00", "#9AA09A"   # Okabe-Ito blue and vermilion
    top = list(mean_abs.index[:15])
    unit = "SHAP value (probability)" if scale_note == "probability" else "SHAP value (log-odds)"

    def save(fig, name):
        for ext in ("png", "svg"):
            fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # summary: SHAP against feature value (rank within feature), top 15
    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    rng = np.random.default_rng(0)
    for row, f in enumerate(reversed(top)):
        j = feats.index(f)
        v, s = X[:, j], phi[:, j]
        ok = ~np.isnan(v)
        rank = np.full(len(v), np.nan)
        rank[ok] = (rankdata(v[ok]) - 1) / max(ok.sum() - 1, 1)
        jitter = rng.uniform(-0.3, 0.3, len(v))
        ax.scatter(s[~ok], row + jitter[~ok], s=3, c=grey, linewidths=0, alpha=0.6, rasterized=True)
        sc = ax.scatter(s[ok], row + jitter[ok], s=3, c=rank[ok], cmap="cividis", vmin=0, vmax=1, linewidths=0, alpha=0.8,
                        rasterized=True)
    ax.axvline(0, color=ink, lw=0.6)
    ax.set_yticks(range(len(top)), list(reversed(top)))
    ax.set_xlabel(unit)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Feature value (rank within feature; grey = missing)")
    cb.set_ticks([0, 1], labels=["low", "high"])
    save(fig, "shap_summary")

    fig, ax = plt.subplots(figsize=(3.5, 4.0))
    ax.barh(range(len(top)), mean_abs[top][::-1].to_numpy(), color=blue, height=0.7)
    ax.set_yticks(range(len(top)), list(reversed(top)))
    ax.set_xlabel(f"Mean |{unit}|")
    save(fig, "shap_mean_abs")

    titles = dict(highest_scored_melanoma="Melanoma with the highest stage-1 score",
                  lowest_scored_melanoma="Melanoma with the lowest stage-1 score",
                  highest_scored_benign="Benign lesion with the highest stage-1 score")
    for name, e in examples.items():
        fig, ax = plt.subplots(figsize=(3.5, 3.2))
        rows = e["top10"][::-1]
        vals = [r["shap"] for r in rows]
        ax.barh(range(len(rows)), vals, color=[orange if v > 0 else blue for v in vals], height=0.7)
        names = [r["feature"] + " = " + ("missing" if r["value"] is None else format(r["value"], ".3g")) for r in rows]
        ax.set_yticks(range(len(rows)), names)
        ax.axvline(0, color=ink, lw=0.6)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_xlabel(unit + "\nvermilion raises the score, blue lowers it")
        ax.set_title(f"{titles[name]}\n{e['lesion_id']}: score {e['stage1_score']:.3f}, base value {base:.3f}", fontsize=8)
        save(fig, f"shap_example_{name}")
    log(f"figures written to {FIG}")


def write_md(r):
    p, f, sc, sh = r["primary"], r["sensitivity_fixed_v3_setting"], r["shortcuts"], r["shap"]
    ci = lambda d: f"{d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}"  # noqa: E731
    L = ["# WP2 results: clinical inputs and SHAP for stage 1", "",
         "Protocol: `training/wp2/PROTOCOL.md`. Pool C only for the comparison and the shortcut checks; SHAP is computed on",
         "the scored calibration lesions. No test lesion was read. Intervals are 95 % patient bootstrap (2,000 resamples).", "",
         "## Data", "",
         f"- Pool C: {r['data']['scored']:,} scored lesions, {r['data']['melanomas']} melanomas "
         f"({r['data']['melanoma_patients']} patients), {r['data']['patients']} patients.",
         f"- Missing: age {r['data']['missing']['age']:.1%}, sex {r['data']['missing']['sex_male']:.1%}, body site {r['data']['missing']['site']:.1%}.",
         f"- The cross-validation without clinical inputs reproduces `training/v3/cv_stage1.csv` for all "
         f"{r['reproduction_of_v3_cv']['settings']} settings (largest difference {r['reproduction_of_v3_cv']['max_abs_difference']:.1e}).", "",
         "## Decision", "",
         f"- Chosen without clinical inputs: {r['chosen_FEAT34']['family']} ({r['chosen_FEAT34']['setting']}), CV AUROC {r['chosen_FEAT34']['cv_auroc']:.4f}.",
         f"- Chosen with clinical inputs: {r['chosen_FEAT41']['family']} ({r['chosen_FEAT41']['setting']}), CV AUROC {r['chosen_FEAT41']['cv_auroc']:.4f}.",
         f"- **Paired difference (with minus without): {p['difference']:+.4f} ({ci(p)}).**",
         f"- **Decision: {p['decision']}.** Rule: {p['rule']}.",
         f"- Both at the frozen v3 setting (not used for the decision): {f['difference']:+.4f} ({ci(f)}).", "",
         "## Shortcut checks (image source)", "",
         "| Check | Result |", "|---|---|",
         f"| Source alone, AUROC | {sc['source_alone']['auroc']:.3f} ({sc['source_alone']['ci'][0]:.3f}-{sc['source_alone']['ci'][1]:.3f}) |",
         f"| Clinical alone (logistic), AUROC | {sc['clinical_alone_logistic']['auroc']:.3f} ({sc['clinical_alone_logistic']['ci'][0]:.3f}-{sc['clinical_alone_logistic']['ci'][1]:.3f}) |",
         f"| Clinical alone (forest, v3 setting), AUROC | {sc['clinical_alone_forest_v3_setting']['auroc']:.3f} |"]
    for name, label in (("clinical_to_source", "Clinical inputs predict source"), ("change_features_to_source", "Change features predict source")):
        d = sc[name]
        L.append(f"| {label} | accuracy {d['accuracy']:.3f} (largest source alone {d['majority_baseline']:.3f}); one-vs-rest AUROC "
                 + ", ".join(f"{k} {v:.3f}" for k, v in d["one_vs_rest_auroc"].items()) + " |")
    L += ["", "| Source | Lesions | Melanomas (patients) | AUROC without | AUROC with |", "|---|---|---|---|---|"]
    for s, d in sc["by_source"].items():
        L.append(f"| {s} | {d['lesions']:,} | {d['melanomas']} ({d['melanoma_patients']}) | "
                 + (f"{d['auroc_FEAT34']:.3f} | {d['auroc_FEAT41']:.3f} |" if "auroc_FEAT34" in d else "not interpreted | not interpreted |"))
    m = sc["by_source"]["MSK"]["paired_difference"]
    rr = sc["reading_rule"]
    L += ["", f"- Within MSK, paired difference {m['difference']:+.4f} ({ci(m)}); seen within MSK: {'yes' if rr['seen_within_msk'] else 'no'}.",
          f"- Clinical-alone AUROC within 0.05 of source-alone: {'yes' if rr['clinical_alone_close_to_source_alone'] else 'no'}.",
          f"- Reading rule (section 4): gain may come from source rather than the patient: {'yes' if rr['gain_may_come_from_source'] else 'no'}.", "",
          "Body site by source (pool C scored lesions):", "", "| Source | " + " | ".join(next(iter(sc['site_by_source'].values())).keys()) + " |",
          "|---|" + "---|" * len(next(iter(sc["site_by_source"].values())))]
    for s, d in sc["site_by_source"].items():
        L.append(f"| {s} | " + " | ".join(f"{v:,}" for v in d.values()) + " |")
    L += ["", "## SHAP", "",
          f"- Model explained: {sh['model']}; {sh['family']} ({sh['setting']}). Scale: {sh['scale']}.",
          f"- {sh['lesions']:,} scored calibration lesions ({sh['melanomas']} melanomas). Base value {sh['base_value']:.4f}.",
          f"- Checks: local accuracy {sh['local_accuracy_max_error']:.1e}; brute force on 3 trees x 5 lesions {sh['brute_force_max_error']:.1e}.",
          "- Figures: `figures/shap_summary`, `figures/shap_mean_abs`, `figures/shap_example_*` (PNG 300 dpi and SVG).", "",
          "Ten features with the largest mean |SHAP|:", ""]
    L += [f"{i + 1}. `{k}` {v:.4f}" for i, (k, v) in enumerate(list(sh["mean_abs_shap"].items())[:10])]
    L += ["", "Examples (fixed in the protocol):", ""]
    for name, e in sh["examples"].items():
        L.append(f"- **{name.replace('_', ' ')}**: {e['lesion_id']}, score {e['stage1_score']:.4f}; largest: "
                 + ", ".join(f"`{t['feature']}` {t['shap']:+.4f}" for t in e["top10"][:3]) + ".")
    L += ["", "## Limits", "",
          "- 40 melanomas from 34 patients, 30 of them from one source (MSK): every interval is wide.",
          "- The comparison uses grid settings chosen on the same folds, which flatters both arms; the fixed-setting",
          "  comparison avoids that.",
          "- SHAP explains the model, not the biology: a feature can carry weight because it marks the image source.", ""]
    (OUT / "results.md").write_text("\n".join(L), encoding="utf-8")


def redraw():
    """Redraws the figures from the saved SHAP values and results.json (no model is fitted or scored)."""
    r = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    sh = pd.read_csv(DATA / "shap_calibration.csv")
    feats = FEAT41 if r["primary"]["above_zero"] else FEAT34
    cal_all = table({"calibration"}, safety=False)
    cal = cal_all[cal_all.scored].reset_index(drop=True)
    assert list(cal.lesion_id) == list(sh.lesion_id)
    if feats is FEAT41:
        cal = cal.merge(clinical(cal.lesion_id), on="lesion_id", how="left", validate="one_to_one")
    mean_abs = pd.Series(r["shap"]["mean_abs_shap"])
    figures(sh[feats].to_numpy(float), cal[feats].to_numpy(float), feats, mean_abs, r["shap"]["examples"], None,
            r["shap"]["base_value"], r["shap"]["scale"], print)


if __name__ == "__main__":
    redraw() if "--redraw" in sys.argv else main()
