"""WP4b (training/wp4b/PROTOCOL.md): one change warning that allows for time, number of visits and measurement noise.

    D:\\ml-venv\\Scripts\\python.exe training\\wp4b\\warn.py build   # pool C only: cross-validation, choice, frozen.json
    D:\\ml-venv\\Scripts\\python.exe training\\wp4b\\warn.py check   # calibration lesions, ONCE, after frozen.json is committed
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diagnose import FEATS, REPO, visits  # noqa: E402  (refuses the test split)

OUT, FROZEN = REPO / "results" / "wp4b_2026-12-24", HERE / "frozen.json"
MEASURES = ["size", *(f for f in FEATS if f != "blue_gray_frac")]
CLIP, TARGET, TIE, LIMIT, N_BOOT, GROUPS = 5.0, 0.08, 0.02, 0.10, 2000, ("2", "3", "4+")


class Lesions:
    """Per lesion: slopes per year, how noise and drift add to their variance, the pattern pair, and the visit count."""

    def __init__(self, split: str):
        d = visits(split)
        g = d.groupby("lesion", sort=True)
        first, last = g.first(), g.last()
        self.y, self.patient, self.n = first.label.to_numpy(int), first.patient.to_numpy(str), first.n.to_numpy(int)
        self.group = np.array(["2" if n == 2 else "3" if n == 3 else "4+" for n in self.n])
        self.judged = (last.ncc_base >= 0.5).to_numpy() & last.pattern_base.notna().to_numpy()
        self.gap = np.log(np.maximum(last.years.to_numpy(float), 1 / 12))
        self.pattern = np.log(np.maximum(np.where(self.judged, last.pattern_base.to_numpy(float), 1.0), 1e-6))
        self.slope, self.by_noise, self.by_drift = np.zeros((len(self.y), len(MEASURES))), np.zeros(len(self.y)), np.zeros(len(self.y))
        steps, step_years, step_of = [], [], []
        for i, (_, v) in enumerate(g):
            t, x = v.years.to_numpy(float), v[MEASURES].to_numpy(float)
            w = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
            self.slope[i], self.by_noise[i], self.by_drift[i] = w @ x, (w ** 2).sum(), w @ np.minimum.outer(t, t) @ w
            steps.append(np.diff(x, axis=0))
            step_years.append(np.diff(t))
            step_of.append(np.full(len(t) - 1, i))
        self.steps, self.step_years, self.step_of = np.concatenate(steps), np.concatenate(step_years), np.concatenate(step_of)


def fit_noise(L: Lesions, use: np.ndarray) -> dict:
    """Noise, drift and the pattern line, from the benign lesions among `use`."""
    benign = use & (L.y == 0)
    s = benign[L.step_of]
    A = np.stack([np.full(s.sum(), 2.0), L.step_years[s]], 1)
    noise, drift = [], []
    for k in range(len(MEASURES)):
        dx = np.abs(L.steps[s, k])
        sq = np.minimum(dx, np.quantile(dx, 0.99)) ** 2
        a, b = np.linalg.lstsq(A, sq, rcond=None)[0]
        noise.append(float(max(a, 0.01 * sq.mean())))
        drift.append(float(max(b, 0.0)))
    p = benign & L.judged
    b, a = np.polyfit(L.gap[p], L.pattern[p], 1)
    return dict(noise=noise, drift=drift, pattern_line=[float(a), float(b)], pattern_spread=float(np.std(L.pattern[p] - a - b * L.gap[p])))


def z_scores(L: Lesions, m: dict) -> np.ndarray:
    z = L.slope / np.sqrt(np.outer(L.by_noise, m["noise"]) + np.outer(L.by_drift, m["drift"]))
    pattern = (L.pattern - m["pattern_line"][0] - m["pattern_line"][1] * L.gap) / m["pattern_spread"]
    return np.clip(np.column_stack([z, pattern]), -CLIP, CLIP)


def score(kind: str, L: Lesions, m: dict) -> np.ndarray:
    Z = z_scores(L, m)
    light = Z[:, MEASURES.index("L_std")]
    if kind == "A":
        return light
    if kind == "B":
        return (light + Z[:, -1]) / 2
    w = m["logistic"]
    return (Z - np.array(w["mean"])) / np.array(w["scale"]) @ np.array(w["coef"]) + w["intercept"]


def fit(kind: str, L: Lesions, use: np.ndarray) -> dict:
    m = fit_noise(L, use)
    if kind == "C":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        u = use & L.judged
        sc = StandardScaler().fit(z_scores(L, m)[u])
        lr = LogisticRegression(C=0.01, class_weight="balanced", max_iter=10000).fit(sc.transform(z_scores(L, m)[u]), L.y[u])
        m["logistic"] = dict(mean=sc.mean_.tolist(), scale=sc.scale_.tolist(), coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    s = score(kind, L, m)
    m["cutoffs"] = {g: float(np.quantile(s[use & L.judged & (L.y == 0) & (L.group == g)], 1 - TARGET, method="higher")) for g in GROUPS}
    return m


def warned(kind: str, L: Lesions, m: dict) -> np.ndarray:
    return L.judged & (score(kind, L, m) > np.array([m["cutoffs"][g] for g in L.group]))


def rates(w: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    return float(w[y == 1].mean()) if (y == 1).any() else np.nan, float(w[y == 0].mean()) if (y == 0).any() else np.nan


def summary(w: np.ndarray, L: Lesions, use: np.ndarray) -> dict:
    """Shares flagged with 95 % intervals from resampling patients."""
    w, y, pat = w[use], L.y[use], L.patient[use]
    a, b = rates(w, y)
    rows = [np.flatnonzero(pat == p) for p in np.unique(pat)]
    rng, boot = np.random.default_rng(0), []
    for _ in range(N_BOOT):
        i = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        boot.append(rates(w[i], y[i]))
    boot = np.array(boot)
    ci = lambda v: [float(q) for q in np.nanquantile(v, [0.025, 0.975])] if np.isfinite(v).any() else None  # noqa: E731
    return dict(melanomas=int((y == 1).sum()), melanomas_flagged=int(w[y == 1].sum()), benign=int((y == 0).sum()), benign_flagged=int(w[y == 0].sum()),
                melanoma_share=a, melanoma_ci=ci(boot[:, 0]), benign_share=b, benign_ci=ci(boot[:, 1]), difference=a - b, difference_ci=ci(boot[:, 0] - boot[:, 1]),
                ratio=a / b if b else None)


def build():
    sys.path.insert(0, str(REPO / "training" / "v3"))
    from features import folds

    assert not FROZEN.exists(), "already frozen"
    L, cv = Lesions("train"), {}
    for kind in "ABC":
        reps = []
        for seed in (0, 1, 2):
            f, w = folds(L.patient, L.y, 5, seed=seed), np.zeros(len(L.y), bool)
            for k in range(5):
                w[f == k] = warned(kind, L, fit(kind, L, f != k))[f == k]
            reps.append(rates(w, L.y))
        a, b = np.mean(reps, 0)
        cv[kind] = dict(melanoma_share=float(a), benign_share=float(b), difference=float(a - b), each_repeat=[[round(float(v), 4) for v in r] for r in reps])
        print(f"{kind}: melanoma flagged {a:.1%}, benign flagged {b:.1%}, difference {a - b:+.1%}, ratio {a / b:.1f}")
    best = max(c["difference"] for c in cv.values())
    kind = next(k for k in "ABC" if cv[k]["difference"] >= best - TIE)
    m = fit(kind, L, np.ones(len(L.y), bool))
    FROZEN.write_text(json.dumps(dict(candidate=kind, measures=[*MEASURES, "pattern"], cross_validation=cv, built_on=dict(split="pool C (train)", lesions=len(L.y), melanomas=int(L.y.sum())), **m),
                                 indent=1), encoding="utf-8")
    again = warned(kind, L, json.loads(FROZEN.read_text(encoding="utf-8")))
    assert (again == warned(kind, L, m)).all(), "the frozen file does not reproduce the warning"
    a, b = rates(again, L.y)
    print(f"chosen: {kind}; frozen. On pool C itself (too good): melanoma {a:.1%}, benign {b:.1%}; cannot be judged {(~L.judged).mean():.1%}")


def check():
    if (OUT / "calibration.json").exists():
        raise SystemExit("the calibration lesions have been scored; there is no second attempt")
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", str(HERE)], capture_output=True, text=True, check=True).stdout.strip()
    assert FROZEN.exists() and not dirty, "commit frozen.json first"
    m = json.loads(FROZEN.read_text(encoding="utf-8"))
    L = Lesions("calibration")
    w = warned(m["candidate"], L, m)
    every = np.ones(len(w), bool)
    res = dict(candidate=m["candidate"], all=summary(w, L, every), by_visits={g: summary(w, L, L.group == g) for g in GROUPS},
               not_judged=dict(melanoma=int((~L.judged & (L.y == 1)).sum()), benign=int((~L.judged & (L.y == 0)).sum())))
    r = res["all"]
    twice, above = bool(r["melanoma_share"] >= 2 * r["benign_share"] and r["melanoma_share"] > 0), bool(r["difference_ci"][0] > 0)
    kept = bool(r["benign_share"] <= LIMIT)
    res["verdict"] = dict(at_least_twice=twice, interval_above_zero=above, benign_limit_kept=kept, passed=twice and above and kept)
    (OUT / "calibration.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    pc = lambda s, n, t, c: f"{s:.1%} ({n}/{t:,}; {c[0]:.1%} to {c[1]:.1%})" if t else "none"  # noqa: E731
    line = lambda name, v: (f"| {name} | {pc(v['melanoma_share'], v['melanomas_flagged'], v['melanomas'], v['melanoma_ci'])} | "  # noqa: E731
                            f"{pc(v['benign_share'], v['benign_flagged'], v['benign'], v['benign_ci'])} | "
                            + (f"{v['difference']:+.1%} ({v['difference_ci'][0]:+.1%} to {v['difference_ci'][1]:+.1%})" if v["melanomas"] else "-") + " |")
    c = m["cross_validation"][m["candidate"]]
    yes = lambda b: "yes" if b else "**no**"  # noqa: E731
    text = ["# WP4b results: one noise-aware change warning", "", "Protocol: `training/wp4b/PROTOCOL.md`. Built on pool C, frozen and committed, then checked once on the calibration lesions.",
            "**These lesions were used before** (v3's fitting, WP4's check), so this is not a new independent test. The v3 test lesions were not read.", "",
            f"## {'PASSED' if res['verdict']['passed'] else 'FAILED'}", "", f"- Melanomas flagged at least twice as often: {yes(twice)} (ratio {r['ratio']:.1f})" if r["ratio"] is not None else "- No benign lesion was flagged",
            f"- 95 % interval of the difference above zero: {yes(above)}", f"- At most 10 % of benign lesions flagged: {yes(kept)}", "",
            "| Lesions | Melanoma flagged | Benign flagged | Difference |", "|---|---|---|---|", line("**All**", r)]
    text += [line(f"{g} visits", v) for g, v in res["by_visits"].items()]
    text += ["", f"Could not be judged because the photos do not line up (counted as not flagged): {res['not_judged']['melanoma']} melanomas, {res['not_judged']['benign']} benign.", "",
             f"Warning used: candidate {m['candidate']}. Cross-validation on pool C: melanoma {c['melanoma_share']:.1%}, benign {c['benign_share']:.1%}.",
             "WP4's six warnings on the same lesions: melanoma 18.2 %, benign 19.1 %.", "", "Intervals: 95 %, 2,000 resamples of patients.", ""]
    (OUT / "results.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    {"build": build, "check": check}[sys.argv[1]]()
