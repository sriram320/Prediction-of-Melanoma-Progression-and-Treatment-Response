"""Paper v2 figures, step 2: draws the four figures. Computes no new result.

Figures 3 and 4 take their values from results.json. Figures 1 and 2 take the curve points and bins from
per_lesion_scores.csv (written by save_scores.py); their AUROC and calibration error are checked against results.json.

  D:/ml-venv/Scripts/python training/sequence/paper_v2/figures/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

RESULTS = Path(__file__).resolve().parents[4] / "results" / "paper_v2_2026-12-13"
OUT = RESULTS / "figures"
BLUE, VERMILLION, GREEN, ORANGE, GREY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#999999"  # Okabe-Ito, colour-blind safe
NARROW, WIDE = 3.5, 7.16  # IEEE one column and two columns, inches
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "lines.markersize": 4, "hatch.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.hashsalt": "paper_v2"})

d = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
t = pd.read_csv(RESULTS / "per_lesion_scores.csv", float_precision="round_trip")
printed, readme = [], []


def say(line=""):
    print(line)
    printed.append(line)


def save(fig, name):
    fig.canvas.draw()
    assert {t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text()} == {8.0}
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def source(name, rows):
    readme.extend([f"## {name}.png / .svg", "", "| Plotted value | Value | Source |", "|---|---|---|",
                   *[f"| {a} | {b} | {c} |" for a, b, c in rows], ""])


# ---------------------------------------------------------------- 1. ROC, 405 lesions without overlap
part = t[t.without_overlap]
y = part.progressed.to_numpy()
assert len(part) == d["clean_v2"]["n"] and y.sum() == d["clean_v2"]["progressed"]
fig, ax = plt.subplots(figsize=(NARROW, 3.45), layout="constrained")
rows = []
say(f"Figure 1: ROC, {len(part)} lesions ({y.sum()} progressed)")
for key, label, column, colour, style in (("sequence", "Sequence model", "sequence_risk", BLUE, "-"),
                                          ("single_main", "Single visit", "single_visit_log_odds", VERMILLION, "--"),
                                          ("growth", "Growth rule", "growth_score", GREEN, "-.")):
    auc = d["clean_v2"][key]["auroc"]
    assert roc_auc_score(y, part[column]) == auc
    fpr, tpr, _ = roc_curve(y, part[column])
    ax.plot(fpr, tpr, color=colour, ls=style, lw=1.3, label=f"{label} (AUROC {auc:.3f})")
    say(f"  {label}: AUROC {auc!r}; {len(fpr)} curve points")
    rows += [(f"{label}: AUROC in the legend", f"{auc:.3f}", f"`results.json` `clean_v2.{key}.auroc`"),
             (f"{label}: curve", f"{len(fpr)} points", f"`per_lesion_scores.csv` `progressed`, `{column}`, rows with `without_overlap`")]
ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":", label="Chance (AUROC 0.500)")
ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), aspect="equal",
       xlabel="False positive rate, 1 − specificity (proportion)", ylabel="True positive rate, sensitivity (proportion)")
ax.legend(loc="lower right", frameon=False, borderaxespad=0.2)
save(fig, "fig1_roc")
source("fig1_roc", rows)

# ---------------------------------------------------------------- 2. calibration, all 415
p, y = t.sequence_risk.to_numpy(), t.progressed.to_numpy()
m = d["item1_v2"]["sequence"]
assert len(t) == d["item1_v2"]["n"]
idx = np.minimum((p * 10).astype(int), 9)  # the ten bins of ece() in train_sequence.py
bins = [(b, int((idx == b).sum()), float(p[idx == b].mean()), float(y[idx == b].mean())) for b in range(10) if (idx == b).any()]
ece = sum(abs(obs - mean) * n / len(y) for _, n, mean, obs in bins)
assert abs(ece - m["ece"]) < 1e-12
fig, (ax, low) = plt.subplots(2, 1, figsize=(NARROW, 4.2), layout="constrained", sharex=True, gridspec_kw={"height_ratios": [3.2, 1]})
ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, ls=":", label="Perfect calibration")
ax.plot([b[2] for b in bins], [b[3] for b in bins], color=BLUE, marker="o", lw=1.3, label="Sequence model")
ax.text(0.98, 0.04, f"Expected calibration error {m['ece']:.3f}", transform=ax.transAxes, ha="right")
ax.set(ylim=(-0.03, 1.03), ylabel="Observed share that progressed (proportion)")
ax.legend(loc="upper left", frameon=False)
low.bar([(b[0] + 0.5) / 10 for b in bins], [b[1] for b in bins], width=0.09, color=BLUE)
for b, n, _, _ in bins:
    low.text((b + 0.5) / 10, n, str(n), ha="center", va="bottom")
low.set(xlim=(-0.02, 1.02), ylim=(0, max(b[1] for b in bins) * 1.28), xlabel="Predicted risk (probability)", ylabel="Lesions (count)")
save(fig, "fig2_calibration")
say(f"\nFigure 2: calibration, {len(t)} lesions; calibration error {m['ece']!r}")
say("  bin        lesions  mean predicted  observed")
for b, n, mean, obs in bins:
    say(f"  {b / 10:.1f}-{(b + 1) / 10:.1f}  {n:7d}  {mean:14.4f}  {obs:8.4f}")
source("fig2_calibration", [
    ("Calibration error", f"{m['ece']:.3f}", "`results.json` `item1_v2.sequence.ece`"),
    *[(f"Bin {b / 10:.1f}–{(b + 1) / 10:.1f}: mean predicted, observed, lesions", f"{mean:.4f}, {obs:.4f}, {n}",
       "`per_lesion_scores.csv` `sequence_risk`, `progressed` (all rows)") for b, n, mean, obs in bins]])

# ---------------------------------------------------------------- 3. safety counts, every check on
s = d["item3"]["v2"]["all_checks"]
types = (("melanoma, changing", "Melanoma, changing\n(simulated)"),
         ("melanoma, no visible change", "Melanoma, no visible\nchange (simulated)"),
         ("benign, suspicious change", "Benign, suspicious\nchange (simulated)"),
         ("benign, no suspicious change", "Benign, no suspicious\nchange (simulated)"))
outcomes = (("specialist_referral", "Specialist referral", VERMILLION, ""), ("shortened_interval", "Shortened interval", ORANGE, "///"),
            ("routine_monitoring", "Routine monitoring", BLUE, ""), ("no_category", "No category (referred)", GREY, "..."))
fig, ax = plt.subplots(figsize=(WIDE, 2.9), layout="constrained")
x, w = np.arange(len(types)), 0.21
for k, (key, label, colour, hatch) in enumerate(outcomes):
    values = [s[kind][key] for kind, _ in types]
    pos = x + (k - 1.5) * w
    ax.bar(pos, values, width=w - 0.015, color=colour, hatch=hatch, edgecolor="white", linewidth=0, label=label)
    for xi, v in zip(pos, values):
        ax.text(xi, v + 1.5, str(v), ha="center", va="bottom")
ax.set_xticks(x, [f"{name}\n(n = {s[kind]['total']})" for kind, name in types])
ax.set_ylabel("Lesions (count)")
ax.set_ylim(0, max(s[kind][key] for kind, _ in types for key, *_ in outcomes) * 1.12)
ax.legend(loc="upper left", frameon=False)
save(fig, "fig3_safety_counts")
say("\nFigure 3: safety counts, every check on (specialist / shortened / routine / no category / total)")
rows = []
for kind, _ in types:
    v = [s[kind][key] for key, *_ in outcomes]
    say(f"  {kind:30s} {' / '.join(map(str, v))} / {s[kind]['total']}")
    assert sum(v) == s[kind]["total"]
    rows.append((f"{kind}: specialist, shortened, routine, no category (total)", f"{', '.join(map(str, v))} ({s[kind]['total']})",
                 f"`results.json` `item3.v2.all_checks.\"{kind}\"`"))
source("fig3_safety_counts", rows)

# ---------------------------------------------------------------- 4. coverage by visit number
visits = ["2", "3", "4", "5"]
fig, ax = plt.subplots(figsize=(NARROW, 3.0), layout="constrained")
rows = []
say("\nFigure 4: test coverage by visit number")
for variant, label, colour, style, marker, offset, va in (("test_class_conditional", "Class-conditional (chosen)", BLUE, "-", "o", 5, "bottom"),
                                                          ("test_marginal", "Marginal", VERMILLION, "--", "s", -5, "top")):
    c = d["item2"]["v2"][variant]["per_visit_by_visit_number"]
    values = [c[v]["coverage"] for v in visits]
    ax.plot(range(4), values, color=colour, ls=style, marker=marker, lw=1.3, label=label)
    for i, v in enumerate(values):
        ax.annotate(f"{v:.3f}", (i, v), xytext=(0, offset), textcoords="offset points", ha="center", va=va)
    say(f"  {label}: " + ", ".join(f"visit {v} {c[v]['coverage']:.4f} (n={c[v]['n']})" for v in visits))
    rows += [(f"{label}: coverage after visit {v} (n)", f"{c[v]['coverage']:.4f} ({c[v]['n']})",
              f"`results.json` `item2.v2.{variant}.per_visit_by_visit_number.{v}`") for v in visits]
ax.axhline(0.90, color="black", lw=0.8, zorder=1, label="Target 0.90")
ax.axhline(0.88, color="black", lw=1.0, ls=":", zorder=1, label="Floor 0.88")
counts = d["item2"]["v2"]["test_class_conditional"]["per_visit_by_visit_number"]
ax.set_xticks(range(4), [f"{v}\n(n = {counts[v]['n']})" for v in visits])
ax.set(xlim=(-0.35, 3.35), ylim=(0.74, 0.965), xlabel="Visit number (visits seen)",
       ylabel="Coverage (proportion of predictions\nwhose set holds the true outcome)")
ax.legend(loc="lower right", frameon=False, borderaxespad=0.2)
save(fig, "fig4_coverage_by_visit")
rows += [("Target line", "0.90", "`results.json` `frozen.conformal.target`"),
         ("Floor line", "0.88", "`results.json` `frozen.conformal.target` − `frozen.conformal.tolerance`")]
assert d["frozen"]["conformal"]["target"] == 0.90 and d["frozen"]["conformal"]["tolerance"] == 0.02
source("fig4_coverage_by_visit", rows)

(OUT / "README.md").write_text("\n".join([
    "# Figures, paper version 2", "",
    "All follow-up visits are simulated; none of these figures shows clinical performance. Paths are relative to "
    "`results/paper_v2_2026-12-13/`. Drawn by `training/sequence/paper_v2/figures/make_figures.py`; "
    "`per_lesion_scores.csv` comes from `save_scores.py` in the same folder. Captions are in `captions.md`.", "",
    "Widths are for IEEE columns: figures 1, 2 and 4 are 3.5 in, figure 3 is 7.16 in; all text is 8 pt; PNG files are 300 dpi.", "", *readme]),
    encoding="utf-8", newline="\n")
(OUT / "captions.md").write_text(f"""# Figure captions, paper version 2

**Figure 1.** Receiver operating characteristic curves on the {d['clean_v2']['n']} test lesions with no known lesion or patient in common with the images used to train or select the image models ({d['clean_v2']['progressed']} progressed). Follow-up visits are simulated.

**Figure 2.** Calibration of the sequence model on all {d['item1_v2']['n']} test lesions ({d['item1_v2']['progressed']} progressed), in ten equal-width bins of predicted risk; the lower panel gives the lesions per bin. Bins with fewer than 10 lesions (0.5–0.9) are noisy. Expected calibration error {m['ece']:.3f}, Brier score {m['brier']:.3f}. Follow-up visits are simulated.

**Figure 3.** Outcome by lesion type on the {d['item1_v2']['n']} test lesions with every website check on: photo quality, unfamiliar image, alignment, outline confidence, missing outline and model uncertainty. Lesions without a category are referred. The model's sets are class-conditional conformal sets, as in website version 2; the counts come from the evaluation code, not the website. Follow-up visits are simulated.

**Figure 4.** Conformal coverage on the test lesions by visit number, with the target of 0.90 and the lower limit of 0.88. The quantiles are fitted on the last visit of each calibration lesion, so earlier visits carry no coverage guarantee. Follow-up visits are simulated. Dashed: one quantile for all lesions, shown for comparison.
""", encoding="utf-8", newline="\n")
(OUT / "plotted_values.txt").write_text("\n".join(printed) + "\n", encoding="utf-8", newline="\n")
