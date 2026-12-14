"""Paper v2 figures, step 1: runs evaluate_v2.py once more, only to save the per-lesion scores and labels.

evaluate_v2.py is imported, not edited. This wrapper
  * sends its results.json and results.md to a git-ignored folder, so the saved results are not touched;
  * replaces check_frozen(), which refuses a second run and any untracked file. Instead it checks that the evaluation
    and model code, frozen.json and the split are unchanged since the commit of the saved run. main() still checks the
    model, split and visits checksums, and that v0.1.0 reproduces;
  * keeps the System objects that main() builds and writes their per-lesion values to per_lesion_scores.csv.
The CSV is written only if every value of the new results.json equals the saved one (run time and commit aside) and the
metrics recomputed from the CSV values equal it too. Nothing is tuned or chosen here.

  D:/ml-venv/Scripts/python training/sequence/paper_v2/figures/save_scores.py
"""
import io
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

import evaluate_v2 as E  # noqa: E402
from lib import DATA, OUT, SPLIT_CSV, T, covered, git, load_json, metrics  # noqa: E402

SAVED, SCRATCH, SCORES = OUT / "results.json", DATA / "rerun_scores", OUT / "per_lesion_scores.csv"
MAY_DIFFER = ("created", "run_commit")
CODE = ["training/sequence/paper_v2/evaluate_v2.py", "training/sequence/paper_v2/lib.py", "training/sequence/paper_v2/choose.py",
        "training/sequence/paper_v2/frozen.json", "training/sequence/paper_v2/split_grouped.csv",
        "training/sequence/train_sequence.py", "training/sequence/common.py", "ml_service/app"]


def unchanged_since_the_run():
    if changed := git("diff", "--name-only", load_json(SAVED)["run_commit"], "--", *CODE):
        raise SystemExit(f"STOPPED: changed since the saved run:\n{changed}")


def differences(a, b, path, count):
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return [d for k in a for d in differences(a[k], b[k], f"{path}.{k}", count)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}[{i}]", count)]
    count[0] += isinstance(a, (int, float)) and not isinstance(a, bool)
    return [] if type(a) is type(b) and a == b else [f"{path}: saved {a!r}, now {b!r}"]


def main():
    seen = {}

    class Keep(E.System):
        def __init__(self, name, *args):
            super().__init__(name, *args)
            seen[name] = self

    SCRATCH.mkdir(parents=True, exist_ok=True)
    shutil.copy(OUT / "grouping.json", SCRATCH / "grouping.json")
    (SCRATCH / "results.json").unlink(missing_ok=True)
    E.System, E.check_frozen, E.OUT = Keep, unchanged_since_the_run, SCRATCH
    E.main()

    saved, new = load_json(SAVED), load_json(SCRATCH / "results.json")
    count = [0]
    bad = differences({k: v for k, v in saved.items() if k not in MAY_DIFFER}, {k: v for k, v in new.items() if k not in MAY_DIFFER}, "", count)
    text = lambda p: [x for x in p.read_text(encoding="utf-8").splitlines() if not x.startswith("- Choices frozen in commit")]
    bad += ["results.md differs"] * (text(OUT / "results.md") != text(SCRATCH / "results.md"))
    if bad:
        raise SystemExit("STOPPED: the rerun does not reproduce the saved results:\n" + "\n".join(bad))
    print(f"results.json: {count[0]} numbers compared with the saved file, 0 differences; results.md identical apart from the run time line")

    two = seen["v2"]
    saw = pd.read_csv(SPLIT_CSV).set_index("image_id").image_models_saw_group.to_dict()
    table = pd.DataFrame({"image_id": two.ids, "lesion_type": two.truth, "progressed": two.y, "without_overlap": [not saw[i] for i in two.ids],
                          "sequence_risk": two.p, "single_visit_probability": two.single, "single_visit_log_odds": two.single_raw,
                          "growth_score": two.growth})
    out = table.to_csv(index=False, lineterminator="\n")

    # the values exactly as written to the file must give the saved metrics again
    t = pd.read_csv(io.StringIO(out), float_precision="round_trip")
    f, checked, bad = saved["frozen"], 0, []
    for key, part in (("item1_v2", t), ("clean_v2", t[t.without_overlap])):
        y = part.progressed.to_numpy()
        got = {"sequence": metrics(y, part.sequence_risk.to_numpy(), f["thresholds"]["t2"])[0],
               "growth": {"auroc": float(T.roc_auc_score(y, part.growth_score))}}
        for w in ("main", "second"):
            got[f"single_{w}"] = metrics(y, part.single_visit_probability.to_numpy(), f["single_visit"][w], rank=part.single_visit_log_odds.to_numpy())[0]
        for model, values in got.items():
            for name, value in values.items():
                checked += 1
                if value != saved[key][model][name]:
                    bad.append(f"{key}.{model}.{name}: saved {saved[key][model][name]!r}, from the CSV {value!r}")
    for variant, q in f["conformal"]["quantiles"].items():
        value = float(covered(t.sequence_risk.to_numpy(), t.progressed.to_numpy(), q).mean())
        checked += 1
        if value != saved["item2"]["v2"][f"test_{variant}"]["per_lesion"]["coverage"]:
            bad.append(f"coverage {variant}: from the CSV {value!r}")
    if bad:
        raise SystemExit("STOPPED: the per-lesion values do not give the saved metrics:\n" + "\n".join(bad))
    SCORES.write_text(out, encoding="utf-8", newline="\n")
    print(f"from the per-lesion values: {checked} metrics recomputed, all exactly equal to results.json")
    print(f"written {SCORES.name}: {len(t)} lesions, {int(t.without_overlap.sum())} without overlap, {int(t.progressed.sum())} progressed")


if __name__ == "__main__":
    main()
