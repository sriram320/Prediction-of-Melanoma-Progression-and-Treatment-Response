"""Builds the website's copy of the v2 model: ml_service/models/melanotrack-longitudinal/v2/ (git-ignored).

Nothing is trained and nothing is written to results/. The folder gets
  * sequence.onnx and sequence_preprocess.npz of paper version 2, byte for byte (checked against frozen.json);
  * the U-Net and the image classifier of 0.1.0, byte for byte (they were not retrained);
  * sequence.json of paper version 2, with the frozen class-conditional quantiles added, and with the test numbers
    replaced by those of results.json: the original file holds scores of calibration lesions under the name 'test'.

  python training/sequence/paper_v2/install_v2.py
"""
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RESULTS, MODELS = REPO / "results" / "paper_v2_2026-12-13", REPO / "ml_service" / "models" / "melanotrack-longitudinal"
OLD, NEW = MODELS / "0.1.0", MODELS / "v2"
IMAGE_MODELS = ("segmentation.onnx", "segmentation.json", "classifier.onnx", "classifier.json", "classifier_ood.npz", "classifier_cam.npz")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    frozen, results = read(Path(__file__).with_name("frozen.json")), read(RESULTS / "results.json")
    for name, expected in frozen["model"]["sha256"].items():
        if sha256(RESULTS / "model" / name) != expected:
            raise SystemExit(f"STOPPED: {name} is not the frozen file")
    NEW.mkdir(exist_ok=True)
    for name in ("sequence.onnx", "sequence_preprocess.npz"):
        shutil.copy2(RESULTS / "model" / name, NEW / name)
    for name in IMAGE_MODELS:
        shutil.copy2(OLD / name, NEW / name)

    meta = read(RESULTS / "model" / "sequence.json")
    chosen = frozen["conformal"]["chosen"]
    same = [(meta["thresholds"], frozen["thresholds"]), (meta["tau_mi"], frozen["tau_mi"]),
            (meta["image_checks"], read(OLD / "sequence.json")["image_checks"])]
    if chosen != "class_conditional" or any(a != b for a, b in same):
        raise SystemExit("STOPPED: sequence.json and frozen.json disagree")
    meta["conformal"] |= {"variant": chosen, "quantiles": frozen["conformal"]["quantiles"][chosen]}
    s = results["item1_v2"]
    meta["training"]["lesions"] = {k: v for k, v in meta["training"]["lesions"].items() if k != "test"}
    meta["metrics_test"] = {
        "source": "results/paper_v2_2026-12-13/results.json", "test_lesions": s["n"], "progressed": s["progressed"],
        "table": {"Sequence model (GRU ensemble)": {"auroc": s["sequence"]["auroc"], "lo": s["sequence"]["ci"][0],
                                                    "hi": s["sequence"]["ci"][1], "auprc": s["sequence"]["auprc"]}},
        "ece": s["sequence"]["ece"], "conformal_coverage": results["item2"]["v2"][f"test_{chosen}"]["per_lesion"]["coverage"]}
    (NEW / "sequence.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    for p in sorted(NEW.iterdir()):
        print(f"{p.stat().st_size / 1e6:8.3f} MB  {sha256(p)[:16]}  {p.name}")


if __name__ == "__main__":
    main()
