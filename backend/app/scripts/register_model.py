"""Registers a trained model with the platform and chooses which model is active.

  python -m app.scripts.register_model register ../ml_service/models/melanotrack-longitudinal/0.1.0
  python -m app.scripts.register_model activate melanotrack-longitudinal 0.1.0
  python -m app.scripts.register_model activate mock 0.1.0
  python -m app.scripts.register_model list
  python -m app.scripts.register_model sync   # the start scripts: make the model of MODEL_ADAPTER / MODEL_VERSION active

The ml-service must run the same model (MODEL_ADAPTER / MODEL_VERSION); otherwise every analysis is stored as a
`model_error` referral, which is the safe outcome. Each change is written to the audit log.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path

from sqlalchemy import select, update

from app.core.db import SessionLocal
from app.models import ModelVersion
from app.services.audit import write_audit


# keep MODEL_FILES and required_files identical to those in ml_service/app/adapters/__init__.py (a backend test checks)
MODEL_FILES = ("segmentation.onnx", "segmentation.json", "classifier.onnx", "classifier.json", "classifier_ood.npz",
               "classifier_cam.npz", "sequence.onnx", "sequence.json", "sequence_preprocess.npz")


def required_files(folder: Path) -> tuple[str, ...]:
    """The rejector ("not a dermoscopy image") came with v2; the first version, 0.1.0, runs without it. v3 has its own
    model and uses the image models, limits and rejector in the v2 folder beside it."""
    name = Path(folder).name
    if name == "0.1.0":
        return MODEL_FILES
    if name == "v3":
        return ("frozen.json", *(f"stage1_member_{i}.json" for i in range(5)), "stage2.json",
                *(f"../v2/{f}" for f in MODEL_FILES if f not in ("sequence.onnx", "sequence_preprocess.npz")), "../v2/rejector.json")
    return (*MODEL_FILES, "rejector.json")


def read_artifacts(folder: Path) -> tuple[str, str, dict, str]:
    """(name, version, metrics, model card) from a model folder <name>/<version>/."""
    folder = folder.resolve()
    if folder.name == "v3":
        frozen = json.loads((folder / "frozen.json").read_text(encoding="utf-8"))
        return folder.parent.name, "v3", {"thresholds": {k: frozen["thresholds"][k] for k in ("t1", "t2")}}, (
            "Research prototype: melanoma risk from real follow-up photos. See docs/MODEL_CARD_v3.md.")
    seq, cls, seg = (json.loads((folder / f"{n}.json").read_text(encoding="utf-8"))
                     for n in ("sequence", "classifier", "segmentation"))
    main = next(iter(seq["metrics_test"]["table"].values()))
    metrics = {"thresholds": seq["thresholds"], "sequence": {
        **{k: main[k] for k in ("auroc", "lo", "hi", "auprc")},
        **{k: seq["metrics_test"][k] for k in ("ece", "conformal_coverage", "test_lesions", "progressed")}},
        "classifier": {"auroc_internal": cls["metrics_test_int"]["auroc"], "ece_internal": cls["metrics_test_int"]["ece"]},
        "segmentation": {"dice": seg["metrics_test"]["U-Net + 8-way TTA (automatic)"]["dice_mean"]}}
    card = folder / "MODEL_CARD.md"
    return folder.parent.name, folder.name, metrics, card.read_text(encoding="utf-8") if card.exists() else seq["licence_note"]


async def register(folder: Path) -> None:
    name, version, metrics, card = read_artifacts(folder)
    async with SessionLocal() as db:
        mv = await db.scalar(select(ModelVersion).where(ModelVersion.name == name, ModelVersion.version == version))
        if mv is None:
            mv = ModelVersion(name=name, version=version, adapter="longitudinal", is_mock=False, is_active=False)
            db.add(mv)
        mv.metrics, mv.model_card = metrics, card
        await db.flush()
        await write_audit(db, "model.register", entity_type="model_version", entity_id=mv.id,
                          details={"model": f"{name} {version}"})
        await db.commit()
    print(f"Registered {name} {version} (not active yet)")


async def activate(name: str, version: str) -> None:
    async with SessionLocal() as db:
        mv = await db.scalar(select(ModelVersion).where(ModelVersion.name == name, ModelVersion.version == version))
        if mv is None:
            raise SystemExit(f"{name} {version} is not registered")
        previous = await db.scalar(select(ModelVersion).where(ModelVersion.is_active.is_(True)))
        await db.execute(update(ModelVersion).values(is_active=False))
        mv.is_active = True
        await db.flush()
        await write_audit(db, "model.activate", entity_type="model_version", entity_id=mv.id, details={
            "model": f"{name} {version}", "previous": f"{previous.name} {previous.version}" if previous else None})
        await db.commit()
    print(f"Active model: {name} {version}. Start the ml-service with the same model.")


async def sync() -> None:
    """Registers and activates the model the ml-service is configured to run. Does nothing when it is already active.
    Without the trained files the ml-service runs the mock, so the mock becomes the active model here too."""
    name, version, folder = "mock", "0.1.0", None
    if (os.environ.get("MODEL_ADAPTER") or "mock") != "mock":
        wanted = os.environ.get("MODEL_VERSION") or "v2"
        wanted = "0.1.0" if wanted == "v0.1.0" else wanted  # the first version's folder and entry have no v
        folder = Path(os.environ.get("MODEL_DIR") or
                      Path(os.environ.get("MODELS_ROOT") or "/models") / "melanotrack-longitudinal" / wanted)
        if missing := [f for f in required_files(folder) if not (folder / f).is_file()]:
            print(f"WARNING: MOCK MODEL - trained weights not found in {folder} (missing: {', '.join(missing)}). The mock is "
                  "made the active model and every analysis becomes a referral. Run scripts/dev/download_models.ps1 and restart to use the trained model.")
        else:
            name, version = folder.parent.name, folder.name
    async with SessionLocal() as db:
        mv = await db.scalar(select(ModelVersion).where(ModelVersion.name == name, ModelVersion.version == version))
    if mv is not None and mv.is_active:
        print(f"Active model: {name} {version}")
        return
    if mv is None and folder is not None:
        await register(folder)
    await activate(name, version)


async def show() -> None:
    async with SessionLocal() as db:
        for mv in (await db.scalars(select(ModelVersion).order_by(ModelVersion.registered_at))).all():
            print("*" if mv.is_active else " ", mv.name, mv.version, "(mock)" if mv.is_mock else "(research)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register").add_argument("folder", type=Path)
    act = sub.add_parser("activate")
    act.add_argument("name")
    act.add_argument("version")
    sub.add_parser("list")
    sub.add_parser("sync")
    a = ap.parse_args()
    asyncio.run(register(a.folder) if a.cmd == "register" else activate(a.name, a.version) if a.cmd == "activate"
                else sync() if a.cmd == "sync" else show())


if __name__ == "__main__":
    main()
