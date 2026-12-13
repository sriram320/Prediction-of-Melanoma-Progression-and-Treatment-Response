"""Registers a trained model with the platform and chooses which model is active.

  python -m app.scripts.register_model register ../ml_service/models/melanotrack-longitudinal/0.1.0
  python -m app.scripts.register_model activate melanotrack-longitudinal 0.1.0
  python -m app.scripts.register_model activate mock 0.1.0
  python -m app.scripts.register_model list

The ml-service must run the same model (MODEL_ADAPTER / MODEL_DIR); otherwise every analysis is stored as a
`model_error` referral, which is the safe outcome. Each change is written to the audit log.
"""
import argparse
import asyncio
import json
from pathlib import Path

from sqlalchemy import select, update

from app.core.db import SessionLocal
from app.models import ModelVersion
from app.services.audit import write_audit


def read_artifacts(folder: Path) -> tuple[str, str, dict, str]:
    """(name, version, metrics, model card) from a model folder <name>/<version>/."""
    folder = folder.resolve()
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
    a = ap.parse_args()
    asyncio.run(register(a.folder) if a.cmd == "register" else activate(a.name, a.version) if a.cmd == "activate" else show())


if __name__ == "__main__":
    main()
