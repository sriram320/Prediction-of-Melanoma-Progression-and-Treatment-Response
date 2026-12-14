"""Adds two demo patients whose visits are SIMULATED from public ISIC images (no real patient was followed).

First create the photos with training/sequence/paper_v2/demo/make_demo_visits.py. They stay in training/data
(git-ignored). Then, from backend/ and after the normal seed:

  python -m app.scripts.seed_simulated_demo [folder]     # default ../training/data/demo_simulated

Safe to repeat: existing patients are left unchanged. It runs no analysis; use "Run analysis" on the lesion page.
"""
import argparse
import asyncio
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select

from app.core.db import SessionLocal
from app.models import Hospital, Image, Lesion, Patient, PatientIdentity, User, Visit
from app.scripts.seed import DEMO_HOSPITAL_CODE
from app.services import files as files_svc
from app.services import imaging
from app.services.patients import age_band, new_pseudonym

DEFAULT_FOLDER = Path(__file__).resolve().parents[3] / "training" / "data" / "demo_simulated"
DAYS_PER_MONTH = 30.44
LATEST_DAYS_AGO = 21
PLACEHOLDER_DOB = date(1980, 1, 1)  # the form needs a date; nothing is known about the person in the photo
PATIENTS = {"melanoma, changing": ("DEMO-SIM-1", "Simulated Demo One"),
            "benign, no suspicious change": ("DEMO-SIM-2", "Simulated Demo Two")}


async def run(folder: Path) -> None:
    listed = folder / "demo.json"
    if not listed.exists():
        raise SystemExit(f"{listed} not found. Run training/sequence/paper_v2/demo/make_demo_visits.py first.")
    async with SessionLocal() as db:
        hospital = await db.scalar(select(Hospital).where(Hospital.code == DEMO_HOSPITAL_CODE))
        if hospital is None:
            raise SystemExit("The demo hospital does not exist. Run `python -m app.scripts.seed` with SEED_DEMO=true first.")
        tech = await db.scalar(select(User).where(User.hospital_id == hospital.id, User.role == "technician").order_by(User.created_at))
        for entry in json.loads(listed.read_text(encoding="utf-8")):
            mrn, name = PATIENTS[entry["truth"]]
            if await db.scalar(select(Patient.id).where(Patient.hospital_id == hospital.id, Patient.mrn == mrn)):
                print(f"{mrn} exists already, unchanged")
                continue
            patient = Patient(hospital_id=hospital.id, mrn=mrn, pseudonym_id=new_pseudonym(), sex="unknown",
                              age_band=age_band(PLACEHOLDER_DOB), consent_status=True, consent_at=datetime.now(timezone.utc),
                              created_by=tech.id)
            db.add(patient)
            await db.flush()
            db.add(PatientIdentity(patient_id=patient.id, full_name=name, date_of_birth=PLACEHOLDER_DOB))
            lesion = Lesion(patient_id=patient.id, hospital_id=hospital.id, label="L1 - simulated follow-up", anatomical_site="unknown")
            db.add(lesion)
            await db.flush()
            days = [round(v["month"] * DAYS_PER_MONTH) for v in entry["visits"]]
            start = date.today() - timedelta(days=LATEST_DAYS_AGO + days[-1])
            for k, (v, day) in enumerate(zip(entry["visits"], days)):
                visit = Visit(lesion_id=lesion.id, hospital_id=hospital.id, visit_date=start + timedelta(days=day), created_by=tech.id,
                              notes=f"SIMULATED FOLLOW-UP: photo generated from one public ISIC archive image ({entry['image_id']}; "
                                    f"{entry['truth']}). Not a real visit of a real patient.")
                db.add(visit)
                await db.flush()
                if k == 0:
                    lesion.first_seen_visit_id = visit.id
                scan = imaging.prepare_scan((folder / v["file"]).read_bytes(), imaging.PNG)
                stored, _ = await files_svc.store(db, hospital_id=hospital.id, data=scan.data, mime=scan.mime,
                                                  filename=f"simulated_visit_{k + 1}.png", uploaded_by=tech.id)
                db.add(Image(visit_id=visit.id, hospital_id=hospital.id, modality="dermoscopic", file_id=stored.id, width=scan.width,
                             height=scan.height, quality_score=scan.quality_score, quality_flags=scan.quality_flags))
                visit.quality_score, visit.quality_flags = scan.quality_score, scan.quality_flags
            print(f"Added {mrn} ({name}): {entry['truth']}, {len(days)} simulated visits")
        await db.commit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", default=DEFAULT_FOLDER)
    asyncio.run(run(ap.parse_args().folder))
