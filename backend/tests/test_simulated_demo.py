"""The seed for the simulated demo patients, with drawn pictures in place of the ISIC photos (which are not in git)."""
import asyncio
import io
import json

import pytest
from PIL import Image

from tests.conftest import API, auth, staff_login
from tests.helpers import unique_scan


def test_simulated_demo_patients_are_labelled_and_added_once(client, tmp_path, capsys):
    from app.scripts import seed_simulated_demo

    with pytest.raises(SystemExit, match="make_demo_visits"):
        asyncio.run(seed_simulated_demo.run(tmp_path))
    entries = []
    for image_id, truth in (("ISIC_A", "melanoma, changing"), ("ISIC_B", "benign, no suspicious change")):
        visits = []
        for k, month in enumerate((7.3, 13.5)):
            name = f"{image_id}_{k}.png"
            Image.open(io.BytesIO(unique_scan(k))).save(tmp_path / name)
            visits.append({"file": name, "month": month})
        entries.append({"image_id": image_id, "truth": truth, "visits": visits})
    (tmp_path / "demo.json").write_text(json.dumps(entries), encoding="utf-8")
    asyncio.run(seed_simulated_demo.run(tmp_path))
    asyncio.run(seed_simulated_demo.run(tmp_path))
    out = capsys.readouterr().out
    assert out.count("Added DEMO-SIM-") == 2 and out.count("exists already") == 2

    doctor = staff_login(client, "doctor@demo.example")
    found = client.get(f"{API}/patients", headers=auth(doctor), params={"q": "DEMO-SIM"}).json()
    assert sorted(p["mrn"] for p in found["items"]) == ["DEMO-SIM-1", "DEMO-SIM-2"]
    for p in found["items"]:
        lesion, = client.get(f"{API}/patients/{p['id']}/lesions", headers=auth(doctor)).json()
        visits = client.get(f"{API}/lesions/{lesion['id']}/timeline", headers=auth(doctor)).json()["visits"]
        assert len(visits) == 2 and all(v["notes"].startswith("SIMULATED FOLLOW-UP") and len(v["images"]) == 1 for v in visits)
