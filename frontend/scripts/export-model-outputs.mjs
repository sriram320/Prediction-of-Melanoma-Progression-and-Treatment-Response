// Saves real outputs of the trained model for the simulated demo lesions DEMO-SIM-1 and DEMO-SIM-2 into
// public/model-outputs/ (git-ignored; never commit them). The public pages show them only if they are there.
//
// Needs a running MelanoTrack with the trained model, the simulated demo patients seeded and analysed (see README).
//   $env:MT_PASSWORD = "<demo password>"; node scripts/export-model-outputs.mjs        (from frontend/)
// Optional: MT_API (default http://localhost:8000/api/v1), MT_HOSPITAL (DEMO01), MT_EMAIL (doctor@demo.example).
// The licence of each source image is looked up in the ISIC archive; a lesion whose licence cannot be confirmed, or
// whose result comes from the stand-in model, is left out.
import { mkdir, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "public", "model-outputs");
const API = process.env.MT_API || "http://localhost:8000/api/v1";
const HOSPITAL = process.env.MT_HOSPITAL || "DEMO01";
const EMAIL = process.env.MT_EMAIL || "doctor@demo.example";
const PASSWORD = process.env.MT_PASSWORD;
const MRNS = ["DEMO-SIM-1", "DEMO-SIM-2"];
const EXT = { "image/png": "png", "image/jpeg": "jpg" };

if (!PASSWORD) {
  console.error("Set MT_PASSWORD to the demo password first.");
  process.exit(1);
}

async function login() {
  const r = await fetch(`${API}/auth/hospital/login`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ hospital_code: HOSPITAL, email: EMAIL, password: PASSWORD }),
  });
  if (!r.ok) throw new Error(`Sign-in failed (${r.status})`);
  return (await r.json()).access_token;
}

const api = (token) => async (path) => {
  const r = await fetch(`${API}${path}`, { headers: { Authorization: `Bearer ${token}` } });
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r;
};

async function licenceOf(isicId) {
  try {
    const r = await fetch(`https://api.isic-archive.com/api/v2/images/${isicId}/`);
    if (!r.ok) return null;
    const d = await r.json();
    return d.copyright_license ? { licence: d.copyright_license, attribution: d.attribution || null } : null;
  } catch {
    return null;
  }
}

async function main() {
  const get = api(await login());
  await rm(OUT, { recursive: true, force: true });
  await mkdir(OUT, { recursive: true });
  const patients = (await (await get(`/patients?q=DEMO-SIM&page_size=50`)).json()).items;
  const lesions = [];
  for (const mrn of MRNS) {
    const patient = patients.find((p) => p.mrn === mrn);
    if (!patient) { console.log(`${mrn}: not found, skipped`); continue; }
    const [lesion] = await (await get(`/patients/${patient.id}/lesions`)).json();
    const timeline = await (await get(`/lesions/${lesion.id}/timeline`)).json();
    const pred = timeline.latest_prediction;
    if (!pred || pred.model.is_mock) { console.log(`${mrn}: no result of the trained model, skipped`); continue; }
    const visit = [...timeline.visits].reverse().find((v) => v.images.length && !v.excluded);
    const image = visit.images.find((i) => i.modality === "dermoscopic") || visit.images[0];
    const isicId = (visit.notes || "").match(/ISIC_\d+/)?.[0];
    const licence = isicId && (await licenceOf(isicId));
    if (!licence) { console.log(`${mrn}: licence of the source image could not be confirmed, skipped`); continue; }
    const exp = await (await get(`/predictions/${pred.id}/explanation`)).json();

    await mkdir(join(OUT, mrn), { recursive: true });
    const files = {};
    for (const [name, fileId] of [["photo", image.file_id], ["mask", image.mask_file_id],
      ["difference_map", exp.difference_map_file_id], ["highlight_map", exp.saliency_file_id]]) {
      if (!fileId) continue;
      const r = await get(`/files/${fileId}/content`);
      const file = `${mrn}/${name.replace("_", "-")}.${EXT[r.headers.get("content-type")] || "png"}`;
      await writeFile(join(OUT, file), Buffer.from(await r.arrayBuffer()));
      files[name] = file;
    }
    const history = await (await get(`/lesions/${lesion.id}/predictions`)).json();
    lesions.push({
      mrn, isic_id: isicId, ...licence, model: `${pred.model.name} ${pred.model.version}`, visit_date: visit.visit_date,
      risk_score: pred.risk_score, risk_category: pred.referral_flag ? null : pred.risk_category,
      highlight_passed_check: exp.saliency_passed_check, files,
      risk_by_visit: history.filter((h) => !h.is_baseline && h.model.name === pred.model.name && h.model.version === pred.model.version)
        .map((h) => ({ visit_date: h.visit_date, risk_score: h.referral_flag ? null : h.risk_score })),
    });
    console.log(`${mrn}: ${Object.keys(files).length} pictures, ${isicId} (${licence.licence})`);
  }
  await writeFile(join(OUT, "manifest.json"), JSON.stringify({ generated: new Date().toISOString(), api: API, lesions }, null, 2));
  console.log(`Written to ${OUT}`);
}

main().catch((err) => {
  console.error(err.message);
  process.exit(1);
});
