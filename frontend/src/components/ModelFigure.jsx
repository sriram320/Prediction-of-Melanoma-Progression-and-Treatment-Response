import { useEffect, useState } from "react";
import OutlinedPhoto from "./OutlinedPhoto.jsx";

// Real outputs of the trained model for a simulated demo lesion, exported by frontend/scripts/export-model-outputs.mjs
// into public/model-outputs/ (git-ignored). If they are not there, or their licence is unknown, nothing is shown.
const BASE = "/model-outputs/";
let manifest = null;

function loadManifest() {
  manifest ??= fetch(`${BASE}manifest.json`, { cache: "no-cache" })
    .then((r) => (r.ok && (r.headers.get("content-type") || "").includes("json") ? r.json() : null))
    .catch(() => null);
  return manifest;
}

export default function ModelFigure({ mrn = "DEMO-SIM-1", withMaps = true, id }) {
  const [lesion, setLesion] = useState(null);

  useEffect(() => {
    let alive = true;
    loadManifest().then((m) => {
      const found = m?.lesions?.find((l) => l.mrn === mrn);
      if (alive && found?.licence && found.files?.photo) setLesion(found);
    });
    return () => { alive = false; };
  }, [mrn]);

  if (!lesion) return null;
  const f = lesion.files;
  return (
    <figure className="model-figure" id={id}>
      <div className={`model-figure__row ${withMaps && f.difference_map ? "" : "model-figure__row--one"}`}>
        <div>
          <OutlinedPhoto src={BASE + f.photo} maskSrc={f.mask ? BASE + f.mask : null} className="model-figure__img"
            alt={`Latest simulated visit of ${lesion.mrn} with the lesion outline drawn by the model`} />
          <span className="model-figure__label">Lesion outline</span>
        </div>
        {withMaps && f.difference_map && (
          <div>
            <img src={BASE + f.difference_map} className="model-figure__img" draggable={false}
              alt={`Difference map of ${lesion.mrn}: first and latest visit side by side, areas of colour change marked`} />
            <span className="model-figure__label">Difference map: first and latest visit, colour changes marked. Shows image change, not proof of cancer.</span>
          </div>
        )}
      </div>
      <figcaption>
        Simulated follow-up of public ISIC image {lesion.isic_id} ({lesion.licence}). The outline and the difference map
        were made by the research model {lesion.model}, which is not for clinical use.
      </figcaption>
    </figure>
  );
}
