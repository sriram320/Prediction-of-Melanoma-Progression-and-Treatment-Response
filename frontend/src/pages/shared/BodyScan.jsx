import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { get, postForm } from "../../api/client.js";
import FileDrop from "../../components/FileDrop.jsx";
import Icon from "../../components/Icon.jsx";
import { Alert, Button, PageHeader } from "../../components/ui.jsx";
import { errorMessage } from "../../utils/format.js";
import { formatTbp, TBP_LIMITS, TBP_NOTICE, TBP_TITLE, tbpEffects } from "../../utils/tbp.js";

const SHOWN = 3;

function Lesion({ lesion: l, index }) {
  const effects = tbpEffects(l);
  const top = effects.filter((e) => e.moved).slice(0, SHOWN);
  return (
    <section className="card" aria-labelledby={`tbp-${index}-title`} id={`tbp-${index}`}>
      <div className="card__header">
        <h2 id={`tbp-${index}-title`} className="card__title">{l.label}</h2>
        <span className="badge">Research prototype</span>
      </div>
      {l.score == null ? (
        <Alert kind="warning">
          Not scored: {l.errors.slice(0, 4).join("; ")}{l.errors.length > 4 && ` and ${l.errors.length - 4} more problems`}.
        </Alert>
      ) : (
        <div className="stack stack--sm">
          <p>
            3D scan score <strong>{formatTbp(l.score)}</strong>.{" "}
            {l.flagged ? "Above the cut-off: flagged for a closer look by a doctor." : "Below the cut-off: not flagged. This does not mean it is safe."}
          </p>
          {l.head_neck && <Alert kind="warning">Head or neck: the model is weaker here and gives many more false alarms.</Alert>}
          {l.outside_training.length > 0 && (
            <Alert kind="warning">Outside anything the model was trained on, so the score is unreliable: {l.outside_training.join(", ")}.</Alert>
          )}
          <div>
            <h3 className="analysis-panel__h">What moved the score most</h3>
            <ul className="analysis-panel__summary">
              {top.length ? top.map((e) => <li key={e.key}>{e.text}</li>) : <li>Nothing moved it by an amount this page can show.</li>}
            </ul>
          </div>
          <details className="audit-trail">
            <summary>All {effects.length} reruns</summary>
            <div className="table-wrap">
              <table className="table table--compact">
                <thead><tr><th>Set to the middle value of the training lesions</th><th className="num">Score (now {formatTbp(l.score)})</th></tr></thead>
                <tbody>{effects.map((e) => <tr key={e.key}><td>{e.label}</td><td className="num">{e.shown}</td></tr>)}</tbody>
              </table>
            </div>
          </details>
        </div>
      )}
    </section>
  );
}

/** Objective O2: a model for 3D total-body scan measurements. Its results are shown here only and are not stored. */
export default function BodyScan() {
  const [files, setFiles] = useState([]);
  const info = useQuery({ queryKey: ["tbp", "info"], queryFn: () => get("/tbp/info") });
  const score = useMutation({
    mutationFn: () => {
      const fd = new FormData();
      fd.append("file", files[0]);
      return postForm("/tbp/score", fd);
    },
  });
  const m = info.data;

  return (
    <>
      <PageHeader title={TBP_TITLE} subtitle="Scores lesions from the measurements of a 3D total-body scan. It uses a table of numbers, not a photo." />
      <div className="stack stack--lg">
        <div className="card" id="tbp-limits">
          <div className="analysis-panel__notice">{TBP_NOTICE}</div>
          <ul className="analysis-panel__summary">{TBP_LIMITS.map((t) => <li key={t}>{t}</li>)}</ul>
        </div>

        <Alert kind="error">{info.isError ? errorMessage(info.error) : m && !m.installed ? "The 3D body scan model is not installed. No score can be made." : ""}</Alert>
        {m?.installed && (
          <div className="card stack stack--sm">
            <FileDrop id="tbp-file" files={files} onChange={(f) => { setFiles(f.slice(-1)); score.reset(); }} accept=".csv"
              hint={`One CSV file, one row per lesion, at most ${m.max_lesions} rows and 1 MB`} />
            <div>
              <Button id="tbp-submit" disabled={!files.length} loading={score.isPending} onClick={() => score.mutate()}>
                <Icon name="upload" size={16} /> Score the lesions
              </Button>
            </div>
            <Alert kind="error" id="tbp-error">{score.isError ? errorMessage(score.error) : ""}</Alert>
            <details className="audit-trail">
              <summary>The {m.columns.length} columns the file needs</summary>
              <p>Named as in the ISIC 2024 (SLICE-3D) metadata. Age, sex and body site may be empty. A column named lesion is used as the title; every other column is ignored.</p>
              <p className="mono" style={{ overflowWrap: "anywhere" }}>{m.columns.join(", ")}</p>
            </details>
            <p className="faint" style={{ fontSize: "0.82rem" }}>
              The file and the scores are not stored and not linked to a patient. Do not put names in the file.
            </p>
          </div>
        )}

        {score.data && (
          <>
            <p className="faint" id="tbp-model">
              {score.data.model_name} {score.data.model_version}, cut-off {formatTbp(score.data.cutoff)}: {score.data.lesions.filter((l) => l.flagged).length} of{" "}
              {score.data.lesions.length} flagged. Each line under a score is the model run again with one thing changed. The effects do not add up, and they
              explain the model, not the lesion.
            </p>
            {score.data.lesions.map((l, i) => <Lesion key={i} lesion={l} index={i} />)}
          </>
        )}
      </div>
    </>
  );
}
