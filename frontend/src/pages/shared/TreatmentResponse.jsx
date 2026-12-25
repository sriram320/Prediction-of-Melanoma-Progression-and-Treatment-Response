import { useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { postForm } from "../../api/client.js";
import FileDrop from "../../components/FileDrop.jsx";
import Icon from "../../components/Icon.jsx";
import { Alert, Button, PageHeader } from "../../components/ui.jsx";
import {
  CT_LIMITS, CT_NOTICE, CT_RULE_TEXT, CT_SOURCE, CT_STATES, CT_TITLE, ctAnswer, ctWarnings, formatMl,
} from "../../utils/ctresponse.js";
import { errorMessage } from "../../utils/format.js";

const MAX_FILES = 13;

function Stat({ label, value, note }) {
  return (
    <div className="stat">
      <span className="stat__label">{label}</span>
      <span className="stat__value">{value}</span>
      {note && <span className="stat__note">{note}</span>}
    </div>
  );
}

const images = (n) => `${n} scan image${n === 1 ? "" : "s"}`;

function Result({ result: r }) {
  const answer = ctAnswer(r);
  return (
    <section className="card stack stack--sm" aria-labelledby="ct-label" id="ct-result">
      <div className="card__header">
        <h2 id="ct-label" className="card__title">{answer.title}</h2>
        <span className="badge">Research prototype</span>
      </div>
      <p id="ct-change">{answer.text}</p>
      {ctWarnings(r).map((t) => <Alert key={t} kind="warning">{t}</Alert>)}
      <div className="stat-grid">
        <Stat label="Total volume before" value={formatMl(r.before_mm3)} note={images(r.images_before)} />
        <Stat label="Total volume after" value={formatMl(r.after_mm3)} note={images(r.images_after)} />
        <Stat label="Lesions gone" value={r.gone} />
        <Stat label="New lesions" value={r.new} />
        <Stat label="Lesions still there" value={r.still_there} note={r.merged > 0 ? `and ${r.merged} merged with another` : null} />
      </div>
      <p className="faint">{CT_RULE_TEXT}</p>
      <details className="audit-trail" id="ct-lesions">
        <summary>All {r.lesions.length} lesions of patient {r.patient}</summary>
        <div className="table-wrap">
          <table className="table table--compact">
            <thead><tr><th>Lesion</th><th>Site</th><th>Change</th><th className="num">Before</th><th className="num">After</th></tr></thead>
            <tbody>
              {r.lesions.map((l) => (
                <tr key={l.lesion}>
                  <td>{l.lesion}</td><td>{l.site}</td>
                  <td>{l.assessable ? CT_STATES[l.state] : "Not counted: outside the other scan"}{l.merged_into != null && ` into lesion ${l.merged_into}`}</td>
                  <td className="num">{formatMl(l.before_mm3)}</td>
                  <td className="num">{l.state === "merged" ? "in the other lesion" : formatMl(l.after_mm3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

/** Objective O5: change in tumour volume between two CT scans. Shown here only: not stored and not linked to a patient. */
export default function TreatmentResponse() {
  const [files, setFiles] = useState([]);
  const assess = useMutation({
    mutationFn: () => {
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f));
      return postForm("/ct-response", fd);
    },
  });

  return (
    <>
      <PageHeader title={CT_TITLE} subtitle="Compares the tumours outlined on a baseline CT with those on a follow-up CT of the same patient." />
      <div className="stack stack--lg">
        <div className="card" id="ct-limits">
          <div className="analysis-panel__notice">{CT_NOTICE}</div>
          <ul className="analysis-panel__summary">{CT_LIMITS.map((t) => <li key={t}>{t}</li>)}</ul>
        </div>
        <div className="card stack stack--sm">
          <FileDrop id="ct-files" files={files} onChange={(f) => { setFiles(f); assess.reset(); }} multiple maxFiles={MAX_FILES} accept=".gz,.csv"
            hint="All files of one patient: the baseline outlines (BL), the follow-up outlines (FU) and the lesion table (CSV)" />
          <div>
            <Button id="ct-submit" disabled={!files.length} loading={assess.isPending} onClick={() => assess.mutate()}>
              <Icon name="upload" size={16} /> Compare the scans
            </Button>
          </div>
          <Alert kind="error" id="ct-error">{assess.isError ? errorMessage(assess.error) : ""}</Alert>
          <p className="faint" style={{ fontSize: "0.82rem" }}>
            The files and the result are not kept and not linked to a patient record. Keep the file names of the dataset, and do not put names in them.
          </p>
        </div>
        {assess.data && <Result result={assess.data} />}
        <section className="card stack stack--sm" aria-labelledby="ct-source-title" id="ct-source">
          <h2 id="ct-source-title" className="card__title">Data, licence and citation</h2>
          <p>{CT_SOURCE.data}</p>
          <p>{CT_SOURCE.paper}</p>
          <p>Licence: {CT_SOURCE.licence}</p>
          <p className="faint">{CT_SOURCE.mirror}</p>
        </section>
      </div>
    </>
  );
}
