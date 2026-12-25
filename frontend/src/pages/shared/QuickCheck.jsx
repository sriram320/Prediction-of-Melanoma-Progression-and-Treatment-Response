import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { get, postPhoto } from "../../api/client.js";
import Icon from "../../components/Icon.jsx";
import { Alert, Button, PageHeader } from "../../components/ui.jsx";
import { errorMessage } from "../../utils/format.js";
import { QUICK_NOTICE, QUICK_TITLE, quickAnswer, quickLimits } from "../../utils/quick.js";

const TYPES = "image/jpeg,image/png";

/** One photo in, one careful answer out. The photo and the answer are not stored, here or on the server. */
export default function QuickCheck() {
  const [photo, setPhoto] = useState(null); // {file, url}
  const [kind, setKind] = useState("phone");
  const camera = useRef(null);
  const album = useRef(null);
  const answerBox = useRef(null);
  const info = useQuery({ queryKey: ["quick", "info"], queryFn: () => get("/quick/info") });
  const check = useMutation({ mutationFn: () => postPhoto(`/quick/check?kind=${kind}`, photo.file), gcTime: 0 });
  const answer = check.data && quickAnswer(check.data, kind);

  useEffect(() => () => { if (photo) URL.revokeObjectURL(photo.url); }, [photo]);
  useEffect(() => { if (check.data) answerBox.current?.focus(); }, [check.data]);

  const choose = (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    check.reset();
    setPhoto({ file, url: URL.createObjectURL(file) });
  };
  const clear = () => { check.reset(); setPhoto(null); };

  return (
    <>
      <PageHeader title={QUICK_TITLE} subtitle="A first look at one photo of a spot on the skin. It never replaces a doctor." />
      <div className="stack stack--lg quick">
        <div className="analysis-panel__notice" id="quick-notice">{QUICK_NOTICE}</div>
        <Alert kind="error">{info.isError ? errorMessage(info.error) : info.data && !info.data.installed ? "The quick check model is not installed. No photo can be checked." : ""}</Alert>

        {info.data?.installed && (
          <div className="card stack">
            <fieldset className="quick__kind">
              <legend>How was the photo taken?</legend>
              {[["phone", "Phone or ordinary camera"], ["dermoscopy", "Dermatoscope (skin microscope)"]].map(([v, label]) => (
                <label key={v}><input type="radio" name="quick-kind" value={v} checked={kind === v} onChange={() => { setKind(v); check.reset(); }} /> {label}</label>
              ))}
            </fieldset>
            <div className="quick__buttons">
              <Button id="quick-camera" variant={photo ? "secondary" : undefined} onClick={() => camera.current.click()}><Icon name="eye" size={16} /> Take a photo</Button>
              <Button id="quick-album" variant="secondary" onClick={() => album.current.click()}><Icon name="upload" size={16} /> Choose a photo</Button>
              <input ref={camera} type="file" accept={TYPES} capture="environment" hidden id="quick-camera-input" onChange={choose} />
              <input ref={album} type="file" accept={TYPES} hidden id="quick-album-input" onChange={choose} />
            </div>
            {photo && (
              <>
                <img src={photo.url} alt="The chosen photo" className="quick__photo" />
                <div className="quick__buttons">
                  <Button id="quick-submit" loading={check.isPending} onClick={() => check.mutate()}>Check this photo</Button>
                  <Button id="quick-clear" variant="ghost" onClick={clear}>Remove the photo</Button>
                </div>
              </>
            )}
            <Alert kind="error" id="quick-error">{check.isError ? errorMessage(check.error) : ""}</Alert>
            <p className="faint">The photo is checked in memory and then forgotten. It is not saved and not linked to a patient. Only the fact that a check was made is logged.</p>
          </div>
        )}

        {answer && (
          <section className="card quick__answer" id="quick-answer" data-answer={answer.key} ref={answerBox} tabIndex={-1} aria-labelledby="quick-answer-title">
            <h2 id="quick-answer-title">{answer.title}</h2>
            <p>{answer.text}</p>
            {answer.quality && <p>{answer.quality}</p>}
            <p className="faint">{check.data.model_name} {check.data.model_version}. This page never says that a spot is harmless. If a spot is new, changing, bleeding or worrying you, see a doctor whatever the answer.</p>
          </section>
        )}

        <section className="card" aria-labelledby="quick-limits-title">
          <h2 id="quick-limits-title" className="card__title">What this page cannot do</h2>
          <ul className="analysis-panel__summary" id="quick-limits">{quickLimits().map((t) => <li key={t}>{t}</li>)}</ul>
        </section>
      </div>
    </>
  );
}
