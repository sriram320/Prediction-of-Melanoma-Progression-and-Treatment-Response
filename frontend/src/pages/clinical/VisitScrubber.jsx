import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { get } from "../../api/client.js";
import OutlinedPhoto from "../../components/OutlinedPhoto.jsx";
import { formatFeature, formatRisk, RISK_CATEGORIES, riskDigits, riskThresholds } from "../../utils/clinical.js";
import { fileUrl, thumbnailUrl } from "../../utils/files.js";
import { formatDate } from "../../utils/format.js";
import { animate } from "../../utils/motion.js";

const ts = (isoDate) => new Date(`${isoDate}T00:00:00`).getTime();
const PAD_L = 58;
const PAD_R = 18;
const PLOT_H = 96;
const LABEL_GAP = 13;

/** Tick values in priority order, without those whose label would sit within LABEL_GAP px of one already kept. */
function spacedTicks(values, yOf) {
  const kept = [];
  for (const v of values) {
    if (kept.some((k) => Math.abs(yOf(k) - yOf(v)) < LABEL_GAP)) continue;
    kept.push(v);
  }
  return new Set(kept);
}
const TITLE_H = 22;
const GAP = 14;
const TRACK_H = 58;

export function bestImage(visit) {
  return visit.images.find((i) => i.modality === "dermoscopic") || visit.images[0];
}

/** Width of an element, kept up to date. */
function useWidth(ref, fallback = 640) {
  const [width, setWidth] = useState(fallback);
  useLayoutEffect(() => {
    if (!ref.current) return undefined;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.max(260, Math.round(entry.contentRect.width))));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, [ref]);
  return width;
}

/**
 * The visit timeline. One handle chooses a visit: the photo of that visit with the model's outline, and the marker on
 * the risk and area curves, move with it. Only data the lesion page already loads is used.
 */
export default function VisitScrubber({ visits, prediction, lesionId, canViewAi }) {
  const shown = useMemo(() => visits.filter((v) => v.images.length), [visits]);
  const [index, setIndex] = useState(shown.length - 1);
  const [dragX, setDragX] = useState(null);
  const [showOutline, setShowOutline] = useState(true);
  const [pair, setPair] = useState({ src: null, mask: null, visitId: null });
  const wrapRef = useRef(null);
  const svgRef = useRef(null);
  const stageRef = useRef(null);
  const handleRef = useRef(null);
  const riskPathRef = useRef(null);
  const width = useWidth(wrapRef);

  useEffect(() => setIndex(shown.length - 1), [shown.length]);
  const safeIndex = Math.min(Math.max(index, 0), shown.length - 1);
  const visit = shown[safeIndex];
  const image = visit ? bestImage(visit) : null;

  const withAi = Boolean(prediction && canViewAi);
  const { data: allHistory } = useQuery({
    queryKey: ["lesion", lesionId, "timeline", "predictions", prediction?.id],
    queryFn: () => get(`/lesions/${lesionId}/predictions`),
    enabled: withAi,
  });
  const { data: exp } = useQuery({
    queryKey: ["prediction", prediction?.id, "explanation"],
    queryFn: () => get(`/predictions/${prediction.id}/explanation`),
    enabled: withAi,
  });

  // Newest result of the current model per visit, as in the risk trend chart.
  const riskByVisit = useMemo(() => {
    const out = new Map();
    for (const h of allHistory || []) {
      if (h.is_baseline || h.model.name !== prediction?.model.name || h.model.version !== prediction?.model.version) continue;
      out.set(h.visit_id, h);
    }
    return out;
  }, [allHistory, prediction]);
  const areaByVisit = useMemo(() => new Map((withAi ? prediction.visit_features : [])
    .filter((f) => f.features.area_relative_to_baseline != null)
    .map((f) => [f.visit_id, f.features.area_relative_to_baseline])), [prediction, withAi]);

  // Load the photo and its mask together, so the outline never sits on another visit's photo.
  useEffect(() => {
    if (!image) return undefined;
    let alive = true;
    const maskId = canViewAi ? image.mask_file_id : null;
    Promise.all([thumbnailUrl(image.file_id, 512), maskId ? fileUrl(maskId).catch(() => null) : null])
      .then(([src, mask]) => alive && setPair({ src, mask, visitId: visit.id }), () => {});
    return () => { alive = false; };
  }, [image?.file_id, image?.mask_file_id, canViewAi, visit?.id]);
  useEffect(() => { shown.forEach((v) => thumbnailUrl(bestImage(v).file_id, 512).catch(() => {})); }, [shown]);

  const loads = useRef(0);
  useEffect(() => {
    if (pair.visitId && loads.current++ > 0) animate(stageRef.current, [{ opacity: 0.45 }, { opacity: 1 }], { duration: 120 });
  }, [pair.visitId]);

  // Geometry
  const times = shown.map((v) => ts(v.visit_date));
  const t0 = Math.min(...times);
  const t1 = Math.max(...times);
  const xOf = (t) => (t1 === t0 ? (PAD_L + width - PAD_R) / 2 : PAD_L + ((t - t0) / (t1 - t0)) * (width - PAD_L - PAD_R));
  const xs = times.map(xOf);

  const riskPoints = shown.map((v, i) => ({ i, h: riskByVisit.get(v.id) })).filter((d) => d.h);
  const scored = riskPoints.filter((d) => !d.h.referral_flag && d.h.risk_score != null);
  const areaPoints = shown.map((v, i) => ({ i, a: areaByVisit.get(v.id) })).filter((d) => d.a != null);
  const plots = [];
  let y = 0;
  if (withAi && riskPoints.length) { plots.push({ kind: "risk", top: y + TITLE_H }); y += TITLE_H + PLOT_H + GAP; }
  if (withAi && areaPoints.length) { plots.push({ kind: "area", top: y + TITLE_H }); y += TITLE_H + PLOT_H + GAP; }
  const trackY = y + 18;
  const height = y + TRACK_H;

  const thresholds = riskThresholds(prediction?.model);
  const riskY = (top, v) => top + PLOT_H - v * PLOT_H;
  const areas = areaPoints.map((d) => d.a);
  const aMin = Math.min(1, ...areas) * 0.96;
  const aMax = Math.max(1, ...areas) * 1.04;
  const areaY = (top, v) => top + PLOT_H - ((v - aMin) / (aMax - aMin || 1)) * PLOT_H;
  const riskPath = (top) => scored.map((d, k) => `${k ? "L" : "M"}${xs[d.i]},${riskY(top, d.h.risk_score)}`).join(" ");
  const areaPath = (top) => areaPoints.map((d, k) => `${k ? "L" : "M"}${xs[d.i]},${areaY(top, d.a)}`).join(" ");

  // Draw the risk line once when a result opens.
  useEffect(() => {
    const path = riskPathRef.current;
    if (!path || scored.length < 2) return;
    const len = path.getTotalLength();
    animate(path, [{ strokeDasharray: `${len} ${len}`, strokeDashoffset: len }, { strokeDasharray: `${len} ${len}`, strokeDashoffset: 0 }],
      { duration: 400 });
  }, [prediction?.id, scored.length]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!shown.length) return null;

  const nearest = (clientX) => {
    const box = svgRef.current.getBoundingClientRect();
    const px = ((clientX - box.left) / box.width) * width;
    let best = 0;
    xs.forEach((x, i) => { if (Math.abs(x - px) < Math.abs(xs[best] - px)) best = i; });
    return { best, px: Math.min(Math.max(px, xs[0]), xs[xs.length - 1]) };
  };
  const onPointerDown = (e) => {
    if (e.button !== 0) return;
    svgRef.current.setPointerCapture(e.pointerId);
    const { best, px } = nearest(e.clientX);
    setIndex(best);
    setDragX(px);
    handleRef.current?.focus({ preventScroll: true });
  };
  const onPointerMove = (e) => {
    if (dragX === null) return;
    const { best, px } = nearest(e.clientX);
    setDragX(px);
    if (best !== safeIndex) setIndex(best);
  };
  const onPointerUp = () => setDragX(null);
  const onKeyDown = (e) => {
    const step = { ArrowLeft: -1, ArrowDown: -1, PageDown: -1, ArrowRight: 1, ArrowUp: 1, PageUp: 1 }[e.key];
    if (step) setIndex((i) => Math.min(Math.max(i + step, 0), shown.length - 1));
    else if (e.key === "Home") setIndex(0);
    else if (e.key === "End") setIndex(shown.length - 1);
    else return;
    e.preventDefault();
  };

  const knobX = dragX ?? xs[safeIndex];
  const risk = riskByVisit.get(visit.id);
  const area = areaByVisit.get(visit.id);
  const weight = exp?.attention_weights?.[visit.id];
  const cat = risk && !risk.referral_flag ? RISK_CATEGORIES[risk.risk_category] : null;
  const valueText = `Visit ${safeIndex + 1} of ${shown.length}, ${formatDate(visit.visit_date)}`;
  const minGap = width / Math.max(shown.length, 1);

  return (
    <section className="card" aria-labelledby="scrubber-title" style={{ marginBottom: 20 }}>
      <div className="card__header">
        <h2 id="scrubber-title" className="card__title">Visit timeline</h2>
      </div>
      <div className="scrubber">
        <div className="scrubber__stage" ref={stageRef}>
          {pair.src && (
            <OutlinedPhoto src={pair.src} maskSrc={pair.mask} showOutline={showOutline}
              alt={`Photo of visit ${safeIndex + 1}, ${formatDate(visit.visit_date)}${pair.mask && showOutline ? ", with the model's lesion outline" : ""}`} />
          )}
        </div>
        <div className="scrubber__readout">
          <p className="scrubber__visit">Visit {safeIndex + 1} of {shown.length}</p>
          <dl className="scrubber__facts">
            <dt>Date</dt><dd>{formatDate(visit.visit_date)}</dd>
            {withAi && <><dt>Area vs first visit</dt><dd>{area != null ? formatFeature("area_relative_to_baseline", area) : "Not measured"}</dd></>}
            {withAi && (
              <>
                <dt>Risk score</dt>
                <dd>
                  {cat ? (
                    <span className="row" style={{ gap: 8 }}>
                      <strong>{formatRisk(risk.risk_score, prediction?.model)}</strong>
                      <span className={`mark mark--${cat.tone}`} aria-hidden="true" />{cat.label}
                    </span>
                  ) : risk?.referral_flag ? (
                    <span className="row" style={{ gap: 8 }}><span className="mark mark--none" aria-hidden="true" />Needs dermatologist review</span>
                  ) : "Not analysed at this visit"}
                </dd>
              </>
            )}
            {weight != null && <><dt>Model attention</dt><dd>{Math.round(weight * 100)}%</dd></>}
            {visit.excluded && <><dt>Analysis</dt><dd>Excluded from analysis</dd></>}
          </dl>
          {canViewAi && image?.mask_file_id && (
            <label className="checkbox scrubber__toggle" htmlFor="scrubber-outline-toggle">
              <input type="checkbox" id="scrubber-outline-toggle" checked={showOutline} onChange={(e) => setShowOutline(e.target.checked)} />
              Show the model's lesion outline
            </label>
          )}
          <p className="scrubber__hint">Drag the handle or use the arrow keys to move between visits.</p>
        </div>

        <div className="scrubber__plots" ref={wrapRef}>
          <svg ref={svgRef} className="scrubber__svg" width={width} height={height} viewBox={`0 0 ${width} ${height}`}
            onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp}
            role="group" aria-labelledby="scrubber-title">
            {plots.map((p) => (p.kind === "risk" ? (
              <g key="risk">
                <text x={0} y={p.top - 8}>Risk score, analysed visits</text>
                {(() => {
                  const labelled = spacedTicks([...thresholds, 0, 1], (v) => riskY(p.top, v));
                  return [0, ...thresholds, 1].map((v) => (
                    <g key={v}>
                      <line x1={PAD_L} x2={width - PAD_R} y1={riskY(p.top, v)} y2={riskY(p.top, v)}
                        stroke="var(--rule)" strokeDasharray={v > 0 && v < 1 ? "3 3" : undefined} />
                      {labelled.has(v) && <text x={PAD_L - 8} y={riskY(p.top, v) + 4} textAnchor="end">{+v.toFixed(riskDigits(prediction?.model))}</text>}
                    </g>
                  ));
                })()}
                {scored.length >= 2 && (
                  <path ref={riskPathRef} d={riskPath(p.top)} fill="none" stroke="var(--moss)" strokeWidth="2"
                    strokeLinejoin="round" strokeLinecap="round" />
                )}
                {riskPoints.map((d) => (d.h.referral_flag || d.h.risk_score == null ? (
                  <rect key={d.i} x={xs[d.i] - 5} y={riskY(p.top, 0.5) - 5} width="10" height="10" fill="var(--none-mark)"
                    stroke="var(--ink)" strokeWidth="1"><title>{`${formatDate(shown[d.i].visit_date)}: needs dermatologist review`}</title></rect>
                ) : (
                  <circle key={d.i} cx={xs[d.i]} cy={riskY(p.top, d.h.risk_score)} r="5" fill="var(--moss)" stroke="var(--chalk)" strokeWidth="2">
                    <title>{`${formatDate(shown[d.i].visit_date)}: risk score ${formatRisk(d.h.risk_score, prediction?.model)}`}</title>
                  </circle>
                )))}
                {risk && (risk.referral_flag || risk.risk_score == null
                  ? <rect x={xs[safeIndex] - 8} y={riskY(p.top, 0.5) - 8} width="16" height="16" fill="none" stroke="var(--ink)" strokeWidth="2" />
                  : <circle cx={xs[safeIndex]} cy={riskY(p.top, risk.risk_score)} r="8" fill="none" stroke="var(--ink)" strokeWidth="2" />)}
              </g>
            ) : (
              <g key="area">
                <text x={0} y={p.top - 8}>Area vs first visit</text>
                {(() => {
                  const labelled = spacedTicks([1, aMax, aMin], (v) => areaY(p.top, v));
                  return [aMin, 1, aMax].map((v) => (
                    <g key={v}>
                      <line x1={PAD_L} x2={width - PAD_R} y1={areaY(p.top, v)} y2={areaY(p.top, v)} stroke="var(--rule)" />
                      {labelled.has(v) && <text x={PAD_L - 8} y={areaY(p.top, v) + 4} textAnchor="end">{formatFeature("area_relative_to_baseline", v)}</text>}
                    </g>
                  ));
                })()}
                {areaPoints.length >= 2 && <path d={areaPath(p.top)} fill="none" stroke="var(--moss)" strokeWidth="2" strokeLinejoin="round" />}
                {areaPoints.map((d) => (
                  <circle key={d.i} cx={xs[d.i]} cy={areaY(p.top, d.a)} r="4.5" fill="var(--moss)" stroke="var(--chalk)" strokeWidth="2">
                    <title>{`${formatDate(shown[d.i].visit_date)}: ${formatFeature("area_relative_to_baseline", d.a)}`}</title>
                  </circle>
                ))}
                {area != null && <circle cx={xs[safeIndex]} cy={areaY(p.top, area)} r="8" fill="none" stroke="var(--ink)" strokeWidth="2" />}
              </g>
            )))}

            {plots.length > 0 && <line x1={knobX} x2={knobX} y1={TITLE_H - 4} y2={trackY} stroke="var(--ink)" strokeWidth="1" />}
            <line x1={xs[0]} x2={xs[xs.length - 1]} y1={trackY} y2={trackY} stroke="var(--ink-2)" strokeWidth="2" className="scrubber__track" />
            {shown.map((v, i) => {
              const label = i === 0 || i === shown.length - 1 || i === safeIndex || minGap > 92;
              return (
                <g key={v.id}>
                  <circle cx={xs[i]} cy={trackY} r="5" fill="var(--chalk)" stroke="var(--ink-2)" strokeWidth="2" />
                  {label && (
                    <text x={xs[i]} y={trackY + 30} textAnchor={i === 0 && shown.length > 1 ? "start" : i === shown.length - 1 && shown.length > 1 ? "end" : "middle"}
                      style={i === safeIndex ? { fill: "var(--ink)", fontWeight: 700 } : undefined}>{formatDate(v.visit_date)}</text>
                  )}
                </g>
              );
            })}
            <g ref={handleRef} className="scrubber__handle" tabIndex={0} role="slider" aria-label="Visit"
              aria-valuemin={1} aria-valuemax={shown.length} aria-valuenow={safeIndex + 1} aria-valuetext={valueText}
              onKeyDown={onKeyDown}>
              <circle className="scrubber__focus" cx={knobX} cy={trackY} r="17" fill="none" stroke="var(--ink)" strokeWidth="2.5" />
              <circle className="scrubber__knob" cx={knobX} cy={trackY} r="11" fill="var(--moss)" stroke="var(--chalk)" strokeWidth="3" />
            </g>
          </svg>
        </div>
      </div>
    </section>
  );
}
