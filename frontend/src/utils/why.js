// "Why the model gave this score": fixed sentences filled with the scores of real reruns of the model
// (ml_service/app/longitudinal/why.py). Nothing here is estimated or worded by a model.
import { formatRisk, RISK_CATEGORIES } from "./clinical.js";
import { formatDate } from "./format.js";

const CHANGES = {
  size: "The lesion's size",
  asymmetry: "Its asymmetry",
  border: "Its border and shape",
  colour: "Its colours",
  dark: "Its dark areas",
  blue_grey: "Its blue-grey areas",
  texture: "Its fine texture",
  pattern: "The pattern inside the lesion",
  outline: "The match between the outlines, once the photos are lined up",
  image: "How the photos look to the image model",
};
const TYPICAL = {
  image_level: ["The image model's melanoma estimate for the photos", "With the middle value of the lesions the model was calibrated on"],
  schedule: ["The number and spacing of the visits", "With the usual 3 visits over 12 months"],
  alignment: ["How closely the photos line up", "With the usual closeness"],
};
export const TOP_CHANGES = 3;

/** The three lists shown beside a result, and every rerun for the full table. Null when there is nothing to explain. */
export function explainScore(p) {
  const effects = p.score_effects || [];
  if (!effects.length || p.risk_score == null) return null;
  const shown = (v) => formatRisk(v, p.model);
  const now = shown(p.risk_score);
  const rows = effects.map((e) => {
    const moved = shown(e.score_without) !== now; // smaller than the page can show: say that it did not move the score
    const verb = p.risk_score > e.score_without ? "raised" : "lowered";
    const cut = e.category_without !== p.risk_category
      ? ` By the cut-offs alone, that would be: ${RISK_CATEGORIES[e.category_without].label.toLowerCase()}.` : "";
    const score = `the score would be ${shown(e.score_without)} instead of ${now}.${cut}`;
    const [label, text] = e.kind === "visit"
      ? [`Visit of ${formatDate(e.visit_date)}`, `The visit of ${formatDate(e.visit_date)} ${verb} the score most. Without it, ${score}`]
      : e.kind === "change"
        ? [`${CHANGES[e.key]}: no change`, `${CHANGES[e.key]}: the change ${verb} the score. Had it stayed as in the first visit, ${score}`]
        : [`${TYPICAL[e.key][0]}: usual value`, `${TYPICAL[e.key][0]} ${verb} the score. ${TYPICAL[e.key][1]}, ${score}`];
    return { ...e, id: `${e.kind}-${e.key}`, moved, label, text, shown: shown(e.score_without), size: Math.abs(p.risk_score - e.score_without) };
  }).sort((a, b) => b.size - a.size);
  const of = (kind) => rows.filter((r) => r.kind === kind);
  const some = (kind, n) => of(kind).filter((r) => r.moved).slice(0, n).map((r) => r.text);
  return {
    visit: of("visit").length === 0 ? "With only two visits, the effect of a single visit cannot be worked out: one visit alone has no score."
      : some("visit", 1)[0] || "Leaving out any one visit does not move the score.",
    changes: some("change", TOP_CHANGES),
    other: some("typical", 3),
    countsVisits: of("typical").length > 0, // v3 uses the number of visits itself
    rows,
    now,
  };
}
