// The treatment response page: fixed sentences. Rules and limits: docs/CT_RESPONSE_RULES.md (npm test compares them with the backend).
export const CT_TITLE = "Treatment response on CT";
export const CT_NOTICE = "RESEARCH PROTOTYPE — NOT FOR CLINICAL USE";
export const CT_LIMITS = [
  "It measures change between two CT scans, from tumour outlines drawn by radiologists. It is a calculation, not an AI model.",
  "It does not predict response, and it does not know which treatment was given or whether the treatment caused the change.",
  "It is not skin imaging. It has nothing to do with the photos, the risk score or the category of a lesion.",
  "The limits for the labels are a judgement, not a clinical standard such as RECIST, and must not be read as one.",
];
export const CT_RULES = { shrinking: 0.7, growing: 1.3 };
export const CT_RULE_TEXT =
  "Shrinking: the total is at least 30% smaller. Growing: at least 30% larger. Stable: anything between. New lesions count in the total.";
export const CT_SOURCE = {
  data: "Küstner T, Peisen F, Gatidis S, et al. Longitudinal-CT. University of Tübingen, 2025. doi:10.57754/FDAT.75kj1-64747",
  paper: "Gatidis S, et al. A longitudinal whole-body CT dataset with manually annotated tumor lesions. Scientific Data 13, 1139 (2026). doi:10.1038/s41597-026-07466-y",
  licence: "CC BY-NC 4.0: non-commercial use only, with this citation.",
  mirror: "The example files come from an unofficial copy (huggingface.co/datasets/linghs007/Longitudinal-CT), because the university's server did not answer. They are not yet checked against the official files.",
};
const LABELS = { shrinking: "Shrinking", stable: "Stable", growing: "Growing" };
export const CT_STATES = { still_there: "Still there", merged: "Merged", gone: "Gone", new: "New" };

/** mm3 as ml. Small volumes keep more digits, so that a small tumour never reads as 0. */
export function formatMl(mm3) {
  const ml = mm3 / 1000;
  if (ml === 0) return "0 ml";
  if (ml < 0.01) return "under 0.01 ml";
  return `${ml.toFixed(ml < 1 ? 2 : ml < 100 ? 1 : 0)} ml`;
}

const lesions = (n) => `${n} lesion${n === 1 ? "" : "s"}`;

/** Never rounds across a limit, so that the text cannot contradict the label. */
function percent(ratio, label) {
  const p = Math.abs(ratio - 1) * 100;
  if (p < 1) return "less than 1";
  return label === "stable" && p >= 29.5 ? "just under 30" : p.toFixed(0);
}

export function ctAnswer(r) {
  if (r.label == null) return { title: "No label", text: "No baseline lesion can be compared, so there is no change to measure." };
  const change = r.ratio === 1 ? "The total tumour volume is unchanged."
    : r.after_mm3 === 0 ? "No outlined tumour is left in the follow-up scan. This does not mean that the patient is cured."
      : r.ratio >= 10 ? `The total tumour volume is ${r.ratio.toFixed(0)} times as large as at baseline.`
        : `The total tumour volume is ${percent(r.ratio, r.label)}% ${r.ratio < 1 ? "smaller" : "larger"} than at baseline.`;
  return { title: LABELS[r.label], text: change };
}

export function ctWarnings(r) {
  const out = [];
  if (r.new > 0) out.push(`${lesions(r.new)} new in the follow-up scan. New lesions can mean that the disease is progressing, even if the total volume falls.`);
  if (r.not_assessable > 0) {
    out.push(`${lesions(r.not_assessable)} left out of both totals: the place was not covered by the other scan, so gone or new cannot be told.`);
  }
  return out;
}
