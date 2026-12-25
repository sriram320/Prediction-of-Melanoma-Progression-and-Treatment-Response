// Fixed sentences for the difference map. The same words are in backend/app/services/report_pdf.py.
export const DIFFERENCE_TITLE = "Difference map: image change, not proof of cancer";

export const DIFFERENCE_TEXT = "Left: first visit. Right: latest visit, turned and scaled to match the first. Yellow lines mark areas of the lesion "
  + "whose colour clearly differs between the two photos. Hair, glare, pressure or lighting can also be marked. "
  + "Scaling can hide growth: see the measurements for size.";

export const NO_DIFFERENCE_MAP = {
  alignment: "No difference map: the two photos could not be aligned reliably, so marked areas could be wrong.",
  outline: "No difference map: the lesion could not be outlined in every photo needed.",
  skin: "No difference map: too little skin is visible around the lesion to even out the lighting.",
  old: "No difference map: this result was made by an earlier version. Run the analysis again to get one.",
};

export function markedShare(share) {
  if (!share) return "No area differs clearly. This does not mean that the lesion is harmless.";
  return `${share < 0.01 ? "Less than 1%" : `About ${Math.round(share * 100)}%`} of the compared area is marked.`;
}
