// The quick check page: the only four answers it may give, and fixed sentences. The numbers are those of the one test
// (results/quickcheck_2026-12-25/results.json; npm test compares them).
export const QUICK_TITLE = "Quick check of one photo";
export const QUICK_NOTICE = "RESEARCH PROTOTYPE — NOT A DIAGNOSIS";
export const ANSWERS = {
  see_dermatologist: "See a dermatologist soon",
  other_skin_problem: "Looks like another skin problem - not assessed for cancer",
  cannot_tell: "Cannot tell - please see a doctor",
  not_skin: "Not a skin photo",
};
const CANNOT = "The computer cannot judge this spot. That is not good news or bad news: only a doctor can tell.";
const REASONS = {
  above: "The computer found a pattern that it has also seen in skin cancers. Many of these warnings turn out to be something else, but a doctor should look at the spot.",
  other: "The photo looks more like a rash or another skin problem than a single spot. The computer has not checked it for cancer. If it does not get better, or a spot is changing, see a doctor.",
  not_skin: "The computer did not recognise skin in this picture. Take a sharp, close photo of the spot in good light. If you are worried about a spot, see a doctor whatever this page says.",
  not_dermoscopy: "This does not look like a picture taken through a dermatoscope. If it came from a phone camera, choose \"Phone or ordinary camera\" and check it again.",
  too_small: "The picture is too small. Use the original photo, not a thumbnail.",
};
const NOT_SHOWN = {
  phone: "For photos from a phone or ordinary camera the computer was not reliable enough in its test, so this page gives no opinion on them.",
  dermoscopy: "For dermatoscope pictures the computer was not reliable enough in its test, so this page gives no opinion on them.",
};
const FLAGS = { blur: "blurred", glare: "shiny or over-lit in places", too_dark: "too dark", overexposed: "too bright", low_resolution: "small" };

/** What the page shows for one answer. An answer it does not know becomes "cannot tell". */
export function quickAnswer(result, kind) {
  const key = ANSWERS[result?.answer] ? result.answer : "cannot_tell";
  const text = key === "cannot_tell" && result?.reason === "not_shown" ? `${NOT_SHOWN[kind]} ${CANNOT}` : REASONS[result?.reason] || CANNOT;
  const flags = key === "not_skin" ? [] : (result?.quality_flags || []).map((f) => FLAGS[f]).filter(Boolean);
  return { key, title: ANSWERS[key], text, quality: flags.length ? `The photo may be ${flags.join(", ")}. A better photo can change the answer.` : "" };
}
