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
  not_skin: "The computer did not recognise skin in this picture. It is often wrong about this: in its test it said so for 24% of real phone photos of skin. If this is a photo of your skin and you are worried about a spot, see a doctor whatever this page says.",
  not_dermoscopy: "This does not look like a picture taken through a dermatoscope. If it came from a phone camera, choose \"Phone or ordinary camera\" and check it again.",
  too_small: "The picture is too small. Use the original photo, not a thumbnail.",
};
const NOT_SHOWN = {
  phone: "For photos from a phone or ordinary camera the computer was not reliable enough in its test, so this page gives no opinion on them.",
  dermoscopy: "For dermatoscope pictures the computer was not reliable enough in its test, so this page gives no opinion on them.",
};
const FLAGS = { blur: "blurred", glare: "shiny or over-lit in places", too_dark: "too dark", overexposed: "too bright", low_resolution: "small" };

/** What the page cannot do, with the numbers of the one test. */
export const quickLimits = () => [
  "Phone photos get no opinion on cancer. In a test on 656 photos the computer had never seen, it found only 36% of the skin cancers and gave a false alarm for 18% of the other photos. So every phone photo of skin gets \"Cannot tell\".",
  "In that test it found 27% of the cancers on dark skin and 43% on light skin.",
  "Dermatoscope pictures: in a test it found 89% of the skin cancers, and 82% of the melanomas. It also warned about 37% of the other lesions, so a warning is often a false alarm.",
  "It misses cancers. \"Cannot tell\" can be the answer for a skin cancer too.",
  "\"Not a skin photo\" was wrong for 24% of real phone photos of skin, and 13% of pictures without any skin were not recognised as such.",
  "It looks at one photo only. It does not know the person, the history or whether the spot has changed.",
];

/** What the page shows for one answer. An answer it does not know becomes "cannot tell". */
export function quickAnswer(result, kind) {
  const key = ANSWERS[result?.answer] ? result.answer : "cannot_tell";
  const text = key === "cannot_tell" && result?.reason === "not_shown" ? `${NOT_SHOWN[kind]} ${CANNOT}` : REASONS[result?.reason] || CANNOT;
  const flags = key === "not_skin" ? [] : (result?.quality_flags || []).map((f) => FLAGS[f]).filter(Boolean);
  return { key, title: ANSWERS[key], text, quality: flags.length ? `The photo may be ${flags.join(", ")}. A better photo can change the answer.` : "" };
}
