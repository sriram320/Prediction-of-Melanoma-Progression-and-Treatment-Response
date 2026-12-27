// The 3D body scan page: fixed sentences and the numbers of the model's held-out test (results/wp3_2026-12-24/heldout_results.md).
export const TBP_TITLE = "3D body scan lesion";
export const TBP_NOTICE = "RESEARCH PROTOTYPE — NOT FOR CLINICAL USE";
export const TBP_LIMITS = [
  "Many false alarms: in its test it flagged 22% of the benign lesions. About 1 in 280 flagged lesions was malignant.",
  "It misses some: 9 of the 79 malignant lesions in the test were not flagged. No flag does not mean a lesion is safe.",
  "Weaker on the head and neck: there it flagged 57% of the benign lesions and told malignant from benign less well.",
  "The score is not a chance of cancer. It only orders lesions: higher means more like the malignant ones in the training data.",
  "This is another model for another kind of data. Do not compare its score with the risk score of a photo analysis.",
];
const GROUPS = {
  size: "Its size",
  shape: "Its shape and border",
  colour: "Its colour",
  contrast: "Its contrast with the skin around it",
  uneven_colour: "How uneven its colour is",
  skin: "The skin around it",
  place: "Its place on the body",
  age: "The person's age",
  sex: "The person's sex",
  light: "The lighting of the scan",
};
export const formatTbp = (v) => v.toFixed(3);

/** What moved the score, largest first. Each entry is a real rerun with one group at the middle value of the training lesions. */
export function tbpEffects(lesion) {
  if (lesion.score == null) return [];
  const now = formatTbp(lesion.score);
  return lesion.effects.map((e) => ({
    key: e.key, label: GROUPS[e.key], shown: formatTbp(e.score_without), moved: formatTbp(e.score_without) !== now,
    size: Math.abs(lesion.score - e.score_without),
    text: `${GROUPS[e.key]} ${lesion.score > e.score_without ? "raised" : "lowered"} the score: with the middle value of the training lesions it would be ${formatTbp(e.score_without)} instead of ${now}.`,
  })).sort((a, b) => b.size - a.size);
}
