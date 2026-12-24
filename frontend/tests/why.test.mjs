// npm test (Node's own test runner, no package needed)
import assert from "node:assert/strict";
import test from "node:test";
import { explainScore } from "../src/utils/why.js";

const v2 = { name: "m", version: "v2", is_mock: false };
const v3 = { ...v2, version: "v3" };
const effect = (kind, key, score_without, category_without, visit_date) => ({ kind, key, score_without, category_without, visit_date });
const result = (o) => ({ model: v2, risk_score: 0.9, risk_category: "specialist_referral", ...o });

test("names the visit and the changes that moved the score most, largest first", () => {
  const w = explainScore(result({ score_effects: [
    effect("visit", "a", 0.8, "specialist_referral", "2026-01-10"), effect("visit", "b", 0.3, "shortened_interval", "2026-07-10"),
    effect("change", "colour", 0.95, "specialist_referral"), effect("change", "size", 0.1, "routine_monitoring"),
    effect("change", "dark", 0.7, "specialist_referral"), effect("change", "border", 0.89, "specialist_referral"),
    effect("change", "texture", 0.901, "specialist_referral")] }));
  assert.match(w.visit, /^The visit of 10 Jul 2026 raised the score most\. Without it, the score would be 0\.30 instead of 0\.90\. By the cut-offs alone, that would be: shortened follow-up interval\.$/);
  assert.equal(w.changes.length, 3);
  assert.match(w.changes[0], /^The lesion's size: the change raised the score\. Had it stayed as in the first visit, the score would be 0\.10 instead of 0\.90\. .*routine monitoring\.$/);
  assert.match(w.changes[1], /^Its dark areas: .*raised.* 0\.70 instead of 0\.90\.$/);
  assert.match(w.changes[2], /^Its colours: the change lowered the score\./);
  assert.equal(w.rows.length, 7); // the full table keeps every rerun, also the ones that moved nothing
});

test("an effect too small to show is not claimed", () => {
  const w = explainScore(result({ score_effects: [effect("change", "size", 0.9004, "specialist_referral"), effect("visit", "a", 0.8996, "specialist_referral", "2026-01-10")] }));
  assert.deepEqual(w.changes, []);
  assert.equal(w.visit, "Leaving out any one visit does not move the score.");
});

test("two visits: says that a visit's effect cannot be worked out", () => {
  assert.match(explainScore(result({ score_effects: [effect("change", "size", 0.1, "routine_monitoring")] })).visit, /^With only two visits/);
});

test("v3 uses four decimals and says that the number of visits counts", () => {
  const w = explainScore({ model: v3, risk_score: 0.0106, risk_category: "shortened_interval", score_effects: [
    effect("typical", "schedule", 0.030187, "specialist_referral"), effect("typical", "alignment", 0.010585, "shortened_interval")] });
  assert.deepEqual(w.other, ["The number and spacing of the visits lowered the score. With the usual 3 visits over 12 months, the score would be 0.0302 instead of 0.0106. By the cut-offs alone, that would be: specialist referral recommended."]);
  assert.equal(w.countsVisits, true);
});

test("nothing is explained without a score or without reruns", () => {
  assert.equal(explainScore(result({ score_effects: [] })), null);
  assert.equal(explainScore({ model: v2, risk_score: null, score_effects: [effect("change", "size", 0.1, "routine_monitoring")] }), null);
});
