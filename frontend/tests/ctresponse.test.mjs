import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import * as ct from "../src/utils/ctresponse.js";

const read = (p) => readFileSync(new URL(p, import.meta.url), "utf8");
const r = (ratio, label, more = {}) => ({ ratio, label, before_mm3: 1000, after_mm3: 1000 * ratio, new: 0, not_assessable: 0, ...more });

test("the limits in the text are the ones the backend uses", () => {
  const code = read("../../backend/app/services/ct_response.py");
  const [, low, high] = code.match(/SHRINKING, GROWING = ([\d.]+), ([\d.]+)/);
  assert.deepEqual([Number(low), Number(high)], [ct.CT_RULES.shrinking, ct.CT_RULES.growing]);
  assert.ok(ct.CT_RULE_TEXT.includes("at least 30% smaller") && ct.CT_RULE_TEXT.includes("at least 30% larger"));
});

test("the answer never contradicts the label", () => {
  assert.deepEqual(ct.ctAnswer(r(0.65, "shrinking")), { title: "Shrinking", text: "The total tumour volume is 35% smaller than at baseline." });
  assert.match(ct.ctAnswer(r(0.7001, "stable")).text, /just under 30% smaller/);
  assert.match(ct.ctAnswer(r(1.2999, "stable")).text, /just under 30% larger/);
  assert.match(ct.ctAnswer(r(1.3, "growing")).text, / 30% larger/);
  assert.match(ct.ctAnswer(r(1.001, "stable")).text, /less than 1% larger/);
  assert.match(ct.ctAnswer(r(1, "stable")).text, /unchanged/);
  assert.match(ct.ctAnswer(r(25, "growing")).text, /25 times as large/);
  assert.match(ct.ctAnswer(r(0, "shrinking")).text, /No outlined tumour is left.*does not mean that the patient is cured/);
  assert.equal(ct.ctAnswer(r(null, null)).title, "No label");
});

test("new and not comparable lesions always give a warning", () => {
  assert.deepEqual(ct.ctWarnings(r(0.5, "shrinking")), []);
  const w = ct.ctWarnings(r(0.5, "shrinking", { new: 1, not_assessable: 2 }));
  assert.match(w[0], /^1 lesion new.*progressing, even if the total volume falls/);
  assert.match(w[1], /^2 lesions left out of both totals/);
});

test("a small tumour never reads as zero", () => {
  assert.deepEqual([0, 4, 40, 12345, 250000].map(ct.formatMl), ["0 ml", "under 0.01 ml", "0.04 ml", "12.3 ml", "250 ml"]);
});

test("the page says what it is not, and shows licence and citation", () => {
  const text = ct.CT_LIMITS.join(" ");
  for (const s of ["outlines drawn by radiologists", "does not predict response", "not skin imaging", "not an AI model"]) assert.ok(text.includes(s), s);
  const rules = read("../../docs/CT_RESPONSE_RULES.md");
  for (const s of ["10.57754/FDAT.75kj1-64747", "10.1038/s41597-026-07466-y", "CC BY-NC 4.0"]) {
    assert.ok(rules.includes(s) && Object.values(ct.CT_SOURCE).join(" ").includes(s), s);
  }
  assert.ok(!/future work/i.test(read("../src/pages/clinical/LesionTimeline.jsx")));
});
