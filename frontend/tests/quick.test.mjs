import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { ANSWERS, quickAnswer, quickLimits } from "../src/utils/quick.js";

const FORBIDDEN = /\b(safe|normal|benign|no cancer|cancer[- ]free|healthy|all clear|harmless)\b/i;

test("only the four allowed answers, word for word", () => {
  assert.deepEqual(Object.values(ANSWERS), ["See a dermatologist soon", "Looks like another skin problem - not assessed for cancer",
    "Cannot tell - please see a doctor", "Not a skin photo"]);
});

test("no answer ever says safe, normal or no cancer", () => {
  for (const answer of [...Object.keys(ANSWERS), "something new", undefined])
    for (const reason of ["above", "below", "other", "not_skin", "not_dermoscopy", "not_shown", "too_small", "unreadable", undefined])
      for (const kind of ["phone", "dermoscopy"]) {
        const a = quickAnswer({ answer, reason, quality_flags: ["blur", "unknown"] }, kind);
        assert.ok(Object.values(ANSWERS).includes(a.title));
        assert.doesNotMatch(`${a.title} ${a.text} ${a.quality}`, FORBIDDEN);
      }
});

test("anything unknown becomes cannot tell", () => {
  assert.equal(quickAnswer({ answer: "benign" }, "phone").title, ANSWERS.cannot_tell);
  assert.equal(quickAnswer(null, "phone").title, ANSWERS.cannot_tell);
});

test("the numbers on the page are those of the one test", () => {
  const file = new URL("../../results/quickcheck_2026-12-25/results.json", import.meta.url);
  assert.ok(existsSync(file));
  const r = JSON.parse(readFileSync(file, "utf8"));
  const text = quickLimits().join(" ");
  const pct = (x) => `${Math.round(100 * x.share)}%`;
  const d = r.dermoscopy_milk10k_test, p = r.phone_ddi, other = r.not_skin_coco["chosen as phone photo"].refused;
  for (const words of [`found only ${pct(p.All.cancers_caught)} of the skin cancers`, `false alarm for ${pct(p.All.false_alarms)} of the other photos`,
    `${pct(p["Skin tone V-VI"].cancers_caught)} of the cancers on dark skin and ${pct(p["Skin tone I-II"].cancers_caught)} on light skin`,
    `found ${pct(d.cancers_caught)} of the skin cancers, and ${pct(d.by_diagnosis.melanoma)} of the melanomas`, `about ${pct(d.false_alarms)} of the other lesions`,
    `wrong for ${pct(p.All.wrongly_not_skin)} of real phone photos of skin, and ${pct({ share: 1 - other.share })} of pictures`])
    assert.ok(text.includes(words), words);
  assert.ok(quickAnswer({ answer: "not_skin", reason: "not_skin" }, "phone").text.includes(`${pct(p.All.wrongly_not_skin)} of real phone photos of skin`));
  assert.equal(r.shown.phone, false); // the first sentence above holds only while this is false
});
