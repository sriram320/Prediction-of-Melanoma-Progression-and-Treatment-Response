import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import test from "node:test";
import { TBP_LIMITS, tbpEffects } from "../src/utils/tbp.js";

test("lists the real reruns, largest first, and says when nothing moved", () => {
  const e = tbpEffects({ score: 0.42, effects: [{ key: "age", score_without: 0.4201 }, { key: "size", score_without: 0.1 }, { key: "colour", score_without: 0.5 }] });
  assert.deepEqual(e.map((x) => [x.key, x.moved]), [["size", true], ["colour", true], ["age", false]]);
  assert.equal(e[0].text, "Its size raised the score: with the middle value of the training lesions it would be 0.100 instead of 0.420.");
  assert.match(e[1].text, /^Its colour lowered the score/);
  assert.deepEqual(tbpEffects({ score: null, effects: [] }), []);
});

test("the limits on the page are the numbers of the held-out test", () => {
  const file = new URL("../../results/wp3_2026-12-24/heldout_results.json", import.meta.url);
  if (!existsSync(file)) return;
  const r = JSON.parse(readFileSync(file, "utf8"));
  const caught = Math.round(r.metrics.sensitivity.value * r.held_out.malignant);
  const alarms = (1 - r.metrics.specificity.value) * r.held_out.benign;
  const text = TBP_LIMITS.join(" ");
  assert.ok(text.includes(`flagged ${Math.round(100 * (1 - r.metrics.specificity.value))}% of the benign lesions`));
  assert.ok(text.includes(`${r.held_out.malignant - caught} of the ${r.held_out.malignant} malignant`));
  assert.ok(text.includes(`${Math.round(100 * (1 - r.by_site["head/neck"].specificity))}% of the benign`));
  assert.equal(Math.round((alarms + caught) / caught / 10) * 10, 280);
});
