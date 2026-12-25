import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { DIFFERENCE_TEXT, DIFFERENCE_TITLE, markedShare, NO_DIFFERENCE_MAP } from "../src/utils/difference.js";

test("the page and the PDF use the same words", () => {
  const pdf = readFileSync(new URL("../../backend/app/services/report_pdf.py", import.meta.url), "utf-8").replace(/"\s*\r?\n\s*"/g, "");
  for (const s of [DIFFERENCE_TITLE, DIFFERENCE_TEXT, ...Object.values(NO_DIFFERENCE_MAP), markedShare(0)]) assert.ok(pdf.includes(s), s);
});

test("says image change, not proof of cancer, and never that a lesion is safe", () => {
  assert.match(DIFFERENCE_TITLE, /image change, not proof of cancer/);
  assert.match(markedShare(0), /does not mean that the lesion is harmless/);
  assert.equal(markedShare(0.004), "Less than 1% of the compared area is marked.");
  assert.equal(markedShare(0.236), "About 24% of the compared area is marked.");
});
