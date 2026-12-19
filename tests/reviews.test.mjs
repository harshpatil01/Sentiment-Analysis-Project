import test from "node:test";
import assert from "node:assert/strict";
import { analyse, batch, summary, csv, sample } from "../docs/reviews.mjs";
test("signals and simple negation", () => {
  assert.equal(analyse("not good").label, "Negative");
  assert.equal(analyse("wasn’t bad").label, "Positive");
  assert.equal(analyse("great but late").label, "Mixed");
  assert.equal(analyse("ordered again").label, "Unclear");
});
test("manual corrections change export without raw text", () => {
  const rows = batch("confidential text\nexcellent");
  rows[0].override = "Mixed";
  assert.equal(csv(rows).split("\r\n")[1], "All reviews,2,0,1,0,1,1");
  assert.ok(!csv(rows).includes("confidential"));
});
test("topics overlap while totals reconcile", () => {
  const [all, pack, delivery] = summary(batch("box arrived late"));
  assert.deepEqual([all[1], pack[1], delivery[1]], [1, 1, 1]);
  const total = summary(batch(sample.join("\n")))[0];
  assert.equal(
    total.slice(2, 6).reduce((a, b) => a + b),
    sample.length,
  );
});
test("rejects empty and oversized batches", () => {
  for (const s of [" ", "ok\n".repeat(501), "x".repeat(200001)])
    assert.throws(() => batch(s));
});
