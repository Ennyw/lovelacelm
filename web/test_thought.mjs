// The "Open its head" section must show the model that's on the chain, not a lookalike.
import assert from "node:assert/strict";
import fs from "node:fs";
import { makeModel } from "./src/model.js";
import { makeEncoder } from "./src/bpe.js";
import { makeThought } from "./src/thought.js";
const Q = JSON.parse(fs.readFileSync("src/quant.json", "utf8"));
const model = makeModel(Q), encode = makeEncoder(Q.merges, Q.chars);

// every recorded reference step: writing with the transaction id as the seed gives the word the reference wrote
const cases = JSON.parse(fs.readFileSync("golden.json", "utf8"));
let stories = 0, words = 0, mind = null;
for (const { req, out } of cases) {
  if (req.pos === 0) { mind = makeThought(model); mind.start([req.tok]); stories++; }
  if (!mind || mind.steps.length !== req.pos + 1) continue;
  if (req.pos + 1 >= model.CTX) continue;
  if (req.pos + 1 < req.prompt.length) { mind.detour(req.pos, req.prompt[req.pos + 1]); continue; }
  mind.write(parseInt(req.txid.slice(0, 8), 16));
  assert.equal(mind.steps.at(-1).tok, out.tok); words++;
}
assert.ok(stories && words, "no reference stories to compare with");

const ids = encode("romeo:"), t = makeThought(model);
assert.equal(ids.map((i) => Q.chars[i]).join(""), "romeo:");
assert.ok(encode("Ω").includes(-1));
t.start(ids);
for (let k = 0; !t.full; k++) t.write(k * 7919);
assert.equal(t.steps.length, model.CTX);
for (const [i, s] of t.steps.entries()) {
  assert.ok(Math.abs(s.odds.reduce((a, o) => a + o.p, 0) - 1) < 1e-9);
  for (const look of s.looks) { assert.equal(look.length, i + 1); assert.ok(Math.abs(look.reduce((a, b) => a + b, 0) - 1) < 1e-9); }
}
// a detour keeps what came before and drops what came after
const before = t.steps.slice(0, 6).map((s) => s.tok), other = t.steps[5].odds.find((o) => o.tok !== t.steps[6].tok).tok;
t.detour(5, other);
assert.deepEqual(t.steps.map((s) => s.tok), [...before, other]);
console.log(`${words} words across ${stories} reference stories match; detours and odds hold`);
