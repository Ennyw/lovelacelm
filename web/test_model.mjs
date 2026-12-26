import fs from "node:fs";
import { makeModel } from "./src/model.js";
const m = makeModel(JSON.parse(fs.readFileSync("src/quant.json", "utf8")));
const cases = JSON.parse(fs.readFileSync("golden.json", "utf8"));
let bad = 0;
for (const [i, c] of cases.entries()) {
  const got = m.offchain(c.req);
  if (JSON.stringify(got) !== JSON.stringify(c.out)) { if (bad++ < 3) console.log("mismatch at", i, JSON.stringify(got).slice(0, 200), "\n vs", JSON.stringify(c.out).slice(0, 200)); }
}
console.log(`${cases.length - bad} of ${cases.length} steps match exactly`);
if (bad || !cases.length) process.exit(1);
