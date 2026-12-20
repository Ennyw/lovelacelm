// Runs the page's own chain code with the local TEST wallet: lists stories, optionally starts one, writes N pieces.
//   node test_chain.mjs list | start "juliet:" | write 2
import fs from "node:fs";
import { makeModel } from "./src/model.js";
import { makeChain } from "./src/chain.js";
const cfg = JSON.parse(fs.readFileSync("src/config.json", "utf8"));
const model = makeModel(JSON.parse(fs.readFileSync("src/quant.json", "utf8")));
const chain = await makeChain({ koiosUrl: process.env.KOIOS_URL || "https://preprod.koios.rest/api/v1", cfg, model });
chain.lucid.selectWallet.fromSeed(JSON.parse(fs.readFileSync("../wordpiece/driver/wallet.secret.json", "utf8")).seed);
const wait = async (h) => { for (let i = 0; i < 150 && !(await chain.confirmed(h)); i++) await new Promise((r) => setTimeout(r, 3000)); };
const [cmd, arg] = process.argv.slice(2);
const show = async () => (await chain.stories()).slice(0, 4).forEach((s) => console.log(` ${s.finished ? "done" : "LIVE"} pos ${s.b.pos} ${JSON.stringify(s.text)}`));
if (cmd === "start") { const h = await chain.startStory(arg); console.log("start", h); await wait(h); }
if (cmd === "write") for (let i = 0; i < +(arg || 1); i++) {
  let live; for (let k = 0; k < 60; k++) { live = (await chain.stories()).find((s) => !s.finished); if (live && live.utxo.txHash !== globalThis.last) break; await new Promise((r) => setTimeout(r, 2000)); }
  const t0 = Date.now(); const r = await chain.writeNext(live); globalThis.last = r.hash;
  console.log(`wrote ${JSON.stringify(r.piece)} -> ${JSON.stringify(r.text)}  ${r.hash}`); await wait(r.hash); console.log(`  confirmed in ${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
await show();
