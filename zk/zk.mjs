// LovelaceZK Preprod driver: the model writes, a Groth16 proof per 14 words, the contract checks each one.
//   node zk.mjs status | publish | deploy | start "<prompt>" | step [n] | read | emulate "<prompt>"
// Testnet only. Never sends real ADA: refuses anything but an addr_test wallet.
import fs from "node:fs"; import path from "node:path"; import { execFileSync } from "node:child_process"; import { fileURLToPath, pathToFileURL } from "node:url";
import * as snarkjs from "snarkjs";
const HERE = path.dirname(fileURLToPath(import.meta.url));
const LUCID = process.env.LUCID || "lucid"; const WALLET = process.env.WALLET || path.join(HERE, "wallet.secret.json"); const PY = process.env.PY || "python";
const WORK = process.env.WORK || path.join(HERE, "work"); const KEY = process.env.ZKEY || path.join(WORK, "final.zkey");
const { Lucid, Koios, Data, Constr, applyDoubleCborEncoding, validatorToAddress, validatorToScriptHash, fromText, toUnit, Emulator, generateEmulatorAccount } = await import(LUCID === "lucid" ? "@lucid-evolution/lucid" : pathToFileURL(LUCID).href);
const NET = "Preprod", KOIOS = "https://preprod.koios.rest/api/v1", SCAN = "https://preprod.cardanoscan.io/transaction/", LABEL = 1764n;
const EMULATED = !!process.env.EMU || process.argv[2] === "emulate";
const DEP = path.join(HERE, EMULATED ? "deployment.emu.json" : "deployment.json"); const dep = fs.existsSync(DEP) ? JSON.parse(fs.readFileSync(DEP)) : {}; const save = () => fs.writeFileSync(DEP, JSON.stringify(dep, null, 1));
const bp = JSON.parse(fs.readFileSync(path.join(HERE, "aiken", "plutus.json")));
const script = { type: "PlutusV3", script: applyDoubleCborEncoding(bp.validators.find((v) => v.title === "story.story.spend").compiledCode) };
const policy = validatorToScriptHash(script), home = validatorToAddress(NET, script), unit = toUnit(policy, fromText("story"));
const py = (...a) => execFileSync(PY, a, { cwd: HERE, env: { ...process.env, CUDA_VISIBLE_DEVICES: "" }, maxBuffer: 1 << 26 }).toString().trim();
const hexT = (ts) => Buffer.concat(ts.map((t) => { const b = Buffer.alloc(2); b.writeUInt16LE(t); return b; })).toString("hex");
const unT = (h) => { const b = Buffer.from(h, "hex"), o = []; for (let i = 0; i < b.length; i += 2) o.push(b.readUInt16LE(i)); return o; };
const V = JSON.parse(fs.readFileSync(path.join(HERE, "vocab.json"))); const words = (ts) => ts.slice(1).map((t) => V.pieces[t]).join("");
const storyD = (s) => Data.to(new Constr(0, [hexT(s.text), BigInt(s.read), BigInt(s.memory)]));
const readStory = (cbor) => { const d = Data.from(cbor); return { text: unT(d.fields[0]), read: Number(d.fields[1]), memory: BigInt(d.fields[2]) }; };

// EMU=1, or the `emulate` command: everything runs on Lucid's local emulated chain instead (no network, nothing spent)
let EMU = null;
if (EMULATED) { const acct = generateEmulatorAccount({ lovelace: 20_000_000_000n }); const emulator = new Emulator([acct]); EMU = { emulator, acct, lucid: await Lucid(emulator, "Custom") }; }
async function connect() {
  if (EMU) { EMU.lucid.selectWallet.fromSeed(EMU.acct.seedPhrase); return EMU.lucid; }
  const lucid = await Lucid(new Koios(KOIOS), NET);
  lucid.selectWallet.fromSeed(JSON.parse(fs.readFileSync(WALLET, "utf8")).seed);
  if (!(await lucid.wallet().address()).startsWith("addr_test")) throw new Error("refusing: not a testnet wallet");
  return lucid;
}
async function confirmed(hash) {
  if (EMU) { EMU.emulator.awaitBlock(1); return; }
  for (let i = 0; i < 180; i++) {
    await new Promise((r) => setTimeout(r, 5000));
    try { const r = await fetch(`${KOIOS}/tx_status`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ _tx_hashes: [hash] }) }); const [s] = await r.json(); if (s?.num_confirmations >= 1) { await new Promise((r) => setTimeout(r, 8000)); return; } } catch {}
  }
  throw new Error("not confirmed after 15 minutes: " + hash);
}
async function send(tx, label, wait = true) {
  tx = await tx;
  const s = await tx.sign.withWallet().complete(); const h = await s.submit();
  console.log(`  ${label}: ${EMU ? "(emulated) " : SCAN}${h} (${s.toCBOR().length / 2} bytes, fee ${Number(s.toTransaction().body().fee()) / 1e6} ADA)`);
  if (wait) await confirmed(h); return h;
}
// the parked contract; Lucid's Koios provider can leave out its script, so fill it in (same hash, checked)
async function refUtxo(lucid) {
  const u = (await lucid.utxosByOutRef([{ txHash: dep.refTx, outputIndex: 0 }]))[0];
  if (!u.scriptRef) u.scriptRef = script; else if (validatorToScriptHash(u.scriptRef) !== policy) throw new Error("reference script is not this contract");
  return u;
}
const storyUtxo = async (lucid) => (await lucid.utxosAtWithUnit(home, unit)).find((u) => u.txHash === dep.storyTx) ?? (() => { throw new Error("story not found"); })();

const cmd = process.argv[2];
async function run(cmd, args) { process.argv = [0, 0, cmd, ...args]; await main(cmd); }
async function main(cmd) {
if (cmd === "emulate") { const prompt = process.argv[3]; for (const k of Object.keys(dep)) delete dep[k]; dep.weights = []; await run("publish", []); await run("deploy", []); await run("start", [prompt]); await run("step", ["2"]); await run("read", []); return; }
if (cmd === "status") {
  const lucid = await connect(); const u = await lucid.wallet().getUtxos();
  console.log("wallet", (await lucid.wallet().address()).slice(0, 24) + "...", Number(u.reduce((a, x) => a + x.assets.lovelace, 0n)) / 1e6, "tADA");
  console.log("contract", home, "\nweights published:", (dep.weights || []).length, "story:", dep.storyTx || "none");
} else if (cmd === "publish") {
  // the weights, once, as metadata: 83 transactions chained without waiting for each, confirmed every 10
  const W = JSON.parse(fs.readFileSync(path.join(WORK, "weights.json"))); if (EMU) W.chunks = W.chunks.slice(0, 15); dep.weights ||= []; dep.root = W.root; const lucid = await connect();
  if (dep.weights.length && dep.root !== W.root) throw new Error("different weights already published");
  // 12 coins of 40 ADA, then 12 independent weight transactions per round, one coin each, so none waits on another
  const me = await lucid.wallet().address(), item = (i) => { const b = Buffer.from(W.chunks[i], "hex"), out = []; for (let j = 0; j < b.length; j += 64) out.push(new Uint8Array(b.subarray(j, j + 64))); return [i, W.chunks.length, ...out]; };
  // which chunks are already on chain? read the wallet's transactions and their metadata, so a stopped run resumes exactly
  async function onChain() {
    if (EMU) return dep.weights.length;
    const post = async (ep, body) => (await fetch(`${KOIOS}/${ep}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) })).json();
    const txs = (await post("address_txs", { _addresses: [me] })).map((t) => t.tx_hash), found = new Array(W.chunks.length);
    for (let k = 0; k < txs.length; k += 50) for (const m of await post("tx_metadata", { _tx_hashes: txs.slice(k, k + 50) })) {
      const d = m.metadata?.[String(LABEL)]; if (Array.isArray(d) && d[1] === W.chunks.length && Buffer.from(d.slice(2).map((x) => x.replace(/^0x/, "")).join(""), "hex").toString("hex") === W.chunks[d[0]]) found[d[0]] = m.tx_hash; }
    dep.weights = Array.from(found, (h) => h ?? null); save();
  }
  const missing = () => EMU ? [...Array(W.chunks.length).keys()].slice(dep.weights.length) : [...Array(W.chunks.length).keys()].filter((k) => !dep.weights[k]);
  await onChain(); console.log("  already on chain:", W.chunks.length - missing().length);
  while (missing().length) {
    lucid.overrideUTxOs(undefined); const isCoin = (u) => u.assets.lovelace === 40_000_000n && Object.keys(u.assets).length === 1;
    if (!(await lucid.utxosAt(me)).some(isCoin)) { let tx = lucid.newTx(); for (let k = 0; k < 12; k++) tx = tx.pay.ToAddress(me, { lovelace: 40_000_000n }); await send(tx.complete(), "split into 12 coins"); }
    const coins = (await lucid.utxosAt(me)).filter(isCoin);
    const round = [], todo = missing();
    for (const c of coins.slice(0, 12)) { const i = todo.shift(); if (i === undefined) break; lucid.overrideUTxOs([c]);
      const s = await (await lucid.newTx().collectFrom([c]).attachMetadata(LABEL, item(i)).complete({ changeAddress: me })).sign.withWallet().complete();
      round.push([i, s]); }
    lucid.overrideUTxOs(undefined);
    const hs = await Promise.all(round.map(async ([k, s]) => { const h = await s.submit(); console.log(`  weights ${k + 1}/${W.chunks.length}: ${h} (${s.toCBOR().length / 2} bytes)`); return h; }));
    if (EMU) { for (const h of hs) await confirmed(h); dep.weights.push(...hs); save(); }
    else for (let t = 0; ; t++) { await new Promise((r) => setTimeout(r, 10000)); await onChain(); if (round.every(([k]) => dep.weights[k])) break; if (t > 60) throw new Error("round not on chain after 10 minutes"); }
    if (!round.length) throw new Error("no 40 ADA coins left");
  }
  console.log("published; root", W.root);
} else if (cmd === "deploy") {
  // the contract as a reference script, parked at its own address with no datum: nobody can ever spend it
  const lucid = await connect();
  dep.refTx = await send(lucid.newTx().pay.ToAddressWithData(home, undefined, { lovelace: 15_000_000n }, script).complete(), "contract"); dep.policy = policy; dep.home = home; save();
} else if (cmd === "start") {
  const lucid = await connect(); const tk = py("-c", `import json,sys; from tokenizers import Tokenizer; V=json.load(open('vocab.json')); print(json.dumps([V['eos']]+[V['new'][i] for i in Tokenizer.from_file('tokenizer.json').encode(sys.argv[1]).ids]))`, process.argv[3]);
  const s = { text: JSON.parse(tk), read: 0, memory: BigInt(py("chain.py", "genesis")) }; const ref = await refUtxo(lucid);
  dep.storyTx = await send(lucid.newTx().pay.ToContract(home, { kind: "inline", value: storyD(s) }, { lovelace: 3_000_000n, [unit]: 1n })
    .mintAssets({ [unit]: 1n }, Data.to(0n)).readFrom([ref]).complete(), "start story"); dep.storyStart = dep.storyTx; dep.steps = []; save(); console.log("  prompt:", words(s.text));
} else if (cmd === "step") {
  const lucid = await connect(); const ref = await refUtxo(lucid);
  for (let n = 0; n < Number(process.argv[3] || 1); n++) {
    const u = await storyUtxo(lucid), s = readStory(u.datum); let t = Date.now();
    fs.writeFileSync(path.join(WORK, "in.json"), JSON.stringify({ text: s.text, read: s.read, tx: u.txHash }));
    const w = JSON.parse(py("chain.py", "wit", path.join(WORK, "in.json"), path.join(WORK, "step.wtns"))); const tw = (Date.now() - t) / 1000; t = Date.now();
    const { proof, publicSignals } = await snarkjs.groth16.prove(KEY, path.join(WORK, "step.wtns")); const tp = (Date.now() - t) / 1000;
    if (String(BigInt(publicSignals[3])) !== String(s.memory)) throw new Error("memory does not match the chain");
    fs.writeFileSync(path.join(WORK, "proof.json"), JSON.stringify(proof)); const p = JSON.parse(py("chain.py", "hex", path.join(WORK, "proof.json")));
    const next = { text: w.next_text, read: s.read + 14, memory: BigInt(publicSignals[4]) };
    const red = Data.to(new Constr(0, [0n, hexT(w.chunk), new Constr(0, [p.a, p.b, p.c])]));
    const lov = 4310n * BigInt(200 + next.text.length * 2) + 1_200_000n; const keep = u.assets.lovelace > lov ? u.assets.lovelace : lov;
    const tx = await lucid.newTx().collectFrom([u], red).pay.ToContract(home, { kind: "inline", value: storyD(next) }, { lovelace: keep, [unit]: 1n }).readFrom([ref]).complete();
    console.log(`step ${dep.steps.length + 1}: witness ${tw.toFixed(1)}s, proof ${tp.toFixed(1)}s`);
    dep.storyTx = await send(tx, "14 words"); dep.steps.push(dep.storyTx); save(); console.log("  " + words(next.text).replace(/\n/g, " / "));
  }
} else if (cmd === "read") {
  const lucid = await connect(); const s = readStory((await storyUtxo(lucid)).datum); console.log(words(s.text), `\n(${s.text.length - 1} tokens, model has read ${s.read})`);
}
}
await main(cmd); process.exit(0);
