// LovelaceLM testnet driver (Cardano Preprod; free Koios public API, no key).
//
//   node lovelace.mjs wallet            create a local TEST wallet (prints the address to fund from the faucet)
//   node lovelace.mjs status            balance + deployment + current generation
//   node lovelace.mjs deploy            weight tokens, weight datums, reference scripts, cop UTxO
//   node lovelace.mjs start "romeo: "   mint a generation token with an empty-memory genesis state
//   node lovelace.mjs step [n]          run n model steps on-chain (default 1)
//   node lovelace.mjs dryrun "romeo: "  build + evaluate the txs locally without submitting (needs a deployment)
//   node lovelace.mjs read <tx>         print the story in any step transaction (no wallet needed)
//   node lovelace.mjs verify <tx>       the same, then re-run the model over every step back to the start
//   node lovelace.mjs emulate "romeo: " 8   a full run on a local emulated chain
//   node lovelace.mjs cheat             every known attack on that chain; fails if a contract accepts one
//
// Testnet only: this script refuses to run against mainnet.
import fs from "node:fs";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import {
  Lucid, Koios, Data, Constr, applyParamsToScript, applyDoubleCborEncoding,
  validatorToAddress, validatorToScriptHash, mintingPolicyToId, generateSeedPhrase,
  fromText, toUnit, Emulator, generateEmulatorAccount, PROTOCOL_PARAMETERS_DEFAULT,
  getAddressDetails, coreToOutRef, coreToTxOutput,
} from "@lucid-evolution/lucid";
import { runCheats } from "../../driver/cheats.mjs";
import { datumJson, koios, storyIn, verifyStory } from "../../driver/story.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const NETWORK = "Preprod";
const KOIOS = "https://preprod.koios.rest/api/v1";
const EXPLORER = "https://preprod.cardanoscan.io/transaction/";
const PY = process.env.LOVELACE_PY || "python";
const WALLET = path.join(HERE, "wallet.secret.json");
let DEPLOY = path.join(HERE, "deployment.json");
let FAST = false; // set by `step`: shorter polling; the step loop waits for the new state itself
let EMU = null; // set by `emulate`: local emulated chain, no network
const ADA = 1_000_000n;
// the emulator's default limit (14M memory) is below mainnet's: use mainnet's real per-transaction limits
const MAINNET_PP = { ...PROTOCOL_PARAMETERS_DEFAULT, maxTxExMem: 16_500_000n, maxTxExSteps: 10_000_000_000n };

const blueprint = JSON.parse(fs.readFileSync(path.join(ROOT, "onchain_ai", "plutus.json"), "utf8"));
const weights = JSON.parse(fs.readFileSync(path.join(ROOT, "model", "weights_data.json"), "utf8"));
const code = (title) => blueprint.validators.find((v) => v.title === title).compiledCode;
const v3 = (cbor) => ({ type: "PlutusV3", script: applyDoubleCborEncoding(cbor) });
const chunks = [...weights.groups.A, ...weights.groups.B];
const pieces = weights.pieces;
const pieceHex = (t) => Buffer.from(pieces[t], "latin1").toString("hex");
// word-piece (BPE) encoding, identical to model/bpe.py
const RANK = new Map(weights.merges.map(([a, b], r) => [a + "\u0000" + b, r]));
function bpe(text) {
  const out = [];
  for (const w of text.match(/ ?[a-z']+| ?[^a-z' \n]+|\n| /g) ?? []) {
    let s = [...w];
    while (s.length > 1) {
      let best = Infinity, bi = -1;
      for (let i = 0; i < s.length - 1; i++) {
        const r = RANK.get(s[i] + "\u0000" + s[i + 1]);
        if (r !== undefined && r < best) { best = r; bi = i; }
      }
      if (bi < 0) break;
      s = [...s.slice(0, bi), s[bi] + s[bi + 1], ...s.slice(bi + 2)];
    }
    for (const p of s) out.push(pieces.indexOf(p));
  }
  return out;
}

function scripts(dep) {
  const vault = v3(code("lovelace_live.vault.spend"));
  const cop = v3(applyParamsToScript(code("lovelace_live.cop.spend"), [dep.wpolicy]));
  const copHash = validatorToScriptHash(cop);
  const brain = v3(applyParamsToScript(code("lovelace_live.brain.spend"), [dep.wpolicy, copHash]));
  const brainHash = validatorToScriptHash(brain);
  return {
    vault, brain, cop, brainHash, copHash,
    vaultAddr: validatorToAddress(NETWORK, vault),
    brainAddr: validatorToAddress(NETWORK, brain),
    copAddr: validatorToAddress(NETWORK, cop),
    brainUnit: toUnit(brainHash, fromText("brain")),
  };
}

async function connect() {
  if (EMU) return EMU.lucid;
  if (!fs.existsSync(WALLET)) throw new Error("no wallet yet: run `node lovelace.mjs wallet` first");
  const lucid = await Lucid(new Koios(KOIOS), NETWORK);
  lucid.selectWallet.fromSeed(JSON.parse(fs.readFileSync(WALLET, "utf8")).seed);
  const addr = await lucid.wallet().address();
  if (!addr.startsWith("addr_test")) throw new Error("refusing: not a testnet address");
  return lucid;
}

const minAda = (datumBytes, scriptBytes = 0) => 4310n * BigInt(datumBytes + scriptBytes + 400) + 1n * ADA;

// the emulator keeps no history, so keep each transaction in the shape Koios would return it
function remember(signed, hash) {
  const body = signed.toTransaction().body(), txs = (EMU.txs ??= new Map());
  const all = (cores, read) => Array.from({ length: cores.len() }, (_, i) => read(cores.get(i)));
  const entry = (tx_hash, tx_index, o) => ({
    tx_hash, tx_index, payment_addr: { cred: getAddressDetails(o.address).paymentCredential.hash },
    asset_list: Object.entries(o.assets).filter(([u]) => u !== "lovelace").map(([u, q]) => ({ policy_id: u.slice(0, 56), asset_name: u.slice(56), quantity: String(q) })),
    inline_datum: o.datum ? { bytes: null, value: datumJson(Data.from(o.datum)) } : null,
  });
  const inputs = all(body.inputs(), coreToOutRef).map((r) => txs.get(r.txHash)?.outputs[r.outputIndex]).filter(Boolean);
  txs.set(hash, { tx_hash: hash, inputs, outputs: all(body.outputs(), coreToTxOutput).map((o, i) => entry(hash, i, o)) });
}

async function submit(lucid, tx, label) {
  const signed = await tx.sign.withWallet().complete();
  const hash = await signed.submit();
  if (process.env.EXU) {
    const j = signed.toTransaction().witness_set().to_json();
    const units = [...j.matchAll(/"mem":\s*"?(\d+)"?,\s*"steps":\s*"?(\d+)"?/g)].map((m) => `${(m[1] / 16.5e6 * 100).toFixed(1)}%mem/${(m[2] / 1e8).toFixed(1)}%cpu`);
    console.log(`  [${label}] redeemers: ${units.join(" + ")}`);
  }
  if (EMU) {
    EMU.emulator.awaitBlock(2);
    remember(signed, hash);
    console.log(`  ${label}: ${hash.slice(0, 16)}... (${signed.toCBOR().length / 2} bytes)`);
    return hash;
  }
  console.log(`  ${label}: ${EXPLORER}${hash}`);
  process.stdout.write("  waiting for confirmation...");
  // Lucid's Koios awaitTx chokes on Koios' tx_info shape; poll tx_status instead
  for (let i = 0; ; i++) {
    if (i > 120) throw new Error("not confirmed after 10 minutes: " + hash);
    await new Promise((r) => setTimeout(r, FAST ? 2000 : 5000));
    try {
      const r = await fetch(`${KOIOS}/tx_status`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ _tx_hashes: [hash] }) });
      const [st] = await r.json();
      if (st?.num_confirmations >= 1) break;
    } catch {}
  }
  console.log(" confirmed");
  if (!FAST) await new Promise((r) => setTimeout(r, 8000)); // let the indexer catch up
  return hash;
}

// ---------- datum encoding ----------
const cacheData = (c) => new Constr(0, [c.k0, c.ks0, c.v0, c.k1, c.ks1, c.v1]);
const emptyCache = { k0: "", ks0: "", v0: "", k1: "", ks1: "", v1: "" };
function brainDatum(b) {
  return Data.to(new Constr(0, [
    cacheData(b.cache), BigInt(b.pos), BigInt(b.tok), b.prompt, b.text, b.ys.map(BigInt), b.cop,
  ]));
}
function readBrain(cbor) {
  const d = Data.from(cbor);
  const [c, pos, tok, prompt, text, ys, cop] = d.fields;
  const [k0, ks0, v0, k1, ks1, v1] = c.fields;
  return { cache: { k0, ks0, v0, k1, ks1, v1 }, pos: Number(pos), tok: Number(tok), prompt, text, ys: ys.map(Number), cop };
}
const hexToText = (h) => Buffer.from(h, "hex").toString("latin1");
const toks = (h) => [...Buffer.from(h, "hex")];

function encodePrompt(p) {
  const ids = bpe(p.toLowerCase());
  if (ids.includes(-1) || !ids.length) throw new Error(`prompt uses characters the model doesn't know: ${JSON.stringify(p)}`);
  if (ids.length > weights.ctx) throw new Error("prompt too long");
  return Buffer.from(ids).toString("hex");
}

// ---------- commands ----------
async function cmdWallet() {
  if (fs.existsSync(WALLET)) {
    console.log("wallet already exists:", WALLET);
  } else {
    fs.writeFileSync(WALLET, JSON.stringify({ note: "TESTNET ONLY. Never send real ADA here.", seed: generateSeedPhrase() }, null, 1));
    console.log("created test wallet:", WALLET);
  }
  const lucid = await connect();
  console.log("address:", await lucid.wallet().address());
  console.log("fund it with test ADA (Preprod) at https://docs.cardano.org/cardano-testnets/tools/faucet");
}

async function cmdStatus() {
  const lucid = await connect();
  const utxos = await lucid.wallet().getUtxos();
  const bal = utxos.reduce((a, u) => a + u.assets.lovelace, 0n);
  console.log("address:", await lucid.wallet().address());
  console.log(`balance: ${Number(bal) / 1e6} tADA in ${utxos.length} UTxOs`);
  if (!fs.existsSync(DEPLOY)) return console.log("not deployed yet");
  const dep = JSON.parse(fs.readFileSync(DEPLOY, "utf8"));
  const s = scripts(dep);
  console.log("brain:", s.brainAddr, "\ncop:  ", s.copAddr, "\nvault:", s.vaultAddr);
  const gens = await lucid.utxosAtWithUnit(s.brainAddr, s.brainUnit);
  for (const g of gens) {
    const b = readBrain(g.datum);
    console.log(`generation at pos ${b.pos}/${weights.ctx}: ${JSON.stringify(hexToText(b.text))}`);
  }
}

async function cmdDeploy() {
  const lucid = await connect();
  if (fs.existsSync(DEPLOY)) throw new Error("already deployed (deployment.json exists)");
  // resumable: progress is saved after every confirmed transaction, and steps already on chain are skipped
  const PARTIAL = DEPLOY.replace(/\.json$/, ".partial.json");
  const save = () => fs.writeFileSync(PARTIAL, JSON.stringify(dep, null, 1));
  let dep, s;
  if (fs.existsSync(PARTIAL)) {
    dep = JSON.parse(fs.readFileSync(PARTIAL, "utf8"));
    s = scripts(dep);
    console.log("resuming deployment; weight policy:", dep.wpolicy);
  } else {
    const [seed] = await lucid.wallet().getUtxos();
    if (!seed) throw new Error("wallet is empty: fund it from the faucet first");
    const wtok = v3(applyParamsToScript(code("lovelace_live.wtokens.mint"), [new Constr(0, [seed.txHash, BigInt(seed.outputIndex)])]));
    dep = { wpolicy: mintingPolicyToId(wtok), seed: `${seed.txHash}#${seed.outputIndex}` };
    s = scripts(dep);
    console.log("weight policy:", dep.wpolicy, "\nbrain:", s.brainHash, "\ncop:  ", s.copHash);

    // 1) one-shot mint of the weight-chunk tokens (to our wallet)
    const mint = Object.fromEntries(chunks.map((c) => [toUnit(dep.wpolicy, fromText(c.name)), 1n]));
    dep.mintTx = await submit(lucid, await lucid.newTx().collectFrom([seed]).mintAssets(mint, Data.void())
      .attach.MintingPolicy(wtok).complete(), "mint weight tokens");
    dep.weights = {};
    save();
  }
  const vaultNow = EMU ? [] : await lucid.utxosAt(s.vaultAddr);

  // 2) each chunk: token + inline datum of weight bytes, locked forever in the vault
  for (const c of chunks) {
    const unit = toUnit(dep.wpolicy, fromText(c.name));
    if (vaultNow.some((u) => (u.assets[unit] ?? 0n) === 1n)) { console.log(`  weights ${c.name}: already on chain`); continue; }
    const datum = Data.to(c.fields.map((f) => f.list ?? f.hex));
    const tx = await lucid.newTx().pay.ToContract(s.vaultAddr, { kind: "inline", value: datum },
      { lovelace: minAda(datum.length / 2), [toUnit(dep.wpolicy, fromText(c.name))]: 1n }).complete();
    dep.weights[c.name] = await submit(lucid, tx, `weights ${c.name} (${datum.length / 2} bytes)`);
    save();
  }

  // 3) reference scripts (also locked in the vault) + the cop UTxO
  for (const [name, scr] of [["brain", s.brain], ["cop", s.cop]]) {
    const hash = name === "brain" ? s.brainHash : s.copHash;
    if (vaultNow.some((u) => u.scriptRef && validatorToScriptHash(u.scriptRef) === hash)) { console.log(`  reference script ${name}: already on chain`); continue; }
    const tx = await lucid.newTx().pay.ToAddressWithData(s.vaultAddr, { kind: "inline", value: Data.void() },
      { lovelace: minAda(0, scr.script.length / 2) }, scr).complete();
    dep[`${name}Ref`] = await submit(lucid, tx, `reference script ${name} (${scr.script.length / 2} bytes)`);
    save();
  }
  dep.copTx = await submit(lucid, await lucid.newTx().pay.ToAddress(s.copAddr, { lovelace: 3n * ADA }).complete(), "cop UTxO");
  fs.writeFileSync(DEPLOY, JSON.stringify(dep, null, 1));
  if (fs.existsSync(PARTIAL)) fs.unlinkSync(PARTIAL);
  console.log("deployed; saved", DEPLOY);
}

async function chainState(lucid, s) {
  const vault = await lucid.utxosAt(s.vaultAddr);
  const has = (u, unit) => (u.assets[unit] ?? 0n) === 1n;
  const dep = JSON.parse(fs.readFileSync(DEPLOY, "utf8"));
  const weightRefs = chunks.map((c) => vault.find((u) => has(u, toUnit(dep.wpolicy, fromText(c.name)))));
  const brainRef = vault.find((u) => u.scriptRef && validatorToScriptHash(u.scriptRef) === s.brainHash);
  const copRef = vault.find((u) => u.scriptRef && validatorToScriptHash(u.scriptRef) === s.copHash);
  if (weightRefs.includes(undefined) || !brainRef || !copRef) throw new Error("deployment UTxOs not found on chain");
  const [copUtxo] = await lucid.utxosAt(s.copAddr);
  return { refs: [brainRef, copRef, ...weightRefs], copUtxo };
}

const genesis = (prompt, s) => genesisOf(encodePrompt(prompt), s.copHash);
function genesisOf(p, cop) {
  const tok = toks(p)[0];
  return { cache: emptyCache, pos: 0, tok, prompt: p, text: pieceHex(tok), ys: [], cop };
}

// txid: the transaction that created the state UTxO being spent; its first 4 bytes seed the sampling
function nextBrain(b, txid) {
  const out = JSON.parse(execFileSync(PY, ["step_offchain.py"], {
    cwd: path.join(ROOT, "model"),
    input: JSON.stringify({ pos: b.pos, tok: b.tok, prompt: toks(b.prompt), cache: b.cache, txid }),
  }).toString());
  return {
    ...b, cache: out.cache, pos: b.pos + 1, tok: out.tok, ys: out.ys,
    text: b.text + pieceHex(out.tok),
  };
}

const startTx = (lucid, s, refs, b) => lucid.newTx()
  .readFrom([refs[0]])
  .mintAssets({ [s.brainUnit]: 1n }, Data.to(0n))
  .pay.ToContract(s.brainAddr, { kind: "inline", value: brainDatum(b) }, { lovelace: 45n * ADA, [s.brainUnit]: 1n })
  .complete();

const stepTx = (lucid, s, refs, copUtxo, utxo, nb) => lucid.newTx()
  .collectFrom([utxo], Data.to(0n))
  .collectFrom([copUtxo], Data.void())
  .readFrom(refs)
  .pay.ToContract(s.brainAddr, { kind: "inline", value: brainDatum(nb) }, { lovelace: utxo.assets.lovelace, [s.brainUnit]: 1n })
  .pay.ToAddress(s.copAddr, { lovelace: copUtxo.assets.lovelace })
  .complete();

async function cmdStart(prompt) {
  const lucid = await connect();
  const s = scripts(JSON.parse(fs.readFileSync(DEPLOY, "utf8")));
  const { refs } = await chainState(lucid, s);
  const b = genesis(prompt, s);
  await submit(lucid, await startTx(lucid, s, refs, b), `start generation ${JSON.stringify(prompt)}`);
}

async function cmdStep(n) {
  const lucid = await connect();
  const s = scripts(JSON.parse(fs.readFileSync(DEPLOY, "utf8")));
  FAST = !EMU;
  // the weights and reference scripts never change: fetch them once
  const { refs } = await chainState(lucid, s);
  let last = null;
  for (let i = 0; i < n; i++) {
    const t0 = Date.now();
    // wait until the indexer shows the state our previous step created
    let utxo;
    for (let k = 0; ; k++) {
      [utxo] = await lucid.utxosAtWithUnit(s.brainAddr, s.brainUnit);
      if (!last || (utxo && utxo.txHash === last)) break;
      if (k > 150) throw new Error("new state not visible after 5 minutes");
      await new Promise((r) => setTimeout(r, 2000));
    }
    if (!utxo) throw new Error("no generation running: use `start` first");
    const [copUtxo] = await lucid.utxosAt(s.copAddr);
    const b = readBrain(utxo.datum);
    if (b.pos >= weights.ctx) return console.log("generation finished:", JSON.stringify(hexToText(b.text)));
    const nb = nextBrain(b, utxo.txHash);
    const tx = await stepTx(lucid, s, refs, copUtxo, utxo, nb);
    last = await submit(lucid, tx, `step ${b.pos} -> ${JSON.stringify(hexToText(nb.text))}`);
    if (FAST) console.log(`  (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
  }
}

// known deployments: brain hash -> which model it is, and the hash of its real checker
function knownDeployment(policy) {
  if (fs.existsSync(DEPLOY)) {
    const s = scripts(JSON.parse(fs.readFileSync(DEPLOY, "utf8")));
    if (s.brainHash === policy) return { model: "wordpiece", name: "this deployment", cop: s.copHash };
  }
  const known = JSON.parse(fs.readFileSync(path.join(ROOT, "../driver", "deployments.json"), "utf8"))[policy];
  if (!known) throw new Error(`a story from contracts this driver doesn't know: ${policy}`);
  if (known.model !== "wordpiece") throw new Error(`this story is from the ${known.name}: use that model's driver`);
  return known;
}

async function cmdRead(hash, verify = false) {
  if (!/^[0-9a-f]{64}$/.test(hash ?? "")) throw new Error("give a transaction hash (64 hex characters)");
  const getTx = EMU ? async (h) => EMU.txs.get(h) : koios(KOIOS);
  const { policy, state } = storyIn(await getTx(hash));
  const known = knownDeployment(policy);
  console.log("story:   ", JSON.stringify(hexToText(state.text)));
  console.log("prompt:  ", JSON.stringify(toks(state.prompt).map((t) => pieces[t]).join("")));
  console.log(`position: ${state.pos} of ${weights.ctx}`);
  console.log(`token:    ${policy}.brain  (${known.name})`);
  if (state.cop !== known.cop) throw new Error("this story brought its own checker, so the chain did not check its words");
  if (!verify) return console.log("Not re-checked. `verify` runs the model over every step.");
  const steps = await verifyStory({ getTx, brainDatum, genesisOf, nextBrain, ctx: weights.ctx }, hash, known.cop);
  console.log(`verified: ${steps.length - 1} steps back to ${steps[0].tx}, every one what the model does`);
}

async function cmdDryrun(prompt) {
  const lucid = await connect();
  const s = scripts(JSON.parse(fs.readFileSync(DEPLOY, "utf8")));
  const { refs } = await chainState(lucid, s);
  const b = genesis(prompt, s);
  const t = await startTx(lucid, s, refs, b);
  console.log("start tx builds + evaluates OK; size", t.toCBOR().length / 2, "bytes");
}

async function cmdEmulate(prompt, n) {
  const acct = generateEmulatorAccount({ lovelace: 20_000n * ADA });
  const emulator = new Emulator([acct], MAINNET_PP);
  const lucid = await Lucid(emulator, "Custom");
  lucid.selectWallet.fromSeed(acct.seedPhrase);
  EMU = { emulator, lucid };
  DEPLOY = path.join(HERE, "deployment.emu.json");
  if (fs.existsSync(DEPLOY)) fs.unlinkSync(DEPLOY);
  console.log("== emulated chain ==");
  await cmdDeploy();
  await cmdStart(prompt);
  await cmdStep(n);
  const s = scripts(JSON.parse(fs.readFileSync(DEPLOY, "utf8")));
  const [g] = await lucid.utxosAtWithUnit(s.brainAddr, s.brainUnit);
  console.log("on-chain text:", JSON.stringify(hexToText(readBrain(g.datum).text)));
  await cmdRead(g.txHash, true);
}

// emulator: every known attack must be refused by a contract (see cheats.mjs); exits with an error otherwise
async function cmdCheat(prompt) {
  const acct = generateEmulatorAccount({ lovelace: 20_000n * ADA });
  const emulator = new Emulator([acct], MAINNET_PP);
  const lucid = await Lucid(emulator, "Custom");
  lucid.selectWallet.fromSeed(acct.seedPhrase);
  EMU = { emulator, lucid };
  DEPLOY = path.join(HERE, "deployment.emu.json");
  if (fs.existsSync(DEPLOY)) fs.unlinkSync(DEPLOY);
  await cmdDeploy();
  const s = scripts(JSON.parse(fs.readFileSync(DEPLOY, "utf8")));
  const { refs } = await chainState(lucid, s);
  const last = await runCheats({
    lucid, s, refs, prompt, ada: ADA, Data, brainDatum, readBrain, nextBrain,
    scriptFrom: v3, hashOf: validatorToScriptHash, addressOf: (x) => validatorToAddress(NETWORK, x), unitOf: (policy) => toUnit(policy, fromText("brain")),
    genesis: (p) => genesis(p, s), start: (b) => startTx(lucid, s, refs, b),
    step: (cop, utxo, next) => stepTx(lucid, s, refs, cop, utxo, next), submit: (tx, label) => submit(lucid, tx, label),
    // the same state, but claiming a token the model did not choose
    wrongToken: (b, next) => { const tok = (next.tok + 1) % pieces.length; return { ...next, tok, text: b.text + pieceHex(tok) }; },
    genesisFrom: (tok) => ({ ...genesis(prompt, s), tok, prompt: Buffer.from([tok]).toString("hex"), text: pieceHex(tok) }),
  });
  // `verify` must notice a history that was changed, whatever the contracts say
  const check = (getTx) => verifyStory({ getTx, brainDatum, genesisOf, nextBrain, ctx: weights.ctx }, last, s.copHash);
  const steps = await check(async (h) => EMU.txs.get(h));
  const { tx: target, index, state } = steps[1], tx = EMU.txs.get(target);
  const forged = { ...tx, outputs: tx.outputs.map((o, i) => (i === index ? { ...o, inline_datum: { value: datumJson(Data.from(brainDatum({ ...state, text: state.text + "61" }))) } } : o)) };
  const fooled = await check(async (h) => (h === target ? forged : EMU.txs.get(h))).then(() => true, () => false);
  if (fooled) throw new Error("verify accepted a forged step");
  console.log("  verify accepts the real history and rejects a forged one");
}

const [cmd, arg, arg2] = process.argv.slice(2);
const run = { wallet: cmdWallet, status: cmdStatus, read: () => cmdRead(arg), verify: () => cmdRead(arg, true), deploy: cmdDeploy, start: () => cmdStart(arg ?? "romeo: "),
  step: () => cmdStep(Number(arg ?? 1)), cheat: () => cmdCheat(arg ?? "romeo: "), emulate: () => cmdEmulate(arg ?? "romeo: ", Number(arg2 ?? 9)), dryrun: () => cmdDryrun(arg ?? "romeo: ") }[cmd];
if (!run) {
  console.log(fs.readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n").slice(0, 14).join("\n"));
} else {
  run().catch((e) => { console.error("error:", e?.message ?? e); process.exit(1); });
}
