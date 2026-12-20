// Writes the fixed facts the web page needs: addresses, the generation token, and the outrefs of the
// on-chain weights and reference scripts (which can never move, so they're safe to hard-code).
import fs from "node:fs";
import { Lucid, Koios, applyParamsToScript, applyDoubleCborEncoding, validatorToAddress, validatorToScriptHash, fromText, toUnit } from "@lucid-evolution/lucid";
const bp = JSON.parse(fs.readFileSync("../onchain_ai/plutus.json", "utf8"));
const w = JSON.parse(fs.readFileSync("../model/weights_data.json", "utf8"));
const dep = JSON.parse(fs.readFileSync("deployment.json", "utf8"));
const code = (t) => bp.validators.find((v) => v.title === t).compiledCode;
const v3 = (c) => ({ type: "PlutusV3", script: applyDoubleCborEncoding(c) });
const vault = v3(code("lovelace_live.vault.spend"));
const brain = v3(applyParamsToScript(code("lovelace_live.brain.spend"), [dep.wpolicy]));
const brainHash = validatorToScriptHash(brain);
const cop = v3(applyParamsToScript(code("lovelace_live.cop.spend"), [brainHash, dep.wpolicy]));
const copHash = validatorToScriptHash(cop);
const lucid = await Lucid(new Koios("https://preprod.koios.rest/api/v1"), "Preprod");
const vaultAddr = validatorToAddress("Preprod", vault);
const vu = await lucid.utxosAt(vaultAddr);
const has = (u, unit) => (u.assets[unit] ?? 0n) === 1n;
const chunks = [...w.groups.A, ...w.groups.B];
const pick = (u) => ({ txHash: u.txHash, outputIndex: u.outputIndex });
const refs = [
  vu.find((u) => u.scriptRef && validatorToScriptHash(u.scriptRef) === brainHash),
  vu.find((u) => u.scriptRef && validatorToScriptHash(u.scriptRef) === copHash),
  ...chunks.map((c) => vu.find((u) => has(u, toUnit(dep.wpolicy, fromText(c.name))))),
];
if (refs.includes(undefined)) throw new Error("deployment UTxOs missing");
const cfg = { network: "Preprod", vaultAddr, brainAddr: validatorToAddress("Preprod", brain), copAddr: validatorToAddress("Preprod", cop), copHash,
  brainUnit: toUnit(brainHash, fromText("brain")), refs: refs.map(pick), ctx: w.ctx, pieces: w.pieces, merges: w.merges };
fs.writeFileSync("../../web/src/config.json", JSON.stringify(cfg));
console.log("refs", cfg.refs.length, "ctx", cfg.ctx, "pieces", cfg.pieces.length, cfg.brainAddr.slice(0, 24));
