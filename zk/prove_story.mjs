// prove_story.mjs <zkey> <vk.json> <dir> : prove every witness, check each proof and its public inputs
import * as snarkjs from "snarkjs"; import fs from "fs";
const [zkey, vkf, dir] = process.argv.slice(2); const vk = JSON.parse(fs.readFileSync(vkf)), S = JSON.parse(fs.readFileSync(`${dir}/story.json`));
for (let i = 0; i < S.length; i++) {
  const n = String(i).padStart(2, "0"), t = Date.now(); const { proof, publicSignals: p } = await snarkjs.groth16.prove(zkey, `${dir}/${n}.wtns`); const s = (Date.now() - t) / 1000;
  const ok = JSON.stringify(p) === JSON.stringify(S[i].pubs) && await snarkjs.groth16.verify(vk, p, proof);
  const bad = [...p]; bad[0] = String(BigInt(p[0]) ^ (1n << 16n)); const forged = await snarkjs.groth16.verify(vk, bad, proof);
  fs.writeFileSync(`${dir}/${n}.proof.json`, JSON.stringify(proof)); console.log(`proof ${n}: ${s.toFixed(1)}s verified=${ok} changed-word-accepted=${forged} peak ${(process.memoryUsage().rss / 2 ** 30).toFixed(1)} GB`);
  if (!ok || forged) process.exit(1);
}
process.exit(0);
