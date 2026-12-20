// Test-only key setup, fast: picks the secret locally and computes the points directly, instead of simulating a
// ceremony. Whoever runs this could forge proofs. Usage: node mkptau.mjs <power> <out.ptau>
import { getCurveFromName } from "ffjavascript";
import { Worker, isMainThread, parentPort, workerData } from "worker_threads";
import { fileURLToPath } from "url"; import crypto from "crypto"; import fs from "fs";
const curve = await getCurveFromName("bls12381", { singleThread: true });
const { G1, G2, Fr } = curve, s1 = G1.F.n8 * 2, s2 = G2.F.n8 * 2;
const pt = (G, s, k, out, off) => G.toRprLEM(out, off, G.toAffine(G.timesFr(G.g, Fr.e(k))));
if (!isMainThread) {
  const { g2, ks } = workerData, G = g2 ? G2 : G1, s = g2 ? s2 : s1, out = new Uint8Array(ks.length * s);
  ks.forEach((k, i) => pt(G, s, k, out, i * s)); parentPort.postMessage(out, [out.buffer]);
} else {
  const t0 = Date.now(), r = curve.r, power = +process.argv[2], N = 1 << power, THREADS = 9;
  const rand = () => BigInt("0x" + crypto.randomBytes(48).toString("hex")) % r, mod = x => ((x % r) + r) % r;
  const pow = (b, e) => { let a = 1n; for (; e; e >>= 1n, b = b * b % r) if (e & 1n) a = a * b % r; return a; }, inv = x => pow(mod(x), r - 2n);
  const tau = rand(), alpha = rand(), beta = rand();
  const lagrange = p => { // L_i(tau) for the domain of size 2^p, in natural order
    const n = 1 << p, w = Fr.toObject(Fr.w[p]), d = [], pre = [1n]; let x = 1n;
    const ws = []; for (let i = 0; i < n; i++) { ws.push(x); d.push(mod(tau - x)); pre.push(pre[i] * d[i] % r); x = x * w % r; }
    let acc = inv(pre[n]); const z = mod(pow(tau, BigInt(n)) - 1n) * inv(BigInt(n)) % r, out = new Array(n);
    for (let i = n - 1; i >= 0; i--) { out[i] = ws[i] * z % r * (acc * pre[i] % r) % r; acc = acc * d[i] % r; }
    return out; };
  const L = lagrange(power), L2 = lagrange(power + 1).filter((_, i) => i % 2); // the key only uses odd entries of the double domain
  const powers = k => { const o = []; let x = k; for (let i = 0; i < N; i++) { o.push(x); x = x * tau % r; } return o; };
  const jobs = [["p0", false, powers(1n)], ["p1", false, powers(pow(tau, BigInt(N)))], ["t1", false, L], ["h", false, L2], ["a", false, L.map(x => x * alpha % r)], ["b", false, L.map(x => x * beta % r)], ["t2", true, L]];
  const res = {}, queue = [];
  for (const [name, g2, ks] of jobs) { res[name] = new Uint8Array(N * (g2 ? s2 : s1)); const c = 4096; for (let i = 0; i < N; i += c) queue.push({ name, g2, at: i * (g2 ? s2 : s1), ks: ks.slice(i, i + c) }); }
  if (process.argv[4] === "time") queue.length = 10;
  await Promise.all(Array.from({ length: THREADS }, async () => { for (let j; (j = queue.pop());) await new Promise((ok, no) => {
    const w = new Worker(fileURLToPath(import.meta.url), { workerData: j }); w.on("message", o => { res[j.name].set(o, j.at); w.terminate(); ok(); }); w.on("error", no); }); }));
  console.log("points", (Date.now() - t0) / 1000, "s");
  const fd = fs.openSync(process.argv[3], "w"); let pos = 0; const put = b => { fs.writeSync(fd, b, 0, b.length, pos); pos += b.length; };
  const u32 = x => { const b = Buffer.alloc(4); b.writeUInt32LE(x); return b; }, u64 = x => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(x)); return b; };
  const q = Buffer.from(curve.q.toString(16).padStart(96, "0"), "hex").reverse(), one = (G, s, k) => { const o = new Uint8Array(s); pt(G, s, k, o, 0); return o; };
  const sec = (id, size, parts) => { put(u32(id)); put(u64(size)); const p = pos; for (const [off, b] of parts) { pos = p + off; put(b); } pos = p + size; };
  const dbl = new Uint8Array(2 * N * s1); for (let i = 0; i < N; i++) dbl.set(res.h.subarray(i * s1, (i + 1) * s1), (2 * i + 1) * s1);
  put(Buffer.from("ptau")); put(u32(1)); put(u32(9));
  sec(1, 60, [[0, Buffer.concat([u32(48), q, u32(power), u32(power)])]]);
  sec(2, (2 * N - 1) * s1, [[0, res.p0], [N * s1, res.p1.subarray(0, (N - 1) * s1)]]);
  sec(4, s1, [[0, one(G1, s1, alpha)]]); sec(5, s1, [[0, one(G1, s1, beta)]]); sec(6, s2, [[0, one(G2, s2, beta)]]);
  sec(12, (4 * N - 1) * s1, [[(N - 1) * s1, res.t1], [(2 * N - 1) * s1, dbl]]);
  sec(13, (2 * N - 1) * s2, [[(N - 1) * s2, res.t2]]); sec(14, (2 * N - 1) * s1, [[(N - 1) * s1, res.a]]); sec(15, (2 * N - 1) * s1, [[(N - 1) * s1, res.b]]);
  fs.closeSync(fd); console.log("written", (Date.now() - t0) / 1000, "s"); process.exit(0);
}
