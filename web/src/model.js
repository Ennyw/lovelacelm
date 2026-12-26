// One on-chain step of the word-piece model, in exact integer arithmetic.
// A line-for-line mirror of wordpiece/model/intmodel.py and step_offchain.py: the chain re-checks every number,
// so this only predicts what the validators will accept. Floor division and isqrt are exact for safe integers.
export function makeModel(Q) {
  const { D, H, CTX, LUT, M, TOK, POS, WQ, WK, WV, WO, W1, W2, WH, chars } = Q;
  const SP = 2 ** Q.S, HD = D / H, V = chars.length, KS_OFF = 8192;
  const fdiv = (a, b) => { let q = Math.floor(a / b); while (q * b > a) q--; while ((q + 1) * b <= a) q++; return q; };
  const isqrt = (n) => { let r = Math.floor(Math.sqrt(n)); while (r * r > n) r--; while ((r + 1) * (r + 1) <= n) r++; return r; };
  const clip = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const scale = (raw, m) => fdiv(raw * m, SP);
  const norm = (x) => { const rms = isqrt(fdiv(x.reduce((s, v) => s + v * v, 0), D)) + 1; return x.map((v) => clip(fdiv(v * 64, rms), -255, 255)); };
  const mv = (W, xs) => W.map((row) => row.reduce((s, w, i) => s + w * xs[i], 0));

  function step(state, tok, pos) {
    let x = TOK[tok].map((t, i) => t + POS[pos][i]);
    const h = norm(x);
    const q = mv(WQ, h).map((r) => clip(scale(r, M.q), -255, 255));
    const k = mv(WK, h).map((r) => clip(scale(r, M.k), -127, 127));
    const v = mv(WV, h).map((r) => clip(scale(r, M.v), -127, 127));
    const next = [], o = [], looks = [];
    for (let hh = 0; hh < H; hh++) {
      const sl = (a) => a.slice(hh * HD, (hh + 1) * HD);
      const krows = [...state[hh][0], sl(k)], vrows = [...state[hh][1], sl(v)];
      next.push([krows, vrows]);
      const sc = mv(krows, sl(q)).map((r) => scale(r, M.lut));
      const m = Math.max(...sc), e = sc.map((s) => LUT[Math.min(m - s, 255)]), tot = e.reduce((a, b) => a + b, 0);
      looks.push(e.map((x) => x / tot));
      for (let d = 0; d < HD; d++) o.push(fdiv(e.reduce((s, ep, p) => s + ep * vrows[p][d], 0), tot));
    }
    x = x.map((a, i) => a + scale(mv(WO, o)[i], M.o));
    const ys = [...x];
    const u = mv(W1, norm(x)).map((r) => clip(scale(r, M.u), 0, 255));
    const dx = mv(W2, u);
    x = x.map((a, i) => a + scale(dx[i], M.d));
    return { state: next, ys, logits: mv(WH, norm(x)), looks, fires: u };
  }
  const chances = (logits) => { const m = Math.max(...logits); return logits.map((l) => LUT[clip(fdiv((m - l) * M.t, SP), 0, 255)]); };
  function sample(logits, seed) {
    const es = chances(logits);
    const r = seed % es.reduce((a, b) => a + b, 0); let acc = 0;
    for (let i = V - 1; i >= 0; i--) { acc += es[i]; if (acc > r) return i; }
  }
  // cache <-> hex, as in step_offchain.py
  const hexBytes = (hx) => Array.from({ length: hx.length / 2 }, (_, i) => parseInt(hx.substr(i * 2, 2), 16));
  const rows = (hx) => { const b = hexBytes(hx), vals = [];
    for (let i = 0; i < b.length; i += 4) vals.push(b[i] + b[i + 1] * 256 + b[i + 2] * 65536 + b[i + 3] * 16777216 - 128);
    const out = []; for (let i = 0; i < vals.length; i += HD) out.push(vals.slice(i, i + HD)); return out; };
  const u32 = (n) => [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255].map((b) => b.toString(16).padStart(2, "0")).join("");
  const kb = (rs) => rs.flat().map((x) => u32(x + 128)).join("");
  const ksb = (rs) => rs.map((r) => u32(r.reduce((a, b) => a + b, 0) + KS_OFF)).join("");

  // {pos, tok, prompt: [ids], cache: {k0..v1 hex}, txid} -> {tok, ys, cache}
  function offchain(req) {
    const c = req.cache, state = [[rows(c.k0), rows(c.v0)], [rows(c.k1), rows(c.v1)]];
    const { state: [[k0, v0], [k1, v1]], ys, logits } = step(state, req.tok, req.pos);
    const tok = req.pos + 1 < req.prompt.length ? req.prompt[req.pos + 1] : sample(logits, parseInt(req.txid.slice(0, 8), 16));
    return { tok, ys, cache: { k0: kb(k0), ks0: ksb(k0), v0: kb(v0), k1: kb(k1), ks1: ksb(k1), v1: kb(v1) } };
  }
  const blank = () => Array.from({ length: H }, () => [[], []]);
  return { offchain, step, sample, chances, blank, CTX, chars };
}
