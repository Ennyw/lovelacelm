"""Live generator: onchain_ai/lib/llm_model.ak, deployable weights (ByteArray, row chunks <= 1 KB).

Plutus Data cannot hold integers over 64 bytes, so weights are byte strings converted on chain.

Same arithmetic as intmodel.step (bit-for-bit), but:
- straight-line code: every vector element is a let-binding, no list recursion for fixed sizes
- extract -> scale -> clip -> repack fused (no intermediate lists)
- per-row weight sums baked into the code as constants
- key sums cached as 4-byte slots instead of a growing list
Run: python gen_aiken_opt.py
"""
import sys
sys.set_int_max_str_digits(0)
import intmodel as im

D, H, HD, HID, V, SP = im.D, im.H, im.HD, im.HID, im.V, im.SP
M = im.M
S32 = 1 << 32
KS_OFF = 8192


def slots(mat):
    return '#"' + b"".join(int(w + 128).to_bytes(4, "little") for row in mat for w in row).hex() + '"'


def bytes1(mat):
    return '#"' + bytes(int(w + 128) for row in mat for w in row).hex() + '"'


def lst(xs):
    return "[" + ", ".join(str(int(x)) for x in xs) + "]"


def chunks(mat, max_rows):
    n = -(-len(mat) // max_rows)
    size = -(-len(mat) // n)
    return [mat[i:i + size] for i in range(0, len(mat), size)]


def cap(cols):
    return (2048 - cols) // cols


MATS = {"wq": im.WQ.tolist(), "wk": im.WK.tolist(), "wv": im.WV.tolist(), "wo": im.WO.tolist(), "wh": im.WH.tolist()}
W1C = chunks(im.W1.tolist(), cap(D))
W2C = chunks(im.W2.tolist(), cap(HID))

fields, values = {"A": [], "B": []}, {"A": [], "B": []}
A_FIELDS = {"tok", "pos", "lut", "wq", "wk", "wv", "wo"}
def add(name, val, typ="ByteArray"):
    g = "A" if name.split("_")[0] in A_FIELDS else "B"
    fields[g].append(f"  {name}: {typ},")
    values[g].append(f"    {name}: {val},")


def slots_int(mat):
    return str(int.from_bytes(b"".join(int(w + 128).to_bytes(4, "little") for row in mat for w in row), "little"))

add("tok", bytes1(im.TOK.tolist()))
add("pos", bytes1(im.POS.tolist()))
add("lut", '#"' + bytes(im.LUT).hex() + '"')

L = []          # lines of the step body
def let(name, expr):
    L.append(f"  let {name} = {expr}")


def horner(terms):
    """terms in order t0..tn-1 -> sum t_i * S32^(n-1-i) (t0 in highest slot)"""
    expr = terms[0]
    for t in terms[1:]:
        expr = f"( {expr} ) * {S32} + {t}"
    return expr


def pack(prefix, names):
    """pack vector (offset 256, t0 highest slot) and its sum"""
    let(f"{prefix}b", horner([f"{n} + 256" for n in names]))
    let(f"{prefix}s", " + ".join(names))


def matmul(pname, wfield, rows, cols, inprefix):
    let(pname, f"builtin.integer_to_bytearray(False, {(rows * cols + cols) * 4}, "
               f"w.{wfield} * {inprefix}b)")


def raw(pname, r, cols, rowsum, corr):
    return f"coeff({pname}, {r * cols + cols - 1}) - {256 * rowsum} - {corr}"


CHUNK_BYTES = 1024
def matrows(nm, mat, cols, inprefix, corr):
    """row-chunked matvec (each weight chunk <= 1 KB so bytes->int stays cheap); raw expr per row"""
    cr = max(1, CHUNK_BYTES // (cols * 4))
    exprs = []
    for ci, c0 in enumerate(range(0, len(mat), cr)):
        c = mat[c0:c0 + cr]
        f = f"{nm}_{ci}"
        add(f, slots(c))
        let(f"p{f}", f"builtin.integer_to_bytearray(False, {(len(c) * cols + cols) * 4}, "
                     f"builtin.bytearray_to_integer(False, w.{f}) * {inprefix}b)")
        exprs += [raw(f"p{f}", rr, cols, sum(c[rr]), corr) for rr in range(len(c))]
    return exprs


CONSTS = []
def looprows(nm, mat, cols, inprefix, corr, fn, acc_names):
    """row-chunked matvec whose per-row requant runs in a loop (smaller script); rowsums from a const"""
    cr = max(1, CHUNK_BYTES // (cols * 4))
    rs = "".join(int(sum(row) + 8192).to_bytes(2, "little").hex() for row in mat)
    CONSTS.append(f'const rs_{nm}: ByteArray = #"{rs}"')
    a0, a1 = acc_names
    for ci, c0 in enumerate(range(0, len(mat), cr)):
        c = mat[c0:c0 + cr]
        f = f"{nm}_{ci}"
        add(f, slots(c))
        let(f"p{f}", f"builtin.integer_to_bytearray(False, {(len(c) * cols + cols) * 4}, "
                     f"builtin.bytearray_to_integer(False, w.{f}) * {inprefix}b)")
        prev = f"{a0}{ci - 1}, {a1}{ci - 1}" if ci else ("0, 0" if fn == "relu_rows" else "[], -1000000000000")
        let(f"Pair({a0}{ci}, {a1}{ci})", f"{fn}(p{f}, rs_{nm}, {c0}, 0, {len(c)}, {corr}, {prev})")
    return f"{a0}{ci}", f"{a1}{ci}"


def norm(src, dst):
    let(f"{dst}ss", " + ".join(f"{src}{i} * {src}{i}" for i in range(D)))
    let(f"{dst}rms", f"isqrt({dst}ss / {D}) + 1")
    for i in range(D):
        let(f"{dst}{i}", f"clip({src}{i} * 64 / {dst}rms, -255, 255)")
    pack(dst, [f"{dst}{i}" for i in range(D)])


# --- embedding ---
for i in range(D):
    let(f"x{i}", f"builtin.index_bytearray(w.tok, tok * {D} + {i}) + builtin.index_bytearray(w.pos, pos * {D} + {i}) - 256")
norm("x", "h")
let("hc", f"128 * hs + {D * 32768}")

# --- q, k, v ---
for nm, lo, hi in (("q", -255, 255), ("k", -127, 127), ("v", -127, 127)):
    mat = MATS["w" + nm]
    ex = matrows("w" + nm, mat, D, "h", "hc")
    for r in range(D):
        let(f"{nm}{r}", f"clip(( {ex[r]} ) * {M[nm]} / {SP}, {lo}, {hi})")
for hh in range(H):
    idx = range(hh * HD, (hh + 1) * HD)
    pack(f"q{hh}_", [f"q{r}" for r in idx])
    let(f"krow{hh}", f"builtin.integer_to_bytearray(False, {HD * 4}, {horner([f'k{r} + 128' for r in reversed(idx)])})")
    let(f"ksum{hh}", " + ".join(f"k{r}" for r in idx))
    let(f"vrow{hh}", f"builtin.integer_to_bytearray(False, {HD * 4}, {horner([f'v{r} + 128' for r in reversed(idx)])})")
    let(f"kb{hh}", f"builtin.append_bytearray(st.k{hh}, krow{hh})")
    let(f"ksb{hh}", f"builtin.append_bytearray(st.ks{hh}, builtin.integer_to_bytearray(False, 4, ksum{hh} + {KS_OFF}))")
    let(f"vb{hh}", f"builtin.append_bytearray(st.v{hh}, vrow{hh})")
let("rows", "pos + 1")
let("base", f"( rows - 1 ) * {HD}")

# --- attention heads ---
for hh in range(H):
    let(f"Pair(pv{hh}, es{hh})", f"head(w.lut, kb{hh}, ksb{hh}, vb{hh}, q{hh}_b, q{hh}_s, rows)")
    let(f"ec{hh}", f"128 * es{hh}")
    for d in range(HD):
        let(f"o{hh * HD + d}", f"( coeff(pv{hh}, base + {d}) - ec{hh} ) / es{hh}")
pack("o", [f"o{i}" for i in range(D)])
let("oc", f"128 * os + {D * 32768}")
ex = matrows("wo", MATS["wo"], D, "o", "oc")
for i in range(D):
    let(f"y{i}", f"x{i} + ( {ex[i]} ) * {M['o']} / {SP}")

SPLIT = len(L)
# --- MLP ---
norm("y", "g")
let("gc", f"128 * gs + {D * 32768}")
ub, us = looprows("w1", im.W1.tolist(), D, "g", "gc", "relu_rows", ("ub_", "us_"))
let("ub", ub)
let("us", us)
let("uc", f"128 * us + {HID * 32768}")
ex = matrows("w2", im.W2.tolist(), HID, "u", "uc")
for i in range(D):
    let(f"z{i}", f"y{i} + ( {ex[i]} ) * {M['d']} / {SP}")

# --- logits ---
norm("z", "f")
let("fc", f"128 * fs + {D * 32768}")
WH = MATS["wh"]
CR = 8                                  # rows per chunk (1 KB of slots)
assert len(WH) % CR == 0
rs = "".join(int(sum(row) + 8192).to_bytes(2, "little").hex() for row in WH)
CONSTS.append(f'const rs_wh: ByteArray = #"{rs}"')
CH_ROWS = [WH[i:i + CR] for i in range(0, len(WH), CR)]
GROUP = 8                               # chunks per datum field (~8 KB)
prev = "[], -1000000000000"
for gi, g0 in enumerate(range(0, len(CH_ROWS), GROUP)):
    grp = CH_ROWS[g0:g0 + GROUP]
    add(f"wh_g{gi}", "[" + ", ".join(slots(c) for c in grp) + "]", "List<ByteArray>")
    let(f"Pair(lg_{gi}, mx_{gi})", f"logits_all(w.wh_g{gi}, fb, fc, {g0 * CR}, {prev})")
    prev = f"lg_{gi}, mx_{gi}"
lg, mx = f"lg_{gi}", f"mx_{gi}"
let("best", f"sample({lg}, {mx}, seed)")

body_a = "\n".join(L[:SPLIT])
body_b = "\n".join(L[SPLIT:])
YS = ", ".join(f"y{i}" for i in range(D))
code = f'''// GENERATED by model/gen_aiken_live.py: LovelaceLM v1, deployable (ByteArray weight chunks).
use aiken/builtin

pub type WeightsA {{
{chr(10).join(fields["A"])}
}}

pub type WeightsB {{
{chr(10).join(fields["B"])}
}}

// KV cache per head: keys/values as 4-byte slots (x+128); key sums as 4-byte slots (sum+{KS_OFF})
pub type State {{
  k0: ByteArray,
  ks0: ByteArray,
  v0: ByteArray,
  k1: ByteArray,
  ks1: ByteArray,
  v1: ByteArray,
}}

pub fn weights_a() -> WeightsA {{
  WeightsA {{
{chr(10).join(values["A"])}
  }}
}}

pub fn weights_b() -> WeightsB {{
  WeightsB {{
{chr(10).join(values["B"])}
  }}
}}

{chr(10).join(CONSTS)}

fn rt(x: a, n: Int) -> a {{
  if n == 0 {{
    x
  }} else {{
    rt(x, n - 1)
  }}
}}

fn clip(v: Int, lo: Int, hi: Int) -> Int {{
  if v < lo {{
    lo
  }} else if v > hi {{
    hi
  }} else {{
    v
  }}
}}

fn coeff(pb: ByteArray, idx: Int) -> Int {{
  builtin.bytearray_to_integer(False, builtin.slice_bytearray(idx * 4, 4, pb))
}}

fn isqrt_go(n: Int, x: Int) -> Int {{
  let y = ( x + n / x ) / 2
  if y >= x {{
    x
  }} else {{
    isqrt_go(n, y)
  }}
}}

fn isqrt(n: Int) -> Int {{
  if n < 2 {{
    n
  }} else {{
    isqrt_go(n, n)
  }}
}}

fn scores(pk: ByteArray, ksb: ByteArray, r: Int, rows: Int, corr: Int) -> List<Int> {{
  if r == rows {{
    []
  }} else {{
    [
      ( coeff(pk, r * {HD} + {HD - 1}) - 256 * ( coeff(ksb, r) - {KS_OFF} ) - corr ) * {M["lut"]} / {SP},
      ..scores(pk, ksb, r + 1, rows, corr)
    ]
  }}
}}

fn max_of(xs: List<Int>, m: Int) -> Int {{
  when xs is {{
    [] -> m
    [x, ..rest] ->
      if x > m {{
        max_of(rest, x)
      }} else {{
        max_of(rest, m)
      }}
  }}
}}

fn exps(xs: List<Int>, m: Int, lut: ByteArray, acc: Int, sum: Int) -> Pair<Int, Int> {{
  when xs is {{
    [] -> Pair(acc, sum)
    [x, ..rest] -> {{
      let e = builtin.index_bytearray(lut, clip(m - x, 0, 255))
      exps(rest, m, lut, acc * {1 << (32 * HD)} + e, sum + e)
    }}
  }}
}}

// one attention head: returns the product bytes holding the weighted value sums, and the softmax total
fn head(lut: ByteArray, kb: ByteArray, ksb: ByteArray, vb: ByteArray, qb: Int, qs: Int, rows: Int) -> Pair<ByteArray, Int> {{
  let pk = builtin.integer_to_bytearray(False, ( rows * {HD} + {HD} ) * 4, builtin.bytearray_to_integer(False, kb) * qb)
  let sc = scores(pk, ksb, 0, rows, 128 * qs + {HD * 32768})
  let Pair(b, sum) = exps(sc, max_of(sc, -1000000000000), lut, 0, 0)
  Pair(builtin.integer_to_bytearray(False, ( 2 * ( rows - 1 ) * {HD} + {HD} ) * 4, builtin.bytearray_to_integer(False, vb) * b), sum)
}}

fn relu_rows(p: ByteArray, rs: ByteArray, r: Int, rr: Int, n: Int, corr: Int, ub: Int, us: Int) -> Pair<Int, Int> {{
  if rr == n {{
    Pair(ub, us)
  }} else {{
    let raw = coeff(p, rr * {D} + {D - 1}) - 256 * ( builtin.index_bytearray(rs, 2 * r) + 256 * builtin.index_bytearray(rs, 2 * r + 1) - 8192 ) - corr
    let u = clip(raw * {M["u"]} / {SP}, 0, 255)
    relu_rows(p, rs, r + 1, rr + 1, n, corr, ub * {S32} + u + 256, us + u)
  }}
}}

// logits collected last-token-first, with their maximum
fn logit_rows(p: ByteArray, rs: ByteArray, r: Int, rr: Int, n: Int, corr: Int, acc: List<Int>, mx: Int) -> Pair<List<Int>, Int> {{
  if rr == n {{
    Pair(acc, mx)
  }} else {{
    let v = coeff(p, rr * {D} + {D - 1}) - 256 * ( builtin.index_bytearray(rs, 2 * r) + 256 * builtin.index_bytearray(rs, 2 * r + 1) - 8192 ) - corr
    let m2 = if v > mx {{
        v
      }} else {{
        mx
      }}
    logit_rows(p, rs, r + 1, rr + 1, n, corr, [v, ..acc], m2)
  }}
}}

// output layer over a list of 8-row weight chunks
fn logits_all(cs: List<ByteArray>, fb: Int, fc: Int, r: Int, acc: List<Int>, mx: Int) -> Pair<List<Int>, Int> {{
  when cs is {{
    [] -> Pair(acc, mx)
    [c, ..rest] -> {{
      let p = builtin.integer_to_bytearray(False, {(8 * D + D) * 4}, builtin.bytearray_to_integer(False, c) * fb)
      let Pair(a2, m2) = logit_rows(p, rs_wh, r, 0, 8, fc, acc, mx)
      logits_all(rest, fb, fc, r + 8, a2, m2)
    }}
  }}
}}

const lut_t: ByteArray = #"{bytes(im.LUT).hex()}"

fn texp(xs: List<Int>, m: Int) -> List<Int> {{
  when xs is {{
    [] -> []
    [x, ..rest] -> [builtin.index_bytearray(lut_t, clip(( m - x ) * {M["t"]} / {SP}, 0, 255)), ..texp(rest, m)]
  }}
}}

fn total(es: List<Int>, acc: Int) -> Int {{
  when es is {{
    [] -> acc
    [e, ..rest] -> total(rest, acc + e)
  }}
}}

fn pick(es: List<Int>, i: Int, acc: Int, r: Int) -> Int {{
  when es is {{
    [] -> 0
    [e, ..rest] ->
      if acc + e > r {{
        i
      }} else {{
        pick(rest, i - 1, acc + e, r)
      }}
  }}
}}

// temperature sampling, exact integers: weight_i = lut[(max - logit_i) * {M["t"]} / 2^16], r = seed mod total,
// walk from the last token down and take the first whose running total exceeds r
// blocks of 16: (block total, the list starting at that block); lets pick skip whole blocks
fn sum16(es: List<Int>, k: Int, acc: Int) -> Pair<Int, List<Int>> {{
  if k == 0 {{
    Pair(acc, es)
  }} else {{
    when es is {{
      [] -> Pair(acc, [])
      [e, ..rest] -> sum16(rest, k - 1, acc + e)
    }}
  }}
}}

fn blocks(es: List<Int>) -> List<Pair<Int, List<Int>>> {{
  when es is {{
    [] -> []
    _ -> {{
      let Pair(s, rest) = sum16(es, 16, 0)
      [Pair(s, es), ..blocks(rest)]
    }}
  }}
}}

fn btotal(bs: List<Pair<Int, List<Int>>>, acc: Int) -> Int {{
  when bs is {{
    [] -> acc
    [Pair(s, _), ..rest] -> btotal(rest, acc + s)
  }}
}}

// same result as walking every token, but whole blocks are skipped while the running total stays <= r
fn pick_b(bs: List<Pair<Int, List<Int>>>, i: Int, acc: Int, r: Int) -> Int {{
  when bs is {{
    [] -> 0
    [Pair(s, suf), ..rest] ->
      if acc + s > r {{
        pick(suf, i, acc, r)
      }} else {{
        pick_b(rest, i - 16, acc + s, r)
      }}
  }}
}}

fn sample(xs: List<Int>, m: Int, seed: Int) -> Int {{
  let bs = blocks(texp(xs, m))
  pick_b(bs, {V - 1}, 0, seed % btotal(bs, 0))
}}

pub fn seed_for(pos: Int) -> Int {{
  ( pos * 2654435761 + 12345 ) % 4294967296
}}

fn argmax(xs: List<Int>, i: Int, bi: Int, bv: Int) -> Int {{
  when xs is {{
    [] -> bi
    [x, ..rest] ->
      if x > bv {{
        argmax(rest, i + 1, i, x)
      }} else {{
        argmax(rest, i + 1, bi, bv)
      }}
  }}
}}

/// One generated character: current token + position -> next token + new cache.
/// Half A: embedding, KV-cache update, attention, output projection -> residual vector y + new cache.
pub fn step_a(w: WeightsA, st: State, tok: Int, pos: Int) -> Pair<List<Int>, State> {{
{body_a}
  Pair([{YS}], State {{ k0: kb0, ks0: ksb0, v0: vb0, k1: kb1, ks1: ksb1, v1: vb1 }})
}}

/// Half B: MLP and output layer -> next token.
pub fn step_b(w: WeightsB, ys: List<Int>, seed: Int) -> Int {{
  expect [{YS}] = ys
{body_b}
  best
}}

pub fn step(wa: WeightsA, wb: WeightsB, st: State, tok: Int, pos: Int, seed: Int) -> Pair<Int, State> {{
  let Pair(ys, st2) = step_a(wa, st, tok, pos)
  Pair(step_b(wb, ys, seed), st2)
}}

pub fn generate(wa: WeightsA, wb: WeightsB, st: State, toks: List<Int>, pos: Int, n: Int) -> List<Int> {{
  if n == 0 {{
    []
  }} else {{
    when toks is {{
      [t, ..rest] -> {{
        let Pair(nt, st2) = step(wa, wb, st, t, pos, seed_for(pos))
        when rest is {{
          [] -> [nt, ..generate(wa, wb, st2, [nt], pos + 1, n - 1)]
          _ -> generate(wa, wb, st2, rest, pos + 1, n)
        }}
      }}
      [] -> []
    }}
  }}
}}

pub fn empty() -> State {{
  State {{ k0: #"", ks0: #"", v0: #"", k1: #"", ks1: #"", v1: #"" }}
}}
'''


def state_lit(st):
    def kb(rows):
        return '#"' + b"".join(int(x + 128).to_bytes(4, "little") for r in rows for x in r).hex() + '"'
    def ksb(rows):
        return '#"' + b"".join(int(sum(r) + KS_OFF).to_bytes(4, "little") for r in rows).hex() + '"'
    (k0, v0), (k1, v1) = st
    return f"State {{ k0: {kb(k0)}, ks0: {ksb(k0)}, v0: {kb(v0)}, k1: {kb(k1)}, ks1: {ksb(k1)}, v1: {kb(v1)} }}"


prompt = "romeo: "
toks = im.encode(prompt, im.CH, im.MERGES)
st = im.empty_state()
states, seq = [st], list(toks)
def seed_for(p):
    return (p * 2654435761 + 12345) % 4294967296


for p in range(im.CTX):
    _, st, lg = im.step(st, seq[p], p)
    nt = im.sample(lg, seed_for(p))
    states.append(st)
    if p + 1 >= len(seq):
        seq.append(nt)


def step_test(name, p):
    _, st_next, lg = im.step(states[p], seq[p], p)
    nt = im.sample(lg, seed_for(p))
    return (f"test {name}() {{\n  step(rt(weights_a(), 1), rt(weights_b(), 1), rt({state_lit(states[p])}, 1), {seq[p]}, {p}, {seed_for(p)}) == "
            f"Pair({nt}, {state_lit(st_next)})\n}}\n")


GEN_N = 6
gen_expect = seq[len(toks):len(toks) + GEN_N]
code += "\n" + step_test("live_step_first_char", 0)
code += "\n" + step_test("live_step_last_position", im.CTX - 1)
code += (f"\ntest live_generate_romeo() {{\n  generate(rt(weights_a(), 1), rt(weights_b(), 1), empty(), {lst(toks)}, 0, {GEN_N}) == {lst(gen_expect)}\n}}\n")
P = im.CTX - 1
_, st_next, lg = im.step(states[P], seq[P], P)
ys = im.step.last_y
nt = im.sample(lg, seed_for(P))
code += (f"\ntest live_half_a_last() {{\n  let Pair(ys, st2) = step_a(rt(weights_a(), 1), rt({state_lit(states[P])}, 1), {seq[P]}, {P})\n"
         f"  ys == {lst(ys)} && st2 == {state_lit(st_next)}\n}}\n")
code += f"\ntest live_half_b_last() {{\n  step_b(rt(weights_b(), 1), rt({lst(ys)}, 1), {seed_for(P)}) == {nt}\n}}\n"
open("../onchain_ai/lib/llm_model.ak", "w", encoding="utf-8").write(code)
print("wrote llm_model.ak; half A lets:", SPLIT, "half B lets:", len(L) - SPLIT)


# ---------- deployment exports ----------
import json
RAWV = {"A": [], "B": []}
for g in ("A", "B"):
    for fl, vl in zip(fields[g], values[g]):
        name = fl.strip().split(":")[0]
        val = vl.strip().split(": ", 1)[1].rstrip(",")
        if val.startswith("["):
            RAWV[g].append((name, [h.strip()[2:-1] for h in val[1:-1].split(",")]))
        else:
            assert val.startswith('#"'), name
            RAWV[g].append((name, val[2:-1]))

def pack_datums(items, budget=11000):
    out, cur, size = [], [], 0
    for name, hx in items:
        n = (sum(len(h) for h in hx) if isinstance(hx, list) else len(hx)) // 2 + 8
        if cur and size + n > budget:
            out.append(cur); cur, size = [], 0
        cur.append((name, hx)); size += n
    out.append(cur)
    return out

deploy = {"pieces": im.CH, "merges": im.J["merges"], "ctx": im.CTX, "vocab": V, "groups": {}}
names = {}
for g in ("A", "B"):
    ch = pack_datums(RAWV[g])
    names[g] = [f"{g.lower()}{i}" for i in range(len(ch))]
    deploy["groups"][g] = [{"name": nm, "fields": [({"name": f, "list": h} if isinstance(h, list) else {"name": f, "hex": h}) for f, h in c]} for nm, c in zip(names[g], ch)]
json.dump(deploy, open("weights_data.json", "w"), indent=1)
OFFS = [0]
for p in im.CH:
    OFFS.append(OFFS[-1] + len(p))
meta = f"""// GENERATED by model/gen_aiken_live.py: deployment constants for LovelaceLM-WP.
use aiken/builtin

// word-piece table: piece i is pieces[offsets[i] .. offsets[i+1]] (offsets are 2-byte little-endian)
pub const pieces: ByteArray = #"{"".join(im.CH).encode("ascii").hex()}"

pub const offsets: ByteArray = #"{b"".join(o.to_bytes(2, "little") for o in OFFS).hex()}"

pub fn piece(t: Int) -> ByteArray {{
  let a = builtin.index_bytearray(offsets, 2 * t) + 256 * builtin.index_bytearray(offsets, 2 * t + 1)
  let b = builtin.index_bytearray(offsets, 2 * t + 2) + 256 * builtin.index_bytearray(offsets, 2 * t + 3)
  builtin.slice_bytearray(a, b - a, pieces)
}}

pub const vocab: Int = {V}

pub const ctx: Int = {im.CTX}

pub const a_names: List<ByteArray> = [{", ".join('#"' + n.encode().hex() + '"' for n in names["A"])}]

pub const b_names: List<ByteArray> = [{", ".join('#"' + n.encode().hex() + '"' for n in names["B"])}]
"""
open("../onchain_ai/lib/llm_meta.ak", "w", encoding="utf-8").write(meta)
for g in ("A", "B"):
    print(g, [(c["name"], len(c["fields"]), sum(len(f.get("hex", "")) // 2 + sum(len(x) for x in f.get("list", [])) // 2 for f in c["fields"])) for c in deploy["groups"][g]])
