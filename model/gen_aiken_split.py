"""Split generator: onchain_ai/lib/lovelace_split.ak (half A: attention, half B: MLP + output).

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
    g = "A" if name in A_FIELDS else "B"
    fields[g].append(f"  {name}: {typ},")
    values[g].append(f"    {name}: {val},")


def slots_int(mat):
    return str(int.from_bytes(b"".join(int(w + 128).to_bytes(4, "little") for row in mat for w in row), "little"))

add("tok", bytes1(im.TOK.tolist()))
add("pos", bytes1(im.POS.tolist()))
add("lut", '#"' + bytes(im.LUT).hex() + '"')
for n, m in MATS.items():
    add(n, slots_int(m), "Int")
for i, c in enumerate(W1C):
    add(f"w1_{i}", slots_int(c), "Int")
for i, c in enumerate(W2C):
    add(f"w2_{i}", slots_int(c), "Int")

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
    matmul(f"p{nm}", "w" + nm, D, D, "h")
    for r in range(D):
        let(f"{nm}{r}", f"clip(( {raw('p' + nm, r, D, sum(mat[r]), 'hc')} ) * {M[nm]} / {SP}, {lo}, {hi})")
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
matmul("po", "wo", D, D, "o")
for i in range(D):
    let(f"y{i}", f"x{i} + ( {raw('po', i, D, sum(MATS['wo'][i]), 'oc')} ) * {M['o']} / {SP}")

SPLIT = len(L)
# --- MLP ---
norm("y", "g")
let("gc", f"128 * gs + {D * 32768}")
r0 = 0
for ci, c in enumerate(W1C):
    matmul(f"p1_{ci}", f"w1_{ci}", len(c), D, "g")
    for rr in range(len(c)):
        let(f"u{r0 + rr}", f"clip(( {raw(f'p1_{ci}', rr, D, sum(c[rr]), 'gc')} ) * {M['u']} / {SP}, 0, 255)")
    r0 += len(c)
pack("u", [f"u{i}" for i in range(HID)])
let("uc", f"128 * us + {HID * 32768}")
r0 = 0
for ci, c in enumerate(W2C):
    matmul(f"p2_{ci}", f"w2_{ci}", len(c), HID, "u")
    for rr in range(len(c)):
        i = r0 + rr
        let(f"z{i}", f"y{i} + ( {raw(f'p2_{ci}', rr, HID, sum(c[rr]), 'uc')} ) * {M['d']} / {SP}")
    r0 += len(c)

# --- logits ---
norm("z", "f")
let("fc", f"128 * fs + {D * 32768}")
matmul("pl", "wh", V, D, "f")
let("logits", "[" + ", ".join(raw("pl", r, D, sum(MATS["wh"][r]), "fc") for r in range(V)) + "]")

body_a = "\n".join(L[:SPLIT])
body_b = "\n".join(L[SPLIT:])
YS = ", ".join(f"y{i}" for i in range(D))
code = f'''// GENERATED by model/gen_aiken_opt.py: LovelaceLM v1 (optimised: unrolled + fused).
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
pub fn step_b(w: WeightsB, ys: List<Int>) -> Int {{
  expect [{YS}] = ys
{body_b}
  argmax(logits, 0, 0, -1000000000000)
}}

pub fn step(wa: WeightsA, wb: WeightsB, st: State, tok: Int, pos: Int) -> Pair<Int, State> {{
  let Pair(ys, st2) = step_a(wa, st, tok, pos)
  Pair(step_b(wb, ys), st2)
}}

pub fn generate(wa: WeightsA, wb: WeightsB, st: State, toks: List<Int>, pos: Int, n: Int) -> List<Int> {{
  if n == 0 {{
    []
  }} else {{
    when toks is {{
      [t, ..rest] -> {{
        let Pair(nt, st2) = step(wa, wb, st, t, pos)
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
toks = [im.stoi[c] for c in prompt]
st = im.empty_state()
states, seq = [st], list(toks)
for p in range(im.CTX):
    nt, st, _ = im.step(st, seq[p], p)
    states.append(st)
    if p + 1 >= len(seq):
        seq.append(nt)


def step_test(name, p):
    nt, st_next, _ = im.step(states[p], seq[p], p)
    return (f"test {name}() {{\n  step(rt(weights_a(), 1), rt(weights_b(), 1), rt({state_lit(states[p])}, 1), {seq[p]}, {p}) == "
            f"Pair({nt}, {state_lit(st_next)})\n}}\n")


GEN_N = 6
gen_expect = seq[len(toks):len(toks) + GEN_N]
code += "\n" + step_test("split_step_first_char", 0)
code += "\n" + step_test("split_step_last_position", im.CTX - 1)
code += (f"\ntest split_generate_romeo() {{\n  generate(rt(weights_a(), 1), rt(weights_b(), 1), empty(), {lst(toks)}, 0, {GEN_N}) == {lst(gen_expect)}\n}}\n")
P = im.CTX - 1
nt, st_next, _ = im.step(states[P], seq[P], P)
ys = im.step.last_y
code += (f"\ntest split_half_a_last() {{\n  let Pair(ys, st2) = step_a(rt(weights_a(), 1), rt({state_lit(states[P])}, 1), {seq[P]}, {P})\n"
         f"  ys == {lst(ys)} && st2 == {state_lit(st_next)}\n}}\n")
code += f"\ntest split_half_b_last() {{\n  step_b(rt(weights_b(), 1), rt({lst(ys)}, 1)) == {nt}\n}}\n"
open("../onchain_ai/lib/lovelace_split.ak", "w", encoding="utf-8").write(code)
print("wrote lovelace_split.ak; half A lets:", SPLIT, "half B lets:", len(L) - SPLIT)
