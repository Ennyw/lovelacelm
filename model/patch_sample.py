s = open('gen_aiken_live.py', encoding='utf-8').read()
def rep(a, b):
    global s
    assert a in s, a[:90]
    s = s.replace(a, b, 1)
rep('''bi, bv = looprows("wh", MATS["wh"], D, "f", "fc", "argmax_rows", ("bi_", "bv_"))
let("best", bi)''', '''lg, mx = looprows("wh", MATS["wh"], D, "f", "fc", "logit_rows", ("lg_", "mx_"))
let("best", f"sample({lg}, {mx}, seed)")''')
rep('''("0, 0" if fn == "relu_rows" else "0, -1000000000000")''', '''("0, 0" if fn == "relu_rows" else "[], -1000000000000")''')
rep('''// greedy decode: first maximum wins (strict >), carried across chunks
fn argmax_rows(p: ByteArray, rs: ByteArray, r: Int, rr: Int, n: Int, corr: Int, bi: Int, bv: Int) -> Pair<Int, Int> {{
  if rr == n {{
    Pair(bi, bv)
  }} else {{
    let v = coeff(p, rr * {D} + {D - 1}) - 256 * ( builtin.index_bytearray(rs, 2 * r) + 256 * builtin.index_bytearray(rs, 2 * r + 1) - 8192 ) - corr
    if v > bv {{
      argmax_rows(p, rs, r + 1, rr + 1, n, corr, r, v)
    }} else {{
      argmax_rows(p, rs, r + 1, rr + 1, n, corr, bi, bv)
    }}
  }}
}}''', '''// logits collected last-token-first, with their maximum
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
fn sample(xs: List<Int>, m: Int, seed: Int) -> Int {{
  let es = texp(xs, m)
  pick(es, {V - 1}, 0, seed % total(es, 0))
}}

pub fn seed_for(pos: Int) -> Int {{
  ( pos * 2654435761 + 12345 ) % 4294967296
}}''')
rep('''pub fn step_b(w: WeightsB, ys: List<Int>) -> Int {{''', '''pub fn step_b(w: WeightsB, ys: List<Int>, seed: Int) -> Int {{''')
rep('''pub fn step(wa: WeightsA, wb: WeightsB, st: State, tok: Int, pos: Int) -> Pair<Int, State> {{''',
    '''pub fn step(wa: WeightsA, wb: WeightsB, st: State, tok: Int, pos: Int, seed: Int) -> Pair<Int, State> {{''')
rep('''  Pair(step_b(wb, ys), st2)''', '''  Pair(step_b(wb, ys, seed), st2)''')
rep('''        let Pair(nt, st2) = step(wa, wb, st, t, pos)''', '''        let Pair(nt, st2) = step(wa, wb, st, t, pos, seed_for(pos))''')
rep('''for p in range(im.CTX):
    nt, st, _ = im.step(st, seq[p], p)
    states.append(st)''', '''def seed_for(p):
    return (p * 2654435761 + 12345) % 4294967296


for p in range(im.CTX):
    _, st, lg = im.step(st, seq[p], p)
    nt = im.sample(lg, seed_for(p))
    states.append(st)''')
rep('''    nt, st_next, _ = im.step(states[p], seq[p], p)
    return (f"test {name}() {{\\n  step(rt(weights_a(), 1), rt(weights_b(), 1), rt({state_lit(states[p])}, 1), {seq[p]}, {p}) == "''',
    '''    _, st_next, lg = im.step(states[p], seq[p], p)
    nt = im.sample(lg, seed_for(p))
    return (f"test {name}() {{\\n  step(rt(weights_a(), 1), rt(weights_b(), 1), rt({state_lit(states[p])}, 1), {seq[p]}, {p}, {seed_for(p)}) == "''')
rep('''nt, st_next, _ = im.step(states[P], seq[P], P)
ys = im.step.last_y''', '''_, st_next, lg = im.step(states[P], seq[P], P)
ys = im.step.last_y
nt = im.sample(lg, seed_for(P))''')
rep('''step_b(rt(weights_b(), 1), rt({lst(ys)}, 1)) == {nt}''', '''step_b(rt(weights_b(), 1), rt({lst(ys)}, 1), {seed_for(P)}) == {nt}''')
open('gen_aiken_live.py', 'w', encoding='utf-8').write(s)
print('ok')
