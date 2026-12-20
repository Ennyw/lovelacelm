p='gen_aiken_split.py'; s=open(p,encoding='utf-8').read()
def rep(a,b,count=1):
    global s
    assert s.count(a)>=1, a[:70]
    s=s.replace(a,b) if count==0 else s.replace(a,b,count)
rep('"""Optimised generator: onchain_ai/lib/lovelace_opt2.ak.','"""Split generator: onchain_ai/lib/lovelace_split.ak (half A: attention, half B: MLP + output).')
rep('''fields, values = [], []
def add(name, val, typ="ByteArray"):
    fields.append(f"  {name}: {typ},")
    values.append(f"    {name}: {val},")''','''fields, values = {"A": [], "B": []}, {"A": [], "B": []}
A_FIELDS = {"tok", "pos", "lut", "wq", "wk", "wv", "wo"}
def add(name, val, typ="ByteArray"):
    g = "A" if name in A_FIELDS else "B"
    fields[g].append(f"  {name}: {typ},")
    values[g].append(f"    {name}: {val},")''')
rep('# --- MLP ---\n','SPLIT = len(L)\n# --- MLP ---\n')
rep('body = "\\n".join(L)\n','body_a = "\\n".join(L[:SPLIT])\nbody_b = "\\n".join(L[SPLIT:])\nYS = ", ".join(f"y{i}" for i in range(D))\n')
rep('''pub type Weights {{
{chr(10).join(fields)}
}}''','''pub type WeightsA {{
{chr(10).join(fields["A"])}
}}

pub type WeightsB {{
{chr(10).join(fields["B"])}
}}''')
rep('''pub fn weights() -> Weights {{
  Weights {{
{chr(10).join(values)}
  }}
}}''','''pub fn weights_a() -> WeightsA {{
  WeightsA {{
{chr(10).join(values["A"])}
  }}
}}

pub fn weights_b() -> WeightsB {{
  WeightsB {{
{chr(10).join(values["B"])}
  }}
}}''')
rep('''pub fn step(w: Weights, st: State, tok: Int, pos: Int) -> Pair<Int, State> {{
{body}
  Pair(argmax(logits, 0, 0, -1000000000000), State {{ k0: kb0, ks0: ksb0, v0: vb0, k1: kb1, ks1: ksb1, v1: vb1 }})
}}''','''/// Half A: embedding, KV-cache update, attention, output projection -> residual vector y + new cache.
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
}}''')
rep('fn generate(w: Weights, st: State,','pub fn generate(wa: WeightsA, wb: WeightsB, st: State,')
rep('let Pair(nt, st2) = step(w, st, t, pos)','let Pair(nt, st2) = step(wa, wb, st, t, pos)')
rep('generate(w, st2, [nt], pos + 1, n - 1)','generate(wa, wb, st2, [nt], pos + 1, n - 1)')
rep('generate(w, st2, rest, pos + 1, n)','generate(wa, wb, st2, rest, pos + 1, n)')
rep('fn empty() -> State','pub fn empty() -> State')
rep('step(rt(weights(), 1), rt({state_lit(states[p])}, 1)','step(rt(weights_a(), 1), rt(weights_b(), 1), rt({state_lit(states[p])}, 1)')
rep('generate(rt(weights(), 1), empty(),','generate(rt(weights_a(), 1), rt(weights_b(), 1), empty(),')
rep('opt2_','split_',0)
rep('''open("../onchain_ai/lib/lovelace_opt2.ak", "w", encoding="utf-8").write(code)
print("wrote lovelace_opt2.ak,", len(L), "let-bindings in step")''','''P = im.CTX - 1
nt, st_next, _ = im.step(states[P], seq[P], P)
ys = im.step.last_y
code += (f"\\ntest split_half_a_last() {{\\n  let Pair(ys, st2) = step_a(rt(weights_a(), 1), rt({state_lit(states[P])}, 1), {seq[P]}, {P})\\n"
         f"  ys == {lst(ys)} && st2 == {state_lit(st_next)}\\n}}\\n")
code += f"\\ntest split_half_b_last() {{\\n  step_b(rt(weights_b(), 1), rt({lst(ys)}, 1)) == {nt}\\n}}\\n"
open("../onchain_ai/lib/lovelace_split.ak", "w", encoding="utf-8").write(code)
print("wrote lovelace_split.ak; half A lets:", SPLIT, "half B lets:", len(L) - SPLIT)''')
open(p,'w',encoding='utf-8').write(s)
print('patched')
