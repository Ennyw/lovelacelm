s = open('gen_aiken_live.py', encoding='utf-8').read()
def rep(a, b):
    global s
    assert a in s, a[:90]
    s = s.replace(a, b, 1)
rep('''    return exprs
''', '''    return exprs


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
        prev = f"{a0}{ci - 1}, {a1}{ci - 1}" if ci else ("0, 0" if fn == "relu_rows" else "0, -1000000000000")
        let(f"Pair({a0}{ci}, {a1}{ci})", f"{fn}(p{f}, rs_{nm}, {c0}, 0, {len(c)}, {corr}, {prev})")
    return f"{a0}{ci}", f"{a1}{ci}"
''')
rep('''ex = matrows("w1", im.W1.tolist(), D, "g", "gc")
for r in range(HID):
    let(f"u{r}", f"clip(( {ex[r]} ) * {M['u']} / {SP}, 0, 255)")''',
'''ub, us = looprows("w1", im.W1.tolist(), D, "g", "gc", "relu_rows", ("ub_", "us_"))''')
rep('''pack("u", [f"u{i}" for i in range(HID)])
''', '''let("ub", ub)
let("us", us)
''')
rep('''ex = matrows("wh", MATS["wh"], D, "f", "fc")
let("logits", "[" + ", ".join(ex) + "]")''',
'''bi, bv = looprows("wh", MATS["wh"], D, "f", "fc", "argmax_rows", ("bi_", "bv_"))
let("best", bi)''')
rep('''  argmax(logits, 0, 0, -1000000000000)
}}''', '''  best
}}''')
rep('''fn argmax(xs: List<Int>''', '''fn relu_rows(p: ByteArray, rs: ByteArray, r: Int, rr: Int, n: Int, corr: Int, ub: Int, us: Int) -> Pair<Int, Int> {{
  if rr == n {{
    Pair(ub, us)
  }} else {{
    let raw = coeff(p, rr * {D} + {D - 1}) - 256 * ( builtin.index_bytearray(rs, 2 * r) + 256 * builtin.index_bytearray(rs, 2 * r + 1) - 8192 ) - corr
    let u = clip(raw * {M["u"]} / {SP}, 0, 255)
    relu_rows(p, rs, r + 1, rr + 1, n, corr, ub * {S32} + u + 256, us + u)
  }}
}}

// greedy decode: first maximum wins (strict >), carried across chunks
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
}}

fn argmax(xs: List<Int>''')
rep('''fn rt(x: a, n: Int) -> a {{''', '''{chr(10).join(CONSTS)}

fn rt(x: a, n: Int) -> a {{''')
open('gen_aiken_live.py', 'w', encoding='utf-8').write(s)
print('ok')
