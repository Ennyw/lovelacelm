p='gen_aiken_simd.py'; s=open(p,encoding='utf-8').read()
def rep(a,b,count=1):
    global s
    assert a in s, a[:80]
    s=s.replace(a,b) if count==0 else s.replace(a,b,count)
rep('"""Split generator: onchain_ai/lib/lovelace_split.ak','"""SIMD generator: onchain_ai/lib/lovelace_simd.ak (bulk requantisation on whole products)')
rep('    g = "A" if name in A_FIELDS else "B"','    g = "A" if name.split("_")[0] in A_FIELDS else "B"')
rep('''for i, c in enumerate(W2C):
    add(f"w2_{i}", slots_int(c), "Int")
''','''for i, c in enumerate(W2C):
    add(f"w2_{i}", slots_int(c), "Int")

OFF22 = 1 << 22
def addk(name, mat, cols, off, m, in_max):
    """bulk-correction constants: K0 = sum_r (2^22 - off*rowsum_r - cols*128*off) at target slots, K1 = 128 at target slots"""
    k0 = k1 = 0
    for r, row in enumerate(mat):
        t = r * cols + cols - 1
        k0 += (OFF22 - off * sum(row) - cols * 128 * off) << (32 * t)
        k1 += 128 << (32 * t)
    # overflow safety: every slot (target or junk) must stay below 2^32 after scaling
    worst_junk = 255 * (in_max + off) * cols * (m or 1)
    worst_target = (2 * OFF22) * (m or 1)
    assert worst_junk < 2**32 and worst_target < 2**32, (name, worst_junk, worst_target)
    assert 127 * (in_max + abs(off - off)) * cols < OFF22 or 127 * in_max * cols < OFF22, name
    add(name + "_k0", str(k0), "Int")
    add(name + "_k1", str(k1), "Int")

for nm in ("wq", "wk", "wv"):
    addk(nm, MATS[nm], D, 256, M[nm[1]], 255)
addk("wo", MATS["wo"], D, 256, M["o"], 127)
addk("wh", MATS["wh"], D, 256, None, 255)
for i, c in enumerate(W1C):
    addk(f"w1_{i}", c, D, 256, M["u"], 255)
for i, c in enumerate(W2C):
    addk(f"w2_{i}", c, HID, 0, M["d"], 255)
''')
rep('''def pack(prefix, names):
    """pack vector (offset 256, t0 highest slot) and its sum"""
    let(f"{prefix}b", horner([f"{n} + 256" for n in names]))''','''def pack(prefix, names, off=256):
    """pack vector (t0 highest slot) and its sum"""
    let(f"{prefix}b", horner([f"{n} + {off}" if off else n for n in names]))''')
rep('''def matmul(pname, wfield, rows, cols, inprefix):
    let(pname, f"builtin.integer_to_bytearray(False, {(rows * cols + cols) * 4}, "
               f"w.{wfield} * {inprefix}b)")''','''def matmul(pname, wfield, rows, cols, inprefix, m):
    """ONE multiply for the layer, then bulk correction + rescale of every output slot at once"""
    expr = f"w.{wfield} * {inprefix}b + w.{wfield}_k0 - {inprefix}s * w.{wfield}_k1"
    if m:
        expr = f"( {expr} ) * {m}"
    let(pname, f"builtin.integer_to_bytearray(False, {(rows * cols + cols) * 4}, {expr})")


def hi16(pname, r, cols):
    t = r * cols + cols - 1
    return f"builtin.index_bytearray({pname}, {4 * t + 2}) + 256 * builtin.index_bytearray({pname}, {4 * t + 3})"


def lo24(pname, r, cols):
    t = r * cols + cols - 1
    return (f"builtin.index_bytearray({pname}, {4 * t}) + 256 * builtin.index_bytearray({pname}, {4 * t + 1})"
            f" + 65536 * builtin.index_bytearray({pname}, {4 * t + 2})")''')
rep('''let("hc", f"128 * hs + {D * 32768}")
''','')
rep('''    matmul(f"p{nm}", "w" + nm, D, D, "h")
    for r in range(D):
        let(f"{nm}{r}", f"clip(( {raw('p' + nm, r, D, sum(mat[r]), 'hc')} ) * {M[nm]} / {SP}, {lo}, {hi})")''','''    matmul(f"p{nm}", "w" + nm, D, D, "h", M[nm])
    for r in range(D):
        let(f"{nm}{r}", f"clip({hi16('p' + nm, r, D)} - {64 * M[nm]}, {lo}, {hi})")''')
rep('''let("oc", f"128 * os + {D * 32768}")
matmul("po", "wo", D, D, "o")
for i in range(D):
    let(f"y{i}", f"x{i} + ( {raw('po', i, D, sum(MATS['wo'][i]), 'oc')} ) * {M['o']} / {SP}")''','''matmul("po", "wo", D, D, "o", M["o"])
for i in range(D):
    let(f"y{i}", f"x{i} + {hi16('po', i, D)} - {64 * M['o']}")''')
rep('''let("gc", f"128 * gs + {D * 32768}")
''','')
rep('''    matmul(f"p1_{ci}", f"w1_{ci}", len(c), D, "g")
    for rr in range(len(c)):
        let(f"u{r0 + rr}", f"clip(( {raw(f'p1_{ci}', rr, D, sum(c[rr]), 'gc')} ) * {M['u']} / {SP}, 0, 255)")''','''    matmul(f"p1_{ci}", f"w1_{ci}", len(c), D, "g", M["u"])
    for rr in range(len(c)):
        let(f"u{r0 + rr}", f"clip({hi16(f'p1_{ci}', rr, D)} - {64 * M['u']}, 0, 255)")''')
rep('''pack("u", [f"u{i}" for i in range(HID)])
let("uc", f"128 * us + {HID * 32768}")''','''pack("u", [f"u{i}" for i in range(HID)], off=0)''')
rep('''    matmul(f"p2_{ci}", f"w2_{ci}", len(c), HID, "u")
    for rr in range(len(c)):
        i = r0 + rr
        let(f"z{i}", f"y{i} + ( {raw(f'p2_{ci}', rr, HID, sum(c[rr]), 'uc')} ) * {M['d']} / {SP}")''','''    matmul(f"p2_{ci}", f"w2_{ci}", len(c), HID, "u", M["d"])
    for rr in range(len(c)):
        i = r0 + rr
        let(f"z{i}", f"y{i} + {hi16(f'p2_{ci}', rr, HID)} - {64 * M['d']}")''')
rep('''let("fc", f"128 * fs + {D * 32768}")
matmul("pl", "wh", V, D, "f")
let("logits", "[" + ", ".join(raw("pl", r, D, sum(MATS["wh"][r]), "fc") for r in range(V)) + "]")''','''matmul("pl", "wh", V, D, "f", None)
let("logits", "[" + ", ".join(lo24("pl", r, D) for r in range(V)) + "]")''')
rep('lovelace_split.ak','lovelace_simd.ak',0)
rep('split_','simd_',0)
open(p,'w',encoding='utf-8').write(s)
print('patched')
