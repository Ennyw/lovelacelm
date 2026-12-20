"""The circuit: one Groth16 proof that the model reads and writes T tokens in a row (BLS12-381 scalar field).

Layout:  one | public inputs | start: the state before | token block x T (identical but for wire offsets) | end
Public inputs:
  0  tokens, 16 bits each: the last token already in the story, then the T new ones
  1  random numbers, 16 bits each, two per token (first 15)
  2  the rest of them, then T flags: 1 = the model must have chosen this token, 0 = it was given (a prompt)
  3  fingerprint of the model's memory before    4  and after
Prototype: not audited.
"""
import math, struct, sys
import numpy as np
from intmodel import Int, LUT, SMP
from poseidon import MDS, P, RC, RF, RP
T, NPUB = 14, 5
ABS, PREV = -2 ** 40, -2 ** 41                                      # id spaces: absolute, previous block, (>= 0) this block


class L:
    """a linear combination: its value, and (only while building) its terms"""
    __slots__ = ("v", "t")
    def __init__(s, v, t): s.v, s.t = v, t


class Circuit:
    def __init__(s, build): s.build, s.vals, s.cons = build, [], []
    def const(s, k): return L(k, {ABS: k} if s.build else None)
    def wire(s, v): s.vals.append(v); return L(v, {len(s.vals) - 1: 1} if s.build else None)
    def lin(s, terms, k=0):
        terms = list(terms); v = k + sum(a.v * c for a, c in terms)
        if not s.build: return L(v, None)
        o = {ABS: k} if k else {}
        for a, c in terms:
            for w, x in a.t.items(): o[w] = o.get(w, 0) + x * c
        return L(v, {w: x for w, x in o.items() if x})
    def eq(s, a, b, c, what=""):
        if (a.v * b.v - c.v) % P: raise ValueError(f"unsatisfied: {what}")
        if s.build: s.cons.append((a.t, b.t, c.t))
    def mul(s, a, b): w = s.wire(a.v * b.v); s.eq(a, b, w); return w
    def put(s, lc): w = s.wire(lc.v); s.zero(s.lin([(lc, 1), (w, -1)])); return w
    def zero(s, lc, what=""): s.eq(lc, s.const(1), s.const(0), what)
    def bit(s, v): b = s.wire(v); s.eq(b, s.lin([(b, 1)], -1), s.const(0), "bit"); return b
    def bits(s, lc, n, what="range"):
        v = lc.v; bs = [s.bit(v >> i & 1) for i in range(n)]
        s.zero(s.lin([(b, 1 << i) for i, b in enumerate(bs)] + [(lc, -1)]), what); return bs
    def onehot(s, i, n):
        bs = [s.bit(int(j == i)) for j in range(n)]; s.zero(s.lin([(b, 1) for b in bs], -1)); return bs
    def mat(s, W, xs, k=1):
        """integer matrix times wires"""
        vs = (W @ np.array([x.v for x in xs], object if max(abs(x.v) for x in xs) > 2 ** 40 else np.int64))
        if not s.build: return [L(int(v) * k, None) for v in vs]
        ids = [next(iter(x.t.items())) for x in xs]                 # each x is a single wire (or a constant)
        return [L(int(v) * k, {i: int(w) * c * k for w, (i, c) in zip(row, ids) if w}) for v, row in zip(vs, W)]

    def subsets(s, bs):
        out = [s.const(1)]
        for n, b in enumerate(bs):
            hi = [s.mul(o, b) if n else b for o in out]
            out = [s.lin([(o, 1), (h, -1)]) for o, h in zip(out, hi)] + hi
        return out
    def lut(s, bs):
        lo, hi = s.subsets(bs[:4]), s.subsets(bs[4:7]); rows = []
        for h in range(8):
            if any(LUT[16 * h:16 * h + 16]): rows.append((s.mul(s.lin((lo[i], LUT[16 * h + i]) for i in range(16)), hi[h]), 1))
        top = s.lin((b, 1) for b in bs[7:]); f = s.wire(int(top.v != 0)); inv = s.wire(pow(top.v, -1, P) if top.v else 0)
        s.eq(top, inv, f, "nonzero"); s.eq(top, s.lin([(f, -1)], 1), s.const(0), "nonzero")
        return s.mul(s.lin(rows), s.lin([(f, -1)], 1))

    def norm(s, X, K, XB):
        D = len(X); ss = s.lin((s.mul(x, x), 1) for x in X)
        t = s.wire(ss.v // D); s.bits(s.lin([(ss, 1), (t, -D)]), D.bit_length() - 1)
        r = s.wire(math.isqrt(t.v)); s.bits(r, XB, "norm size"); r2 = s.mul(r, r)
        s.bits(s.lin([(t, 1), (r2, -1)]), XB + 1); s.bits(s.lin([(r2, 1), (r, 2), (t, -1)]), XB + 1)
        R = s.lin([(r, 1)], 1); c = s.wire((1 << (K + 4)) // R.v); s.bits(c, 16, "norm scale")
        rem = s.lin([(s.mul(c, R), -1)], 1 << (K + 4)); s.bits(rem, XB); s.bits(s.lin([(r, 1), (rem, -1)]), XB)
        out = []
        for x in X:
            n = x.v * c.v + (1 << (K - 1)); h = s.wire(n >> K); s.bits(s.lin([(h, 1)], 256), 9)
            low = [s.bit(n >> i & 1) for i in range(K)]
            s.eq(x, c, s.lin([(h, 1 << K)] + [(b, 1 << i) for i, b in enumerate(low)], -(1 << (K - 1))), "norm round"); out.append(h)
        return out

    def choose(s, lg, m, nb, pick, u, live):
        """the one-hot `pick` is what random number u selects from these 32 scores (when live is 1)"""
        top = s.wire(max(x.v for x in lg)); sel = s.onehot(max(range(32), key=lambda i: lg[i].v), 32); es = []
        for x, o in zip(lg, sel):
            gap = s.lin([(top, 1), (x, -1)]); s.eq(o, gap, s.const(0), "top score")
            es.append(s.lut(s.bits(s.lin([(gap, m)]), nb, "score gap")[SMP:]))
        tot = s.lin((e, 1) for e in es); p = s.mul(u, tot); r = s.wire(p.v >> 16); s.bits(s.lin([(p, 1), (r, -65536)]), 16)
        acc, before = s.const(0), []
        for e, o in zip(es, pick): before.append((s.mul(o, acc), 1)); acc = s.lin([(acc, 1), (e, 1)])
        before = s.lin(before); chosen = s.lin((s.mul(o, e), 1) for o, e in zip(pick, es))
        s.bits(s.mul(live, s.lin([(r, 1), (before, -1)])), 14, "token is not the model's")
        s.bits(s.mul(live, s.lin([(before, 1), (chosen, 1), (r, -1)], -1)), 14, "token is not the model's")

    def sponge(s, xs):
        st = [s.const(0)] * 5
        mod = lambda l: L(l.v % P, {w: x % P for w, x in l.t.items() if x % P} if s.build else None)
        def m(a, b): w = s.wire(a.v * b.v % P); s.eq(a, b, w); return w
        for i in range(0, len(xs), 4):
            st = [st[0]] + [s.lin([(a, 1), (b, 1)]) for a, b in zip(st[1:], (xs[i:i + 4] + [s.const(0)] * 3)[:4])]
            for r in range(RF + RP):
                st = [s.lin([(a, 1)], RC[r * 5 + j]) for j, a in enumerate(st)]
                for j in range(5 if r < RF // 2 or r >= RF // 2 + RP else 1): y = m(st[j], st[j]); st[j] = m(m(y, y), st[j])
                st = [mod(s.lin(zip(st, row))) for row in MDS]
            st = [s.put_mod(a) for a in st]
        return st[1]
    def put_mod(s, a): w = s.wire(a.v % P); s.zero(s.lin([(a, 1), (w, -1)])); return w


def fields(c, I, st):
    """the model's memory, packed into field elements; st is per layer (h, S)"""
    out = []
    for l, (h, S) in enumerate(st):
        for vals, n, off in ((S, I.SB[l], 1 << (I.SB[l] - 1)), (h, 9, 256)):
            per = 253 // n
            for i in range(0, len(vals), per): out.append(c.lin(((v, 1 << (n * j)) for j, v in enumerate(vals[i:i + per])), sum(off << (n * j) for j in range(len(vals[i:i + per])))))
    return out


flat = lambda st: [([int(x) for x in h], [int(x) for x in S.ravel()]) for h, S in st]


def fingerprint(I, st):
    c = Circuit(False); return c.sponge(fields(c, I, [([c.const(x) for x in h], [c.const(x) for x in S]) for h, S in flat(st)])).v


class Iface:
    """wires one block hands to the next, always the first wires of a block"""
    def __init__(s, c, I, tok, st, ug, uw, live):
        s.tok, s.ug, s.uw, s.live = (c.wire(x) for x in (tok, ug, uw, live)); s.oh = [c.wire(int(i == tok)) for i in range(I.V)]
        s.st = [([c.wire(x) for x in h], [c.wire(x) for x in S]) for h, S in flat(st)]
    def seen_from_next(s):
        r = object.__new__(Iface); f = lambda w: L(w.v, {PREV + next(iter(w.t)): 1} if w.t is not None else None)
        r.tok, r.oh, r.st = f(s.tok), [f(w) for w in s.oh], [([f(w) for w in h], [f(w) for w in S]) for h, S in s.st]; return r


def name_token(c, I, it):
    g, w = c.onehot(it.tok.v // 32, 32), c.onehot(it.tok.v % 32, 32)
    c.zero(c.lin([(b, 32 * i) for i, b in enumerate(g)] + [(b, i) for i, b in enumerate(w)] + [(it.tok, -1)]))
    for i in range(I.V): c.eq(g[i // 32], w[i % 32], it.oh[i], "one-hot")
    return g, w


def token_block(c, I, prev, tok, st_after, ug, uw, live, bad=None):
    """read prev's token, update the memory, and check that `tok` is what the model writes next"""
    it = Iface(c, I, tok, st_after, ug, uw, live); c.eq(it.live, c.lin([(it.live, 1)], -1), c.const(0))
    if bad: bad(c)
    g, w = name_token(c, I, it); one16 = c.const(16)
    X = [c.put(c.lin(((prev.oh[t], int(I.emb[t, d]) * I.me) for t in range(I.V) if I.emb[t, d]) if c.build else [(prev.oh[prev.tok.v], int(I.emb[prev.tok.v, d]) * I.me)])) for d in range(I.D)]
    for l in range(I.L):
        h = c.norm(X, I.K[l], I.XB[l])
        for a, b in zip(h, it.st[l][0]): c.zero(c.lin([(a, 1), (b, -1)]), "memory h")
        y = c.mat(I.inp[l], h + prev.st[l][0] + [one16]); H, N = I.HID, I.N
        G = [c.mul(a, b) for a, b in zip(y[:H], y[H:2 * H])]; q, k, v = ([c.put(x) for x in y[2 * H + i * N:2 * H + (i + 1) * N]] for i in range(3)); o = []
        for hd in range(I.H):
            j, S0, S1 = I.fade[hd], prev.st[l][1], it.st[l][1]; inv = pow(1 << j, -1, P)
            for a in range(I.KD):
                for b in range(I.KD):
                    i = (hd * I.KD + a) * I.KD + b; rem = [c.bit(S0[i].v >> n & 1) for n in range(j)]
                    u = L(S0[i].v >> j, c.lin([(S0[i], inv)] + [(r, -(1 << n) * inv) for n, r in enumerate(rem)]).t)
                    c.eq(k[hd * I.KD + a], v[hd * I.KD + b], c.lin([(S1[i], 1), (S0[i], -1), (u, 1)]), "memory S")
            for b in range(I.KD): o.append(c.put(c.lin((c.mul(q[hd * I.KD + a], S1[(hd * I.KD + a) * I.KD + b]), I.mo[l][hd]) for a in range(I.KD))))
        mlp, att = c.mat(I.out[l][:, :H], G, I.mg[l]), c.mat(I.out[l][:, H:], o)
        X = [c.put(c.lin([(x, 1), (a, 1), (b, 1)])) for x, a, b in zip(X, mlp, att)]
    f = c.norm(X, I.K[I.L], I.XB[I.L]) + [one16]
    nb = lambda W, m: int(2 * 256 * np.abs(W).sum(1).max() * m).bit_length()
    c.choose(c.mat(I.group, f), I.mtg, nb(I.group, I.mtg), g, it.ug, it.live)
    rows = [c.mat(I.word[32 * a:32 * a + 32], f) for a in range(32)] if c.build else {tok // 32: c.mat(I.word[tok // 32 * 32:][:32], f)}
    lw = [c.lin((c.mul(g[a], rows[a][b] if a in rows or c.build else c.const(0)), 1) for a in range(32)) for b in range(32)] if not c.build else [c.lin((c.mul(g[a], rows[a][b]), 1) for a in range(32)) for b in range(32)]
    c.choose(lw, I.mtw, nb(I.word, I.mtw), w, it.uw, it.live)
    return it


class Run:
    """everything that happens in one proof"""
    def __init__(s, I, state, last, rand, given=()):
        s.I, s.last, s.rand = I, last, rand; s.states, s.toks, s.live = [state], [], []
        for i in range(T):
            st, f = I.step(s.states[-1], s.toks[-1] if i else last); s.states.append(st)
            s.live.append(int(i >= len(given))); s.toks.append(given[i] if i < len(given) else I.choose(f, rand[2 * i], rand[2 * i + 1]))
        s.fp = [fingerprint(I, s.states[0]), fingerprint(I, s.states[-1])]
    def pubs(s):
        pk = lambda xs, n=16: sum(x << (n * i) for i, x in enumerate(xs))
        return [pk([s.last] + s.toks), pk(s.rand[:15]), pk(s.rand[15:]) + (pk(s.live, 1) << (16 * (2 * T - 15))), *s.fp]


def start_block(c, I, run):
    it = Iface(c, I, run.last, run.states[0], 0, 0, 0); name_token(c, I, it)
    for l, (h, S) in enumerate(it.st):
        for x in h: c.bits(c.lin([(x, 1)], 256), 9)
        for x in S: c.bits(c.lin([(x, 1)], 1 << (I.SB[l] - 1)), I.SB[l], "memory range")
    c.zero(c.lin([(c.sponge(fields(c, I, it.st)), 1), (L(run.pubs()[3], {ABS + 4: 1}), -1)]), "old fingerprint"); return it


def end_block(c, I, run, last_it, firsts):
    """firsts: per block (incl. start) the (tok, ug, uw, live) wires, as absolute wires"""
    pub = run.pubs(); P_ = lambda i: L(pub[i], {ABS + 1 + i: 1})
    for l, (_, S) in enumerate(last_it.st):
        for x in S: c.bits(c.lin([(x, 1)], 1 << (I.SB[l] - 1)), I.SB[l], "memory range")
    c.zero(c.lin([(c.sponge(fields(c, I, last_it.st)), 1), (P_(4), -1)]), "new fingerprint")
    rnd = [x for f in firsts[1:] for x in (f[1], f[2])]
    for x in rnd: c.bits(x, 16)
    c.zero(c.lin([(f[0], 1 << (16 * i)) for i, f in enumerate(firsts)] + [(P_(0), -1)]), "tokens")
    c.zero(c.lin([(x, 1 << (16 * i)) for i, x in enumerate(rnd[:15])] + [(P_(1), -1)]), "random numbers")
    c.zero(c.lin([(x, 1 << (16 * i)) for i, x in enumerate(rnd[15:])] + [(f[3], 1 << (16 * (2 * T - 15) + i)) for i, f in enumerate(firsts[1:])] + [(P_(2), -1)]), "random numbers")


def witness(I, run, build=False):
    """values of every wire by block; with build=True also the constraints of: start, one token, end"""
    blocks, its = [], []
    for i in range(-1, T):
        c = Circuit(build and i < 1)
        if i < 0: it = start_block(c, I, run)
        else: it = token_block(c, I, (its[-1].seen_from_next()), run.toks[i], run.states[i + 1], run.rand[2 * i], run.rand[2 * i + 1], run.live[i])
        blocks.append(c); its.append(it)
    starts = [1 + NPUB]
    for b in blocks: starts.append(starts[-1] + len(b.vals))
    ab = lambda i, n, v: L(v, {ABS + starts[i] + n: 1} if build else None)
    firsts = [[ab(i, n, getattr(it, nm).v) for n, nm in enumerate(("tok", "ug", "uw", "live"))] for i, it in enumerate(its)]
    e = Circuit(build); last = object.__new__(Iface); n = 4 + I.V; last.st = []
    for h, S in its[-1].st:
        last.st.append(([ab(T, n + i, x.v) for i, x in enumerate(h)], [ab(T, n + len(h) + i, x.v) for i, x in enumerate(S)])); n += len(h) + len(S)
    end_block(e, I, run, last, firsts); return blocks + [e], starts


def wtns(path, run, blocks):
    vals = [1] + run.pubs() + [v for b in blocks for v in b.vals]
    with open(path, "wb") as f:
        f.write(b"wtns" + struct.pack("<II", 2, 2) + struct.pack("<IQI", 1, 40, 32) + P.to_bytes(32, "little") + struct.pack("<I", len(vals)) + struct.pack("<IQ", 2, 32 * len(vals)))
        f.write(b"".join((v % P).to_bytes(32, "little") for v in vals))
    return vals


def r1cs(path, blocks, starts):
    """stamp the token block out T times; returns (constraints, wires, terms)"""
    def pack(cons):
        out, pos, kind, ids, at, cache = [], [], [], [], 0, {}
        for con in cons:
            for lc in con:
                lc = {w: x for w, x in lc.items() if x % P}; out.append(struct.pack("<I", len(lc))); at += 4
                for w, x in lc.items():
                    b = cache.get(x)
                    if b is None: b = cache[x] = b"\0\0\0\0" + (x % P).to_bytes(32, "little")
                    out.append(b); pos.append(at); at += 36
                    k = 1 if w >= 0 else 0 if w >= ABS else 2; kind.append(k); ids.append(w if k == 1 else w - ABS if k == 0 else w - PREV)
        return np.frombuffer(b"".join(out), np.uint8).copy(), np.array(pos), np.array(kind), np.array(ids)
    n = starts[-1] + len(blocks[-1].vals); start, tok, end = blocks[0], blocks[1], blocks[-1]
    ncon = len(start.cons) + T * len(tok.cons) + len(end.cons); terms = 0; parts = []
    with open(path, "wb") as f:
        f.write(b"r1cs" + struct.pack("<II", 1, 3) + struct.pack("<IQ", 1, 64) + struct.pack("<I", 32) + P.to_bytes(32, "little") + struct.pack("<IIIIQI", n, 0, NPUB, n - 1 - NPUB, n, ncon))
        f.write(struct.pack("<I", 2)); hole = f.tell(); f.write(struct.pack("<Q", 0)); size = 0
        for cons, places in ((start.cons, [0]), (tok.cons, range(1, T + 1)), (end.cons, [T + 1])):
            buf, pos, kind, ids = pack(cons)
            for i in places:
                v = (ids + np.where(kind == 1, starts[i], np.where(kind == 2, starts[i - 1], 0))).astype("<u4").view(np.uint8).reshape(-1, 4)
                for b in range(4): buf[pos + b] = v[:, b]
                f.write(buf.tobytes()); size += len(buf); terms += len(pos)
        f.write(struct.pack("<IQ", 3, 8 * n)); f.write(np.arange(n, dtype="<u8").tobytes()); f.seek(hole); f.write(struct.pack("<Q", size))
    return ncon, n, terms
