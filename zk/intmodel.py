"""The exact integer model that the circuit proves. Weights are integers in [-31, 31] (6 bits).

Per layer and token:
  h   = floor(X * c / 2^K + 1/2),  c = floor(2^(K+4) / R),  R = isqrt(sum(X^2) / D) + 1      (16 = 1.0)
  z   = [h, h of the previous token, 16];   a, b, q, k, v = In z
  S  <- S - floor(S / 2^j) + k v^T                                                       (head j fades by 1/2^j)
  X  <- X + mg * Out_g (a * b) + sum_j mo_j * Out_j (q_j S_j)
Choosing a word: a group from 32 scores, then a word in it from 32 scores. For each, scores become table weights
and a 16-bit random number picks from them.
"""
import json, math, sys
import numpy as np
LUT = [int(round(255 * math.exp(-d / 16))) for d in range(128)]
LUT[100:] = [0] * 28
SMP = 12                                                    # bits dropped when turning score gaps into table steps


class Int:
    def __init__(s, path="quant.npz"):
        z = np.load(path); s.meta = json.loads(str(z["meta"])); s.__dict__.update(s.meta)
        s.emb, s.group, s.word = (z[k].astype(np.int64) for k in ("emb", "group", "word"))
        s.inp, s.out = ([z[f"{n}{l}"].astype(np.int64) for l in range(s.L)] for n in ("in", "out"))
        s.N = s.H * s.KD

    def start(s):
        return [[np.zeros(s.D, np.int64), np.zeros((s.H, s.KD, s.KD), object)] for _ in range(s.L)]

    def norm(s, X, K):
        R = math.isqrt(sum(int(v) ** 2 for v in X) // s.D) + 1
        c = (1 << (K + 4)) // R
        return np.array([(int(v) * c + (1 << (K - 1))) >> K for v in X], np.int64), R, c

    def step(s, state, tok, trace=None):
        """read one token: returns (new state, final features)"""
        X = s.emb[tok].astype(object) * s.me; new = []
        for l in range(s.L):
            h, R, c = s.norm(X, s.K[l])
            a, b, q, k, v = np.split(s.inp[l] @ np.concatenate([h, state[l][0], [16]]), np.cumsum([s.HID, s.HID, s.N, s.N]))
            S = state[l][1].copy(); q, k, v = (y.reshape(s.H, s.KD).astype(object) for y in (q, k, v))
            o = []
            for i in range(s.H):
                S[i] = S[i] - (S[i] >> s.fade[i]) + np.outer(k[i], v[i])
                o.append(q[i] @ S[i] * s.mo[l][i])
            X0 = X
            X = X + (s.out[l][:, :s.HID] @ (a * b)).astype(object) * s.mg[l] + s.out[l][:, s.HID:].astype(object) @ np.concatenate(o)
            new.append([h, S])
            if trace is not None: trace.append((max(abs(int(v)) for v in X0), R, c, max(abs(int(v)) for v in S.ravel())))
        h, R, c = s.norm(X, s.K[s.L])
        if trace is not None: trace.append((max(abs(int(v)) for v in X), R, c, 0))
        return new, np.concatenate([h, [16]])

    def scores(s, f, g=None):
        return (s.group if g is None else s.word[32 * g:32 * g + 32]) @ f

    def weigh(s, lg, m):
        top = int(lg.max()); return [LUT[d] if d < 128 else 0 for d in ((top - int(x)) * m >> SMP for x in lg)]

    def pick(s, lg, m, u):
        es = s.weigh(lg, m); r = u * sum(es) >> 16; acc = 0
        for i, e in enumerate(es):
            acc += e
            if r < acc: return i

    def choose(s, f, ug, uw):
        g = s.pick(s.scores(f), s.mtg, ug); return 32 * g + s.pick(s.scores(f, g), s.mtw, uw)


def quantise(ckpt, temp=.6):
    import torch
    ck = torch.load(ckpt, map_location="cpu"); c, m = ck["c"], ck["m"]
    def q(n): w = m[n].double().numpy(); s = np.abs(w).max() / 31; return np.floor(w / s + .5).astype(np.int8), s
    L, H = c["L"], c["H"]; fade = [min(j, c["FADE"]) for j in range(1, H + 1)]
    emb, se = q("emb"); grp, sg = q("group"); wrd, sw = q("word"); ins, outs = zip(*[(q(f"layers.{l}.inp"), q(f"layers.{l}.out")) for l in range(L)])
    al = [i[1] / 16 for i in ins]                            # real value of one unit of a, b, q, k, v
    ro = [[outs[l][1] * al[l] ** 3 / 2 ** j for j in fade] for l in range(L)]
    unit = min(map(min, ro)) / 12                            # real value of one unit of X
    meta = dict(D=c["D"], L=L, H=H, KD=c["K"], HID=c["HID"], V=c["V"], fade=fade, me=round(se / unit), mo=[[round(x / unit) for x in r] for r in ro],
                mg=[round(outs[l][1] * al[l] ** 2 / unit) for l in range(L)], K=[64] * (L + 1), mtg=round(sg / temp * (1 << SMP)), mtw=round(sw / temp * (1 << SMP)), sg=sg / 16, sw=sw / 16, trained_steps=ck["step"])
    arr = dict(emb=emb, group=grp, word=wrd, **{f"in{l}": ins[l][0] for l in range(L)}, **{f"out{l}": outs[l][0] for l in range(L)})
    np.savez("quant.npz", meta=json.dumps(meta), **arr)
    # ranges actually seen on held-out stories decide the rounding constants and range checks
    held = np.load("tokens.npz")["held"]; I = Int(); tr = []
    for r in held[500:516]:
        st = I.start()
        for t in r[:150]:
            if t < 0: break
            st, _ = I.step(st, int(t), one := []); tr.append(one)
    R = [[t[l][1] for t in tr] for l in range(L + 1)]
    meta["K"] = [int(np.median([math.log2(x) for x in r])) - 4 + 9 for r in R]      # c is about 2^9
    meta["XB"] = [max(t[l][0] for t in tr).bit_length() + 4 for l in range(L + 1)]   # headroom of 16x
    meta["SB"] = [max(t[l][3] for t in tr).bit_length() + 4 for l in range(L)]       # signed, headroom of 8x
    np.savez("quant.npz", meta=json.dumps(meta), **arr)
    print({k: meta[k] for k in ("me", "mg", "mo", "K", "XB", "SB", "mtg", "mtw")})


def check(part, parts):
    """held-out loss of the integer model, per token"""
    I = Int(); held = np.load("tokens.npz")["held"] if __import__("os").path.exists("tokens.npz") else np.load("held_sample.npy"); tot = n = 0
    for r in held[part:40:parts]:
        st = I.start(); r = [int(t) for t in r if t >= 0][:120]
        for t, y in zip(r, r[1:]):
            st, f = I.step(st, t)
            for lg, sc, i in ((I.scores(f), I.sg, y // 32), (I.scores(f, y // 32), I.sw, y % 32)):
                z = lg * sc; z = z - z.max(); tot += math.log(np.exp(z).sum()) - z[i]
            n += 1
    json.dump([tot, n], open(f"check{part}.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "check": check(int(sys.argv[2]), int(sys.argv[3]))
    else: quantise(sys.argv[1])
