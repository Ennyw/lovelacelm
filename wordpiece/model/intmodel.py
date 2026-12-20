"""Integer-only LovelaceLM: quantise weights, define the exact on-chain arithmetic, check quality.

Every operation here is mirrored one-to-one by the generated Aiken code (gen_aiken.py):
floor division, isqrt via Newton, LUT softmax, clipping, argmax (first max wins).
Run: python intmodel.py
"""
import json, math
import numpy as np
import os
TEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "model", "shakespeare.txt")  # shared training text

S = 16                    # fixed-point shift for rescaling
SP = 1 << S
X0 = 256                  # input offset used by the packed big-integer trick (inputs in [-255, 255])
LUT = [int(round(255 * math.exp(-d / 16))) for d in range(256)]  # exp table, 1/16-logit resolution

J = json.load(open("weights.json"))
CH, D, H, CTX, HID = J["chars"], J["D"], J["H"], J["CTX"], J["HID"]
HD = D // H
W = {k: np.array(v, dtype=np.float64) for k, v in J["weights"].items()}
V = len(CH)


# ---------- float reference (numpy) ----------
def frms(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)


def float_forward(idx, collect=None):
    T = len(idx)
    x = W["tok"][idx] + W["pos"][:T]
    h = frms(x)
    q, k, v = h @ W["wq.weight"].T, h @ W["wk.weight"].T, h @ W["wv.weight"].T
    o = np.zeros((T, D))
    for hh in range(H):
        sl = slice(hh * HD, (hh + 1) * HD)
        att = q[:, sl] @ k[:, sl].T / math.sqrt(HD)
        att = np.where(np.triu(np.ones((T, T)), 1) > 0, -np.inf, att)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o[:, sl] = att @ v[:, sl]
    x = x + o @ W["wo.weight"].T
    u = np.maximum(frms(x) @ W["w1.weight"].T, 0)
    x = x + u @ W["w2.weight"].T
    if collect is not None:
        for name, arr in (("q", q), ("k", k), ("v", v), ("u", u), ("o", o)):
            collect.setdefault(name, []).append(np.abs(arr).ravel())
    return frms(x) @ W["head.weight"].T


# ---------- quantisation ----------
text = open(TEXT, encoding="utf-8").read().lower()
from bpe import encode
MERGES = J["merges"]
data = np.array(encode(text, CH, MERGES))
val = data[int(0.9 * len(data)):]
rng = np.random.default_rng(0)

acts = {}
for i in rng.integers(0, len(val) - CTX - 1, 200):
    float_forward(val[i:i + CTX], acts)
amax = {k: float(np.percentile(np.concatenate(v), 99.9)) for k, v in acts.items()}


def qmat(m, lim=127):
    s = float(np.abs(m).max()) / lim
    return np.clip(np.round(m / s), -lim, lim).astype(np.int64), s


s_e = max(np.abs(W["tok"]).max(), np.abs(W["pos"]).max()) / 127
TOK = np.clip(np.round(W["tok"] / s_e), -127, 127).astype(np.int64)
POS = np.clip(np.round(W["pos"] / s_e), -127, 127).astype(np.int64)
WQ, s_wq = qmat(W["wq.weight"])
WK, s_wk = qmat(W["wk.weight"])
WV, s_wv = qmat(W["wv.weight"])
WO, s_wo = qmat(W["wo.weight"])
W1, s_w1 = qmat(W["w1.weight"])
W2, s_w2 = qmat(W["w2.weight"])
WH, s_wh = qmat(W["head.weight"])
s_q, s_k, s_v, s_u = amax["q"] / 255, amax["k"] / 127, amax["v"] / 127, amax["u"] / 255


def mult(ratio):
    return int(round(ratio * SP))


M = {
    "q": mult(s_wq / 64 / s_q), "k": mult(s_wk / 64 / s_k), "v": mult(s_wv / 64 / s_v),
    "lut": mult(4 * s_q * s_k),            # q.k/sqrt(16) logits, LUT has 16 steps per logit
    "o": mult(s_v * s_wo / s_e), "u": mult(s_w1 / 64 / s_u), "d": mult(s_u * s_w2 / s_e),
}


# ---------- exact integer arithmetic (mirrored in Aiken) ----------
def clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def scale(raw, m):
    return raw * m // SP


def norm(x):
    rms = math.isqrt(sum(v * v for v in x) // D) + 1
    return [clip(v * 64 // rms, -255, 255) for v in x]


def mv(Wint, xs):
    return [sum(int(w) * x for w, x in zip(row, xs)) for row in Wint]


def step(state, tok, pos):
    """One generated character. state: per head (k_rows, v_rows). Returns (next_tok, new_state)."""
    x = [int(TOK[tok][i] + POS[pos][i]) for i in range(D)]
    h = norm(x)
    q = [clip(scale(r, M["q"]), -255, 255) for r in mv(WQ, h)]
    k = [clip(scale(r, M["k"]), -127, 127) for r in mv(WK, h)]
    v = [clip(scale(r, M["v"]), -127, 127) for r in mv(WV, h)]
    new_state, o = [], []
    for hh in range(H):
        sl = slice(hh * HD, (hh + 1) * HD)
        krows = state[hh][0] + [k[sl]]
        vrows = state[hh][1] + [v[sl]]
        new_state.append((krows, vrows))
        sc = [scale(r, M["lut"]) for r in mv(krows, q[sl])]
        m = max(sc)
        e = [LUT[min(m - s, 255)] for s in sc]
        tot = sum(e)
        o += [sum(e[p] * vrows[p][d] for p in range(len(vrows))) // tot for d in range(HD)]
    x = [a + scale(r, M["o"]) for a, r in zip(x, mv(WO, o))]
    step.last_y = list(x)
    u = [clip(scale(r, M["u"]), 0, 255) for r in mv(W1, norm(x))]
    x = [a + scale(r, M["d"]) for a, r in zip(x, mv(W2, u))]
    logits = mv(WH, norm(x))
    best = max(range(V), key=lambda i: (logits[i], -i))
    return best, new_state, logits


TEMP = 0.8   # sampling temperature
M["t"] = mult(16 * s_wh / 64 / TEMP)   # logit difference -> LUT steps (16 per logit / TEMP)


def seed_of(txid_hex):
    """randomness for one step: first 4 bytes of the spent state UTxO's transaction id"""
    return int(txid_hex[:8], 16)


def sample(logits, seed):
    """exact integer sampling (mirrored on chain): weights from the exp LUT, walk from the last token down"""
    m = max(logits)
    es = [LUT[clip((m - l) * M["t"] // SP, 0, 255)] for l in logits]
    r, acc = seed % sum(es), 0
    for i in range(V - 1, -1, -1):
        acc += es[i]
        if acc > r:
            return i


def empty_state():
    return [([], []) for _ in range(H)]


if __name__ == "__main__":
    # quality check: greedy agreement + loss of integer model vs float model
    agree = total = 0
    loss_f = loss_i = 0.0
    for i in rng.integers(0, len(val) - CTX - 1, 60):
        seq = val[i:i + CTX + 1]
        fl = float_forward(seq[:CTX])
        st = empty_state()
        for p in range(CTX):
            nt, st, lg = step(st, int(seq[p]), p)
            li = np.array(lg, dtype=np.float64) * s_wh / 64
            li = li - li.max()
            loss_i += -(li[seq[p + 1]] - math.log(np.exp(li).sum()))
            lf = fl[p] - fl[p].max()
            loss_f += -(lf[seq[p + 1]] - math.log(np.exp(lf).sum()))
            agree += int(nt == int(np.argmax(fl[p])))
            total += 1
    print(f"float loss {loss_f / total:.3f} | integer loss {loss_i / total:.3f} | greedy agreement {agree / total:.1%}")

    # greedy generation from the integer model
    prompt = "romeo: "
    st, out = empty_state(), prompt
    toks = encode(prompt, CH, MERGES)
    for p in range(CTX):
        nt, st, _ = step(st, toks[p], p)
        if p + 1 >= len(toks):
            toks.append(nt)
            out += CH[nt]
    print("integer greedy:", repr(out))

    json.dump({
        "chars": CH, "merges": MERGES, "D": D, "H": H, "CTX": CTX, "HID": HID, "S": S, "X0": X0, "LUT": LUT, "M": M,
        "TOK": TOK.tolist(), "POS": POS.tolist(), "WQ": WQ.tolist(), "WK": WK.tolist(), "WV": WV.tolist(),
        "WO": WO.tolist(), "W1": W1.tolist(), "W2": W2.tolist(), "WH": WH.tolist(),
    }, open("quant.json", "w"))
    print("saved quant.json; multipliers:", M)
