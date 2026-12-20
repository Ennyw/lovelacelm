"""A language model designed to be cheap to prove.

In a Groth16 circuit, weights and additions are free, a multiplication costs 1 constraint, and rounding a b-bit
number costs about b. So each layer rounds once (its normalisation) and is otherwise exact polynomials:
  z  = this token's and the previous token's normalised features, plus a constant
  MLP:    W2 (Az * Bz)                       bilinear, no activation function
  memory: S += k v^T per head;  out = q S / t     linear attention: no softmax, no window, constant cost per token
Words are picked in two steps (one of 32 groups, then one of its 32 words), which costs 64 scores instead of 1024.
"""
import torch, torch.nn as nn, torch.nn.functional as F
HS = 16                                                     # features are stored as multiples of 1/16


class Round(torch.autograd.Function):
    @staticmethod
    def forward(_, x): return torch.floor(x + .5)
    @staticmethod
    def backward(_, g): return g


def qw(w, bits):
    if not bits: return w
    s = w.detach().abs().amax() / (2 ** (bits - 1) - 1)
    return Round.apply(w / s) * s


def rms(x): return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-6)


class Block(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c; D, N = c["D"], c["H"] * c["K"]
        s.inp = nn.Parameter(torch.randn(2 * c["HID"] + 3 * N, c["SHIFT"] * D + 1) * (c["SHIFT"] * D) ** -.5)
        s.out = nn.Parameter(torch.randn(D, c["HID"] + N) * (c["HID"] + N) ** -.5 * (2 * c["L"]) ** -.5)

    def forward(s, x, t):
        c, (B, T, D) = s.c, x.shape; H, K, HID, N = c["H"], c["K"], c["HID"], c["H"] * c["K"]
        h = rms(x)
        if c["bits"]: h = Round.apply(h * HS) / HS
        z = [h] + [F.pad(h, (0, 0, i, 0))[:, :T] for i in range(1, c["SHIFT"])] + [torch.ones_like(h[..., :1])]
        a, b, q, k, v = (torch.cat(z, -1) @ qw(s.inp, c["bits"]).T).split([HID, HID, N, N, N], -1)
        q, k, v = (y.view(B, T, H, K) for y in (q, k, v))
        if c["attn"] != "softmax":                          # same as keeping S += k v^T (scaled by the fade, if any)
            A = q.transpose(1, 2) @ k.permute(0, 2, 3, 1)
            if c["attn"] == "linear":
                W = torch.tril(torch.ones(T, T, device=x.device)) / t.view(T, 1)
            else:                                           # each head forgets at its own fixed rate 1 - 1/2^j
                r = 1 - .5 ** torch.arange(1, H + 1, device=x.device, dtype=torch.float32).clamp(max=c["FADE"])
                n = t.view(T, 1) - t.view(1, T)
                W = torch.where(n >= 0, r.view(H, 1, 1) ** n.clamp(min=0), 0.) * (1 - r).view(H, 1, 1)
            o = ((A * W) @ v.transpose(1, 2)).transpose(1, 2)
        else:
            o = F.scaled_dot_product_attention(*(y.transpose(1, 2) for y in (q, k, v)), is_causal=True).transpose(1, 2)
        return x + torch.cat([a * b, o.reshape(B, T, N)], -1) @ qw(s.out, c["bits"]).T


class LM(nn.Module):
    def __init__(s, c):
        super().__init__(); s.c = c
        s.emb = nn.Parameter(torch.randn(c["V"], c["D"]) * .5)
        s.layers = nn.ModuleList(Block(c) for _ in range(c["L"]))
        s.group, s.word = nn.Parameter(torch.randn(32, c["D"] + 1) * .05), nn.Parameter(torch.randn(c["V"], c["D"] + 1) * .05)

    def feats(s, idx):
        t = torch.arange(1, idx.shape[1] + 1, device=idx.device, dtype=torch.float32)
        x = F.embedding(idx, qw(s.emb, s.c["bits"]))
        for l in s.layers: x = l(x, t)
        h = rms(x)
        if s.c["bits"]: h = Round.apply(h * HS) / HS
        return torch.cat([h, torch.ones_like(h[..., :1])], -1)

    def loss(s, idx, y):
        h = s.feats(idx); m = y >= 0; h, y = h[m], y[m]; b = s.c["bits"]
        if s.c["flat"]: return F.cross_entropy(h @ qw(s.word, b).T, y)
        g = y // 32
        lw = torch.einsum("nd,nwd->nw", h, qw(s.word, b).view(32, 32, -1)[g])
        return F.cross_entropy(h @ qw(s.group, b).T, g) + F.cross_entropy(lw, y % 32)

    @torch.no_grad()
    def write(s, n, temp=.7, start=None, eos=0):
        out = list(start or [eos])
        for _ in range(n):
            h = s.feats(torch.tensor([out], device=s.emb.device))[0, -1]
            g = int(torch.multinomial((s.group @ h / temp).softmax(-1), 1)); w = int(torch.multinomial((s.word.view(32, 32, -1)[g] @ h / temp).softmax(-1), 1))
            out.append(g * 32 + w)
            if out[-1] == eos: break
        return out


BASE = dict(V=1024, D=96, L=4, HID=256, H=8, K=8, SHIFT=2, attn="fade", flat=False, bits=6, FADE=5)


def cost(c):
    """rough constraints per token and per proof, and weights to store"""
    S, N = c["H"] * c["K"] ** 2, c["H"] * c["K"]
    fade = sum(min(j, c["FADE"]) for j in range(1, c["H"] + 1)) / c["H"]
    tok = (c["L"] + 1) * (c["D"] * 73 + 300) + c["L"] * (2 * S + fade * S + c["HID"]) + 2 * c["V"] + 64 * 48
    chunk = c["L"] * (2 * S * 40 + (c["SHIFT"] - 1) * c["D"] * 10 + 2 * 300 * ((S * 40 + c["D"] * 10) // 1000 + 1))
    par = c["L"] * ((2 * c["HID"] + 3 * N) * (c["SHIFT"] * c["D"] + 1) + c["D"] * (c["HID"] + N)) + (2 * c["V"] + 32) * c["D"]
    return tok, chunk, par
