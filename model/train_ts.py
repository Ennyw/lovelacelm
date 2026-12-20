"""TinyStories experiment: how small can a model be and still write real sentences?

BPE subword vocab (trained here, no unknown words) + tiny transformer with the same
on-chain-friendly shape as LovelaceLM: no biases, RMSNorm without gain, ReLU MLP,
learned positions, tied input/output embeddings.

Run: python train_ts.py <tinystories.txt> <config> <minutes>
"""
import collections
import json
import math
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {
    "A": dict(V=512, D=48, L=2, CTX=64),
    "B": dict(V=1024, D=64, L=2, CTX=64),
    "C": dict(V=1024, D=96, L=3, CTX=64),
}
PRE = re.compile(r" ?[a-z]+| ?[0-9]| ?[.,!?\"':;-]|\n")


def load(path):
    t = open(path, encoding="utf-8").read()
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", "-"), ("\u2013", "-")):
        t = t.replace(a, b)
    return [s.strip().lower() for s in t.split("<|endoftext|>") if s.strip()]


def train_bpe(stories, V):
    words = collections.Counter(w for s in stories for w in PRE.findall(s))
    base = sorted({ch for w in words for ch in w})
    vocab = ["<eos>"] + base
    seqs = {w: tuple(w) for w in words}
    merges = []
    while len(vocab) < V:
        pairs = collections.Counter()
        for w, n in words.items():
            s = seqs[w]
            for a, b in zip(s, s[1:]):
                pairs[a, b] += n
        if not pairs:
            break
        (a, b), _ = pairs.most_common(1)[0]
        merges.append((a, b))
        vocab.append(a + b)
        for w in words:
            s = seqs[w]
            if a in s:
                out, i = [], 0
                while i < len(s):
                    if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                        out.append(a + b); i += 2
                    else:
                        out.append(s[i]); i += 1
                seqs[w] = tuple(out)
    return vocab, seqs


def encode_all(stories, vocab, seqs):
    idx = {t: i for i, t in enumerate(vocab)}
    out = []
    for s in stories:
        for w in PRE.findall(s):
            out.extend(idx[t] for t in seqs[w])
        out.append(0)
    return out


def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


class Block(nn.Module):
    def __init__(s, D, H=2):
        super().__init__()
        s.H = H
        s.q, s.k, s.v, s.o = (nn.Linear(D, D, bias=False) for _ in range(4))
        s.w1, s.w2 = nn.Linear(D, 4 * D, bias=False), nn.Linear(4 * D, D, bias=False)

    def forward(s, x):
        B, T, D = x.shape
        h = rms(x)
        q, k, v = (m(h).view(B, T, s.H, D // s.H).transpose(1, 2) for m in (s.q, s.k, s.v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.o(a.transpose(1, 2).reshape(B, T, D))
        return x + s.w2(F.relu(s.w1(rms(x))))


class LM(nn.Module):
    def __init__(s, V, D, L, CTX):
        super().__init__()
        s.tok, s.pos = nn.Embedding(V, D), nn.Embedding(CTX, D)
        s.blocks = nn.ModuleList(Block(D) for _ in range(L))

    def forward(s, idx):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in s.blocks:
            x = b(x)
        return rms(x) @ s.tok.weight.T


def main():
    path, cfg_name, minutes = sys.argv[1], sys.argv[2], float(sys.argv[3])
    cfg = CONFIGS[cfg_name]
    torch.manual_seed(1337)
    torch.set_num_threads(6)
    stories = load(path)
    t0 = time.time()
    vocab, seqs = train_bpe(stories, cfg["V"])
    n_val = len(stories) // 20
    tr = torch.tensor(encode_all(stories[n_val:], vocab, seqs))
    va = torch.tensor(encode_all(stories[:n_val], vocab, seqs))
    chars_per_tok = sum(len(s) + 1 for s in stories[:n_val]) / len(va)
    print(f"[{cfg_name}] bpe {time.time() - t0:.0f}s, train {len(tr):,} tok, val {len(va):,} tok, {chars_per_tok:.2f} chars/tok", flush=True)

    model = LM(**cfg)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[{cfg_name}] params {nparam:,} {cfg}", flush=True)
    CTX, BS = cfg["CTX"], 64

    def batch(data):
        ix = torch.randint(len(data) - CTX - 1, (BS,))
        return torch.stack([data[i:i + CTX] for i in ix]), torch.stack([data[i + 1:i + CTX + 1] for i in ix])

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    # time-budgeted cosine schedule: estimate steps from the first 20
    t1, steps, total = time.time(), 0, None
    while True:
        if total is None and steps == 20:
            total = int(20 * minutes * 60 / (time.time() - t1))
            print(f"[{cfg_name}] ~{total} steps in {minutes:.0f} min", flush=True)
        if total is not None and steps >= total:
            break
        frac = steps / total if total else 0
        lr = 3e-3 * min(1, (steps + 1) / 100) * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = batch(tr)
        loss = F.cross_entropy(model(x).view(-1, cfg["V"]), y.view(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        steps += 1
        if total and steps % max(1, total // 5) == 0:
            print(f"[{cfg_name}] step {steps}/{total} loss {loss.item():.3f}", flush=True)

    model.eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(0)
        vl = []
        for _ in range(50):
            ix = torch.randint(len(va) - CTX - 1, (BS,), generator=g)
            x = torch.stack([va[i:i + CTX] for i in ix]); y = torch.stack([va[i + 1:i + CTX + 1] for i in ix])
            vl.append(F.cross_entropy(model(x).view(-1, cfg["V"]), y.view(-1)).item())
        val = sum(vl) / len(vl)
        print(f"[{cfg_name}] val loss {val:.3f}/token = {val / chars_per_tok / math.log(2):.3f} bits/char", flush=True)
        idx = {t: i for i, t in enumerate(vocab)}
        samples = []
        for si, prompt in enumerate(["once upon a time", "once upon a time", "one day, a little dog"]):
            torch.manual_seed(si)
            ids = [idx[t] for w in PRE.findall(prompt) for t in seqs.get(w, ())]
            for _ in range(CTX - len(ids)):
                p = F.softmax(model(torch.tensor([ids[-CTX:]]))[0, -1] / 0.8, -1)
                nt = torch.multinomial(p, 1).item()
                if nt == 0:
                    break
                ids.append(nt)
            samples.append("".join(vocab[i] for i in ids))
            print(f"[{cfg_name}] sample: {samples[-1]!r}", flush=True)
    json.dump({"cfg": cfg, "params": nparam, "val_loss": val, "chars_per_tok": chars_per_tok, "vocab": vocab,
               "samples": samples, "weights": {k: v.tolist() for k, v in model.state_dict().items()}},
              open(f"ts_{cfg_name}.json", "w"))


if __name__ == "__main__":
    main()
