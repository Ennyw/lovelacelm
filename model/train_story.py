"""Story-on-request model: TinyStories-Instruct (short stories) + hand-written Cardano stories.

Record format the model learns (lowercase):
    words: dog, rocket, sad
    features: dialogue
    story:
    <story text><eos>
Run: python train_story.py <instruct-train.txt> <instruct-valid.txt> <minutes> [D] [L]
"""
import json
import math
import re
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

import cardano_stories
from train_ts import LM, PRE, train_bpe

V, CTX, BS = 1024, 256, 64
DEV = "cuda" if torch.cuda.is_available() else "cpu"
FORCED = [" cardano", " ada", " wallet", " block", " blocks", " chain", " stake", " pool", " lovelace", " node",
          " contract", " epoch", " vote", " coin", " coins", "words", "features", "story", ":"]


def norm(t):
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", "-"), ("\u2013", "-")):
        t = t.replace(a, b)
    return t


def instruct_records(path):
    out = []
    for rec in norm(open(path, encoding="utf-8").read()).split("<|endoftext|>"):
        w = re.search(r"^Words: (.+)$", rec, re.M)
        st = re.search(r"^Story: ?\n?(.*?)(?=^(?:Summary|Random sentence|Features|Words):|\Z)", rec, re.M | re.S)
        if not w or not st:
            continue
        f = re.search(r"^Features: (.+)$", rec, re.M)
        head = f"words: {w.group(1).strip()}\n" + (f"features: {f.group(1).strip()}\n" if f else "")
        out.append((head + "story:\n" + st.group(1).strip()).lower())
    return out


class Tok:
    def __init__(self, vocab, seqs):
        self.vocab, self.seqs = vocab, seqs
        self.idx = {t: i for i, t in enumerate(vocab)}
        self.maxlen = max(map(len, vocab[1:]))

    def word(self, w):
        if w in self.seqs:
            return [self.idx[t] for t in self.seqs[w]]
        out, i = [], 0          # unseen word: greedy longest match
        while i < len(w):
            for n in range(min(self.maxlen, len(w) - i), 0, -1):
                if w[i:i + n] in self.idx:
                    out.append(self.idx[w[i:i + n]]); i += n
                    break
            else:
                i += 1
        return out

    def encode(self, text):
        return [t for w in PRE.findall(text) for t in self.word(w)]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if i)


def main():
    tpath, vpath, minutes = sys.argv[1], sys.argv[2], float(sys.argv[3])
    D = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    L = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    print("device", DEV, flush=True)
    torch.manual_seed(1337)
    torch.set_num_threads(6)
    recs = instruct_records(tpath)[:-1]       # last record may be cut off by the partial download
    vrecs = instruct_records(vpath)
    card = cardano_stories.expand()
    t0 = time.time()
    vocab, seqs = train_bpe(recs[:60000] + card, V - len(FORCED))
    for w in FORCED:                      # theme words always one token
        if w not in vocab:
            vocab.append(w)
        seqs[w] = (w,)
    vocab = vocab[:V]
    tok = Tok(vocab, seqs)
    enc = lambda rs: [ids + [0] for ids in (tok.encode(r) for r in rs) if len(ids) + 1 <= CTX + 1]
    ts, cs, val = enc(recs), enc(card), enc(vrecs)
    print(f"bpe+encode {time.time() - t0:.0f}s; instruct {len(recs)} -> {len(ts)} fit in {CTX} tok; cardano {len(card)} -> {len(cs)} fit; val {len(val)}", flush=True)
    rep_c = max(1, round(0.1 * sum(map(len, ts)) / (0.9 * sum(map(len, cs)))))   # Cardano ~10% of training tokens
    train = ts + cs * rep_c
    print(f"train records {len(train)} ({sum(map(len, train)):,} tok), cardano x{rep_c} = {rep_c * sum(map(len, cs)) / sum(map(len, train)):.0%}", flush=True)

    model = LM(V, D, L, CTX).to(DEV)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"params {nparam:,} (D={D}, L={L}, V={V}, CTX={CTX})", flush=True)

    def batch(data, g=None):
        ix = torch.randint(len(data), (BS,), generator=g)
        x = torch.zeros(BS, CTX, dtype=torch.long); y = torch.full((BS, CTX), -100, dtype=torch.long)
        for b, i in enumerate(ix.tolist()):
            r = torch.tensor(data[i][:CTX + 1])
            x[b, :len(r) - 1] = r[:-1]; y[b, :len(r) - 1] = r[1:]
        return x.to(DEV), y.to(DEV)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    t1, steps, total = time.time(), 0, None
    while total is None or steps < total:
        if total is None and steps == 20:
            total = int(20 * minutes * 60 / (time.time() - t1))
            print(f"~{total} steps in {minutes:.0f} min", flush=True)
        frac = steps / total if total else 0
        for gr in opt.param_groups:
            gr["lr"] = 3e-3 * min(1, (steps + 1) / 100) * 0.5 * (1 + math.cos(math.pi * frac))
        x, y = batch(train)
        loss = F.cross_entropy(model(x).view(-1, V), y.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); steps += 1
        if total and steps % max(1, total // 8) == 0:
            print(f"step {steps}/{total} loss {loss.item():.3f}", flush=True)

    model.eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(0)
        vl = [F.cross_entropy(model(x).view(-1, V), y.view(-1), ignore_index=-100).item()
              for x, y in (batch(val, g) for _ in range(30))]
        print(f"val loss {sum(vl) / len(vl):.3f}/token", flush=True)
        prompts = ["words: cardano, dragon, brave\nfeatures: dialogue\nstory:\n",
                   "words: wallet, cat, secret\nstory:\n",
                   "words: ada, rocket, happy\nfeatures: twist\nstory:\n",
                   "words: dog, ball, park\nstory:\n",
                   "words: cardano, pizza, moon\nstory:\n",
                   "words: frog, jump, rain\nstory:\n",
                   "words: cardano, turtle, slow\nfeatures: moralvalue\nstory:\n",
                   "words: princess, cake, angry\nfeatures: dialogue\nstory:\n"]
        hits = tot = 0
        samples = []
        for si, p in enumerate(prompts):
            torch.manual_seed(si)
            ids = tok.encode(p)
            while len(ids) < CTX:
                nt = torch.multinomial(F.softmax(model(torch.tensor([ids], device=DEV))[0, -1] / 0.8, -1), 1).item()
                if nt == 0:
                    break
                ids.append(nt)
            samples.append(tok.decode(ids))
            req = [w.strip() for w in p.split("\n")[0][7:].split(",")]
            used = [w for w in req if re.search(r"\b" + w + r"\b", samples[-1].split("story:")[-1])]
            hits += len(used); tot += len(req)
            print(f"\n--- uses {len(used)}/{len(req)} requested words {used}\n{samples[-1]}", flush=True)
        print(f"\nREQUESTED WORDS USED: {hits}/{tot}", flush=True)
    model.cpu()
    json.dump({"D": D, "L": L, "V": V, "CTX": CTX, "params": nparam, "vocab": vocab, "samples": samples,
               "seqs": {w: list(s) for w, s in seqs.items()},
               "weights": {k: v.tolist() for k, v in model.state_dict().items()}},
              open(f"story_D{D}_L{L}.json", "w"))


if __name__ == "__main__":
    main()
