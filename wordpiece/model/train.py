"""Train LovelaceLM v1: a tiny character-level transformer designed for integer on-chain inference.

1 layer, d_model 32, 2 heads, context 32, MLP 128, no biases, RMSNorm without gain.
Run: python train.py
"""
import json, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
D, H, CTX, HID = 32, 2, 32, 128
HD = D // H

from bpe import encode
import os
TEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "model", "shakespeare.txt")  # shared training text
BP = json.load(open("bpe256.json"))
chars = BP["pieces"]
text = open(TEXT, encoding="utf-8").read().lower()
V = len(chars)
data = torch.tensor(encode(text, chars, BP["merges"]), dtype=torch.long)
CPT = len(text) / len(data)
n = int(0.9 * len(data))
train, val = data[:n], data[n:]
dev = "cuda" if torch.cuda.is_available() else "cpu"
train, val = train.to(dev), val.to(dev)
print(f"vocab {V}, {CPT:.2f} chars/token")


def rms(x):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + 1e-5)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Parameter(torch.randn(V, D) * 0.3)
        self.pos = nn.Parameter(torch.randn(CTX, D) * 0.1)
        self.wq = nn.Linear(D, D, bias=False)
        self.wk = nn.Linear(D, D, bias=False)
        self.wv = nn.Linear(D, D, bias=False)
        self.wo = nn.Linear(D, D, bias=False)
        self.w1 = nn.Linear(D, HID, bias=False)
        self.w2 = nn.Linear(HID, D, bias=False)
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok[idx] + self.pos[:T]
        h = rms(x)
        q = self.wq(h).view(B, T, H, HD).transpose(1, 2)
        k = self.wk(h).view(B, T, H, HD).transpose(1, 2)
        v = self.wv(h).view(B, T, H, HD).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(HD)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=idx.device), 1)
        att = att.masked_fill(mask, float("-inf")).softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.wo(o)
        x = x + self.w2(F.relu(self.w1(rms(x))))
        return self.head(rms(x))


model = Tiny().to(dev)
print("params", sum(p.numel() for p in model.parameters()))
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
STEPS, BS = 12000, 128
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=STEPS, pct_start=0.05)


def batch(src):
    ix = torch.randint(len(src) - CTX - 1, (BS,), device=src.device)
    x = torch.stack([src[i:i + CTX] for i in ix])
    y = torch.stack([src[i + 1:i + CTX + 1] for i in ix])
    return x, y


@torch.no_grad()
def evaluate():
    model.eval()
    tot = 0.0
    for _ in range(50):
        x, y = batch(val)
        tot += F.cross_entropy(model(x).view(-1, V), y.view(-1)).item()
    model.train()
    return tot / 50


t0 = time.time()
for step in range(STEPS + 1):
    x, y = batch(train)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step < STEPS:
        sched.step()
    if step % 1000 == 0:
        ev = evaluate(); print(f"step {step} train {loss.item():.3f} val {ev:.3f} = {ev / CPT:.3f} nats/char ({time.time() - t0:.0f}s)")


@torch.no_grad()
def sample(prompt, n=100):
    idx = torch.tensor([encode(prompt, chars, BP['merges'])], device=dev)
    for _ in range(n):
        logits = model(idx[:, -CTX:])[0, -1]
        nxt = torch.multinomial(logits.softmax(-1), 1)
        idx = torch.cat([idx, nxt.view(1, 1)], 1)
    return "".join(chars[i] for i in idx[0].tolist())


print("--- sample ---")
print(sample("romeo: "))

w = {k: v.detach().tolist() for k, v in model.state_dict().items()}
json.dump({"chars": chars, "merges": BP["merges"], "D": D, "H": H, "CTX": CTX, "HID": HID, "weights": w}, open("weights.json", "w"))
print("saved weights.json")
