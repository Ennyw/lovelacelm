"""search.py seconds name key=value ... : train one design briefly and print its held-out loss per character"""
import json, sys, time, numpy as np, torch
from model import *
secs, name = float(sys.argv[1]), sys.argv[2]; c = dict(BASE)
for a in sys.argv[3:]:
    k, v = a.split("="); c[k] = type(BASE[k])(int(v)) if not isinstance(BASE[k], str) else v
torch.manual_seed(0); d = np.load("tokens.npz"); tr, va = (torch.from_numpy(d[k]).cuda().long() for k in ("train", "held")) if False else (torch.from_numpy(d[k]).cuda() for k in ("train", "held"))
P = json.load(open("vocab.json")); T = 160; BS = 48
m = LM(c).cuda(); opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=.01, betas=(.9, .98))
xy = lambda r: (r[:, :T].clamp(min=0).long(), r[:, 1:T + 1].long())
t0, step = time.time(), 0
while (f := (time.time() - t0) / secs) < 1:
    lr = 3e-3 * min(1, (step + 1) / 200) * (.05 + .95 * (1 + np.cos(np.pi * f)) / 2)
    for g in opt.param_groups: g["lr"] = lr
    l = m.loss(*xy(tr[torch.randint(len(tr), (BS,), device="cuda")])); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); step += 1
with torch.no_grad(): v = np.mean([m.loss(*xy(va[i:i + 50])).item() for i in range(0, 1000, 50)])
tok, ch, par = cost(c)
print(f"{name:26} loss {v:.3f}  steps {step:5}  weights {par/1e6:.2f}M  constraints/token {tok/1000:.0f}k + {ch/1000:.0f}k per proof", flush=True)
