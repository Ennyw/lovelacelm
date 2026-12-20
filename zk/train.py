"""Full training run: train.py <minutes>. Saves ckpt.pt every 4 minutes."""
import json, sys, time, numpy as np, torch
from model import *
secs = float(sys.argv[1]) * 60
c = dict(BASE, D=128, L=5, HID=384, H=4, K=8, FADE=4)
torch.manual_seed(0); d = np.load("tokens.npz"); tr, va = (torch.from_numpy(d[k]).cuda() for k in ("train", "held"))
P = json.load(open("vocab.json")); T, BS = 200, 40
m = LM(c).cuda(); print("weights", sum(p.numel() for p in m.parameters()), "cost", cost(c), flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=.01, betas=(.9, .98))
xy = lambda r: (r[:, :T].clamp(min=0).long(), r[:, 1:T + 1].long())
def ev():
    with torch.no_grad(): return np.mean([m.loss(*xy(va[i:i + 40])).item() for i in range(0, 1000, 40)])
t0, step, last = time.time(), 0, 0
while (f := (time.time() - t0) / secs) < 1:
    for g in opt.param_groups: g["lr"] = 3e-3 * min(1, (step + 1) / 300) * (.03 + .97 * (1 + np.cos(np.pi * f)) / 2)
    l = m.loss(*xy(tr[torch.randint(len(tr), (BS,), device="cuda")])); opt.zero_grad(); l.backward(); n = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
    if torch.isfinite(n): opt.step()
    step += 1
    if time.time() - last > 240:
        last = time.time(); torch.save({"c": c, "m": m.state_dict(), "step": step}, "ckpt.tmp"); import os; os.replace("ckpt.tmp", "ckpt.pt")
        print(f"{(last - t0) / 60:.0f} min, step {step}, held-out {ev():.3f} |", "".join(P["pieces"][i] for i in m.write(50, start=None, eos=P["eos"])[1:]).replace("\n", " / "), flush=True)
torch.save({"c": c, "m": m.state_dict(), "step": step}, "final.pt"); print("final", ev(), step)
for _ in range(4): print("---", "".join(P["pieces"][i] for i in m.write(180, eos=P["eos"])[1:]))
