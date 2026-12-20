import sys, numpy as np, torch
from model import *
ck = torch.load(sys.argv[1], map_location="cpu"); m = LM(ck["c"]); m.load_state_dict(ck["m"]); h = torch.from_numpy(np.load("tokens.npz")["held"][:40, :120]); tot = n = 0
with torch.no_grad():
    y = h[:, 1:].long(); k = int((y >= 0).sum()); print("float loss on the same stories", round(m.loss(h[:, :-1].clamp(min=0).long(), y).item(), 4), "step", ck["step"])
