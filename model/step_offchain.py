"""Off-chain mirror of one on-chain step, for the driver.

stdin : {"pos": int, "tok": int, "prompt": [int], "txid": hex of the spent state UTxO, "cache": {"k0": hex, "ks0": hex, "v0": hex, "k1": hex, "ks1": hex, "v1": hex}}
stdout: {"tok": next token, "ys": [32 ints], "cache": {... hex}}
The chain re-checks all of it; this only predicts what the validators will accept.
"""
import json
import sys

import intmodel as im

KS_OFF = 8192


def rows(hx):
    b = bytes.fromhex(hx)
    vals = [int.from_bytes(b[i:i + 4], "little") - 128 for i in range(0, len(b), 4)]
    return [vals[i:i + im.HD] for i in range(0, len(vals), im.HD)]


def kb(rs):
    return b"".join(int(x + 128).to_bytes(4, "little") for r in rs for x in r).hex()


def ksb(rs):
    return b"".join(int(sum(r) + KS_OFF).to_bytes(4, "little") for r in rs).hex()


req = json.load(sys.stdin)
c = req["cache"]
state = [(rows(c["k0"]), rows(c["v0"])), (rows(c["k1"]), rows(c["v1"]))]
best, (h0, h1), logits = im.step(state, req["tok"], req["pos"])
prompt = req["prompt"]
nxt = prompt[req["pos"] + 1] if req["pos"] + 1 < len(prompt) else int(im.sample(logits, im.seed_of(req["txid"])))
(k0, v0), (k1, v1) = h0, h1
json.dump({
    "tok": nxt,
    "ys": [int(y) for y in im.step.last_y],
    "cache": {"k0": kb(k0), "ks0": ksb(k0), "v0": kb(v0), "k1": kb(k1), "ks1": ksb(k1), "v1": kb(v1)},
}, sys.stdout)
