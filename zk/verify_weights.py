"""Download the published weights from Preprod and check them against the model: verify_weights.py [deployment.json]"""
import hashlib, json, os, sys, urllib.request
DEP = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # the model files sit next to this script; run it from anywhere
dep = json.load(open(DEP or "deployment.json")); b2 = lambda b: hashlib.blake2b(b, digest_size=32).digest(); parts = {}
for k in range(0, len(dep["weights"]), 40):
    req = urllib.request.Request("https://preprod.koios.rest/api/v1/tx_metadata", json.dumps({"_tx_hashes": dep["weights"][k:k + 40]}).encode(), {"content-type": "application/json", "user-agent": "lovelacelm-zk"})
    for m in json.load(urllib.request.urlopen(req)):
        d = m["metadata"]["1764"]; parts[d[0]] = bytes.fromhex("".join(x[2:] for x in d[2:]))
blob = b"".join(parts[i] for i in range(len(parts)))
print(len(parts), "chunks,", len(blob), "bytes, root", b2(b"".join(b2(parts[i]) for i in range(len(parts)))).hex())
import numpy as np
from intmodel import Int
I = Int(); w = np.concatenate([a.ravel() for a in (I.emb, *[x for l in range(I.L) for x in (I.inp[l], I.out[l])], I.group, I.word)])
b = np.frombuffer(blob, np.uint8).astype(np.int64).reshape(-1, 3); v = b[:, 0] << 16 | b[:, 1] << 8 | b[:, 2]
got = (np.stack([v >> 18, v >> 12 & 63, v >> 6 & 63, v & 63], 1).ravel() - 32)[:len(w)]
print("weights from the chain equal the model's:", bool((got == w).all()), len(w))
