# Runs full generations through step_offchain's logic and records every step, for the JS port to match.
import json, os, random, subprocess, sys
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "wordpiece", "model")
sys.path.insert(0, M); os.chdir(M)
import intmodel as im
from bpe import encode
random.seed(7); cases = []
def kb(rs): return b"".join(int(x + 128).to_bytes(4, "little") for r in rs for x in r).hex()
def ksb(rs): return b"".join(int(sum(r) + 8192).to_bytes(4, "little") for r in rs).hex()
for prompt in ["romeo:", "juliet:\n", "first citizen:", "the king", "o", "what light"]:
    ids = encode(prompt, im.CH, im.MERGES); tok = ids[0]
    cache = {"k0": "", "ks0": "", "v0": "", "k1": "", "ks1": "", "v1": ""}
    for pos in range(im.CTX):
        txid = "%064x" % random.getrandbits(256)
        req = {"pos": pos, "tok": tok, "prompt": ids, "cache": cache, "txid": txid}
        out = json.loads(subprocess.run([sys.executable, "step_offchain.py"], input=json.dumps(req), capture_output=True, text=True, check=True).stdout)
        cases.append({"req": req, "out": out}); tok, cache = out["tok"], out["cache"]
json.dump(cases, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden.json"), "w"))
print(len(cases), "steps recorded")
