"""check_preprod.py [deployment.json] : re-check the Preprod story using nothing but the chain and the committed model.

For every step it reads, from Cardano Preprod itself (via the free Koios API):
  - that the step ran this contract (script hash) and that the network marked it valid,
  - the story datum before and after, and the ID of the transaction whose output it spent.
Then it replays the integer model locally with the dice the contract derives from that ID, and checks that
the new words, the number of words read and the memory fingerprint are exactly what the chain stored.
Run verify_weights.py too: it checks that the committed model (quant.npz) is the one published on chain."""
import hashlib, json, os, sys, urllib.request
DEP = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # the model files sit next to this script; run it from anywhere
from circuit import Run, T
from intmodel import Int
from story import rand

dep = json.load(open(DEP or "deployment.json"))
def post(ep, body):
    r = urllib.request.Request(f"https://preprod.koios.rest/api/v1/{ep}", json.dumps(body).encode(), {"content-type": "application/json", "user-agent": "lovelacelm-zk"})
    return json.load(urllib.request.urlopen(r))
txs = [dep["storyStart"]] + dep["steps"]
info = {t["tx_hash"]: t for k in range(0, len(txs), 20) for t in post("tx_info", {"_tx_hashes": txs[k:k + 20], "_inputs": True, "_scripts": True})}
def story(h):
    o = next(o for o in info[h]["outputs"] if o.get("inline_datum") and o["payment_addr"]["bech32"] == dep["home"])
    f = o["inline_datum"]["value"]["fields"]; b = bytes.fromhex(f[0]["bytes"])
    return [int.from_bytes(b[k:k + 2], "little") for k in range(0, len(b), 2)], f[1]["int"], f[2]["int"]

I, V = Int(), json.load(open("vocab.json")); ok = True
text, read, mem = story(txs[0]); st = I.start()
assert read == 0 and text[0] == V["eos"], "story did not start from the beginning"
print("prompt:", "".join(V["pieces"][t] for t in text[1:]))
worst = (0, 0)
for k, h in enumerate(txs[1:], 1):
    sc = [c for c in info[h]["plutus_contracts"] if c["script_hash"] == dep["policy"]]
    spent = sc[0]["spends_input"]["tx_hash"] if sc else None
    run = Run(I, st, text[read], rand(bytes.fromhex(txs[k - 1])), text[read + 1:read + 1 + T])
    want = text[:read + 1] + run.toks if len(text) < read + 1 + T else text
    got_text, got_read, got_mem = story(h)
    u = sc[0]["input"]["redeemer"]["unit"] if sc else {"steps": 0, "mem": 0}; worst = max(worst, (int(u["steps"]), int(u["mem"])))
    checks = {"ran this contract, valid": bool(sc) and sc[0]["valid_contract"], "spent the previous step": spent == txs[k - 1],
              "words match the model": got_text == want, "read count matches": got_read == read + T,
              "memory before matches": run.pubs()[3] == mem, "memory after matches": run.pubs()[4] == got_mem}
    good = all(checks.values()); ok &= good
    new = ''.join(V['pieces'][t] for t in want[len(text):])
    print(f"step {k}: {'OK ' if good else 'BAD'} " + (f"+{new!r}" if new else "(read the prompt)") + ("" if good else f"  {[c for c, v in checks.items() if not v]}"))
    text, read, mem, st = got_text, got_read, got_mem, run.states[-1]
print(f"\nheaviest step on chain: {worst[0]:,} CPU steps ({worst[0] / 1e8:.1f}% of a transaction), {worst[1]:,} memory ({worst[1] / 165000:.1f}%)")
print("ALL STEPS MATCH THE MODEL" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
