"""runlog.py deployment.json vocab.json out.json out.txt : read the story back from Preprod (each step's inline datum),
and write the run log plus the film's data"""
import json, sys, urllib.request
dep, V = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
def post(ep, body):
    r = urllib.request.Request(f"https://preprod.koios.rest/api/v1/{ep}", json.dumps(body).encode(), {"content-type": "application/json", "user-agent": "lovelacelm-zk"})
    return json.load(urllib.request.urlopen(r))
txs = [dep["storyStart"]] + dep["steps"]
info = {t["tx_hash"]: t for k in range(0, len(txs), 20) for t in post("tx_info", {"_tx_hashes": txs[k:k + 20], "_inputs": True, "_scripts": True})}
words = lambda ts: "".join(V["pieces"][t] for t in ts)
rows, prev = [], []
for i, h in enumerate(txs):
    t = info[h]; o = next(o for o in t["outputs"] if o.get("inline_datum"))
    f = o["inline_datum"]["value"]["fields"]; b = bytes.fromhex(f[0]["bytes"]); text = [int.from_bytes(b[k:k + 2], "little") for k in range(0, len(b), 2)]
    pc = t.get("plutus_contracts") or [{}]
    rows.append({"tx": h, "block": t["block_height"], "fee": int(t["fee"]) / 1e6, "size": t["tx_size"], "read": f[1]["int"], "text": text, "new": text[len(prev):] if i else text[1:],
                 "cpu": (pc[0].get("output") or {}).get("cpu") if False else None})
    prev = text
start = rows[0]
film = [{"words": " " + words(start["new"]), "tx": start["tx"]}] + [{"words": words(r["new"]) or "(read the prompt)", "tx": r["tx"]} for r in rows[1:]]
json.dump({"story": film, "full": words(rows[-1]["text"][1:]), "rows": rows}, open(sys.argv[3], "w"))
with open(sys.argv[4], "w", encoding="utf-8") as f:
    f.write(f"LovelaceLM ZK on Cardano Preprod\ncontract (reference script): {dep['refTx']}#0  script hash {dep['policy']}\nweights: {len(dep['weights'])} metadata transactions, label 1764, root {dep['root']}\n")
    f.write("".join(f"  weights {k + 1:2}: {h}\n" for k, h in enumerate(dep["weights"])))
    for k, r in enumerate(rows): f.write(f"{'start' if k == 0 else 'step %d' % k:7} {r['tx']}  block {r['block']}  {r['size']} bytes  fee {r['fee']} ADA  read {r['read']}  +{words(r['new'])!r}\n")
    f.write("\nstory: " + words(rows[-1]["text"][1:]) + "\n")
print(words(rows[-1]["text"][1:])); print([ (r['tx'][:8], r['fee'], r['size']) for r in rows])
