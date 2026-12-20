"""Helper for the Preprod driver.
  chain.py wit <in.json> <out.wtns>  in: {text: [tokens], read, tx}. Rebuilds the memory by replaying the text, writes the witness,
                                     prints {chunk, next_text, pubs}
  chain.py hex <proof.json>          prints the proof as compressed points for the contract
  chain.py genesis                   prints the empty memory's fingerprint"""
import json, sys
from points import g1, g2
if sys.argv[1] == "hex":
    p = json.load(open(sys.argv[2])); print(json.dumps({"a": g1(p["pi_a"]), "b": g2(p["pi_b"]), "c": g1(p["pi_c"])})); sys.exit()
from circuit import Run, T, witness, wtns, fingerprint
from intmodel import Int
from story import rand
I = Int()
if sys.argv[1] == "genesis": print(fingerprint(I, I.start())); sys.exit()
a = json.load(open(sys.argv[2])); text, read = a["text"], a["read"]; st = I.start()
for t in text[:read]: st, _ = I.step(st, t)
run = Run(I, st, text[read], rand(bytes.fromhex(a["tx"])), text[read + 1:read + 1 + T]); wtns(sys.argv[3], run, witness(I, run)[0])
nt = text if len(text) >= read + 1 + T else text[:read + 1] + run.toks
print(json.dumps({"chunk": run.toks, "next_text": nt, "pubs": [str(x) for x in run.pubs()]}))
