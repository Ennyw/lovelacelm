"""story.py <proofs> <prompt> : write a story the way the contract would, and a witness for every proof.
Transaction ids are simulated (blake2b of the previous one), the random numbers come from them exactly as on chain."""
import hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from circuit import Run, T, witness, wtns
from intmodel import Int
W = os.environ.get("WORK", "work/story")
def rand(tx):
    b = b"".join(hashlib.blake2b(tx + bytes([i]), digest_size=32).digest() for i in (0, 1)); return [b[i] | b[i + 1] << 8 for i in range(0, 4 * T, 2)]
def one(a):
    i, run = a; t = time.time(); wtns(f"{W}/{i:02}.wtns", run, witness(run.I, run)[0]); return time.time() - t
if __name__ == "__main__":
    from tokenizers import Tokenizer
    os.makedirs(W, exist_ok=True); I = Int(); V = json.load(open("vocab.json")); tk = Tokenizer.from_file("tokenizer.json")
    text = [V["eos"]] + [V["new"][i] for i in tk.encode(sys.argv[2]).ids]; read, st = 0, I.start(); tx = hashlib.blake2b(b"lovelace", digest_size=32).digest(); runs, meta = [], []
    for i in range(int(sys.argv[1])):
        run = Run(I, st, text[read], rand(tx), text[read + 1:read + 1 + T]); runs.append((i, run)); before = list(text)
        if len(text) < read + 1 + T: text = text[:read + 1] + run.toks
        meta.append(dict(tx=tx.hex(), read=read, before=before, after=text, chunk=run.toks, pubs=[str(x) for x in run.pubs()]))
        read += T; st = run.states[-1]; tx = hashlib.blake2b(tx, digest_size=32).digest()
    json.dump(meta, open(f"{W}/story.json", "w"))
    with ProcessPoolExecutor(4) as ex: ts = list(ex.map(one, runs))
    print("".join(V["pieces"][t] for t in text[1:])); print(f"{len(runs)} witnesses, {sum(ts)/len(ts):.1f}s each")
