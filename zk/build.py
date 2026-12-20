import time, sys, random, circuit
from intmodel import Int
t = time.time(); I = Int(); rnd = random.Random(1); run = circuit.Run(I, I.start(), 133, [rnd.randrange(65536) for _ in range(2 * circuit.T)])
print(f"model {time.time()-t:.1f}s", run.toks); t = time.time()
blocks, starts = circuit.witness(I, run, True); print(f"built {time.time()-t:.1f}s; constraints start {len(blocks[0].cons):,} token {len(blocks[1].cons):,} end {len(blocks[-1].cons):,}"); t = time.time()
assert len(blocks[0].vals) and all(len(b.vals) == len(blocks[1].vals) for b in blocks[1:-1])
print("constraints %s, wires %s, terms %s" % tuple(f"{x:,}" for x in circuit.r1cs(sys.argv[1], blocks, starts)), f"limit {2**20-6:,}; written {time.time()-t:.1f}s")
t = time.time(); circuit.wtns("build.wtns", run, circuit.witness(I, run)[0]); print(f"witness alone {time.time()-t:.1f}s")
