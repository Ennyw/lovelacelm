"""test.py honest|prompt|cheat : run the circuit on honest steps, prompts and cheats (seconds each, no proof made)"""
import random, sys
import numpy as np, circuit
from circuit import Run, T, P, witness, fingerprint
from intmodel import Int
I = Int(); held = np.load("tokens.npz")["held"] if __import__("os").path.exists("tokens.npz") else np.load("held_sample.npy"); mode = sys.argv[1]; rnd = random.Random(mode)
R = lambda: [rnd.randrange(65536) for _ in range(2 * T)]
def after(story, n):
    """memory after reading n tokens of a real story; returns (state, next token to read)"""
    st = I.start()
    for t in story[:n]: st, _ = I.step(st, int(t))
    return st, int(story[n])
def ok(name, run): witness(I, run); print("accepted", name, run.toks, flush=True)
def bad(name, run, f=None):
    """f may return a Run whose claims were changed"""
    try: witness(I, run)
    except ValueError as e: print("rejected", name, "|", e, flush=True); return
    print("!!! ACCEPTED A CHEAT:", name); sys.exit(1)

if mode == "honest":
    long = next(i for i in range(4, 1000) if held[i][230] >= 0)
    for s, n in ((0, 0), (1, 1), (2, 40), (3, 120), (long, 200)):
        st, last = after(held[s], n); ok(f"story {s} from token {n}", Run(I, st, last, R()))
    st, last = after([rnd.randrange(1024) for _ in range(31)], 30); ok("random words", Run(I, st, last, R()))
    run = Run(I, I.start(), 133, R()); run2 = Run(I, run.states[-1], run.toks[-1], R()); ok("second proof of a chain", run2); assert run.fp[1] == run2.fp[0]; print("fingerprints chain")
if mode == "prompt":
    for n in (1, 7, 14):
        p = [int(t) for t in held[5 + n][1:1 + n]]; run = Run(I, I.start(), 133, R(), p); assert run.toks[:n] == p; ok(f"prompt of {n} tokens", run)
    for n in range(9, 99):                                          # find a prompt word the model would not have picked itself
        p = [int(t) for t in held[n][1:8]]; run = Run(I, I.start(), 133, R(), p)
        if I.choose(I.step(run.states[3], run.toks[2])[1], run.rand[6], run.rand[7]) != run.toks[3]: break
    run.live[3] = 1; bad("prompt word passed off as the model's", run)
    run = Run(I, I.start(), 133, R()); run.live[5] = 2; bad("flag that is neither yes nor no", run)
if mode == "cheat":
    st, last = after(held[0], 25)
    def fresh(): return Run(I, st, last, r)
    r = R()
    for i in (0, 6, 13):                                            # a different word, with everything after it consistent
        a = fresh(); g = a.toks[:i] + [(a.toks[i] + rnd.randrange(1, 1024)) % 1024]; b = Run(I, st, last, r, g); b.live = [1] * T
        bad(f"different word at place {i}", b)
    i = next(i for i in range(T)); a = fresh(); w = a.toks[4]; b = Run(I, st, last, r, a.toks[:4] + [w ^ 1]); b.live = [1] * T; bad("neighbouring word in the same group", b)
    while True:                                                     # a random number that would have led to another word
        a = fresh(); a.rand = list(a.rand); a.rand[9] = rnd.randrange(65536)
        if Run(I, st, last, a.rand).toks[4] != a.toks[4]: break
    bad("different random number", a)
    a = fresh(); a.fp = [a.fp[0] + 1, a.fp[1]]; bad("wrong old fingerprint", a)
    a = fresh(); a.fp = [a.fp[0], a.fp[1] + 1]; bad("wrong new fingerprint", a)
    for l in (0, 4):
        a = fresh(); s = [[h.copy(), S.copy()] for h, S in a.states[0]]; s[l][1][2, 3, 4] += 1; a.states = [s] + a.states[1:]; bad(f"memory changed before, layer {l}", a)
        a = fresh(); s = [[h.copy(), S.copy()] for h, S in a.states[-1]]; s[l][1][1, 0, 7] += 1; a.states = a.states[:-1] + [s]; a.fp = [a.fp[0], fingerprint(I, s)]; bad(f"memory changed after, layer {l}", a)
        a = fresh(); s = [[h.copy(), S.copy()] for h, S in a.states[5]]; s[l][0][10] += 1; a.states = a.states[:5] + [s] + a.states[6:]; bad(f"memory changed midway, layer {l}", a)
    a = fresh(); a.last = (a.last + 1) % 1024; bad("different previous word", a)
