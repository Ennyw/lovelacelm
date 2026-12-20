"""TinyStories -> tokens. Vocabulary of 1024 = 32 groups of 32, so the model can pick a group, then a word in it."""
import os, re, sys, json
import numpy as np
DD = os.environ["TINYSTORIES"]
PRE = re.compile(r" ?[a-z]+| ?[0-9]| ?[.,!?\"':;-]|\n")
V, G = 1024, 32

def clean(t):
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", "-"), ("\u2013", "-")):
        t = t.replace(a, b)
    t = "".join(PRE.findall(t.lower()))
    return re.sub(r"\s*\n\s*", "\n", t).strip()

def load():
    v2 = [clean(s) for s in open(f"{DD}/TinyStoriesV2-GPT4-valid.txt", encoding="utf-8").read().split("<|endoftext|>")]
    ins = [clean(s.split("Story:")[1]) for s in open(f"{DD}/TinyStories-Instruct-train-part.txt", encoding="utf-8", errors="ignore").read().split("<|endoftext|>") if "Story:" in s]
    v2, ins = ([s for s in x if len(s) > 100] for x in (v2, ins))
    return v2[1000:] + ins, v2[:1000]                       # train, held out

def clusters(stream):
    """balanced 32x32 grouping of tokens that follow similar words"""
    C = np.zeros((V, V), np.float32); np.add.at(C, (stream[1:], stream[:-1]), 1); R = C.T.copy()
    X = np.log1p(np.concatenate([C, R], 1)); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-6
    u, s, _ = np.linalg.svd(X - X.mean(0), full_matrices=False); X = u[:, :24] * s[:24]
    def split(ids):
        if len(ids) == G: return [ids]
        Y = X[ids] - X[ids].mean(0); pc = np.linalg.svd(Y, full_matrices=False)[2][0]
        o = ids[np.argsort(Y @ pc)]; h = len(o) // 2
        return split(o[:h]) + split(o[h:])
    return np.concatenate(split(np.arange(V)))

if __name__ == "__main__":
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, Regex
    train, held = load()
    tk = Tokenizer(models.BPE()); tk.pre_tokenizer = pre_tokenizers.Split(Regex(PRE.pattern), "isolated")
    tk.train_from_iterator(train[:60000], trainers.BpeTrainer(vocab_size=V, special_tokens=["<eos>"], show_progress=False))
    assert tk.get_vocab_size() == V
    enc = lambda ss: [e.ids for e in tk.encode_batch(ss)]
    a, b = enc(train), enc(held)
    flat = np.concatenate([np.array([0] + s, np.int64) for s in a])
    order = clusters(flat[:6_000_000]); new = np.empty(V, np.int64); new[order] = np.arange(V)
    vocab = {i: t for t, i in tk.get_vocab().items()}; pieces = [vocab[i] for i in order]
    def pack(ss, T=257):                                    # one row per story: <eos> text <eos>, then padding -1
        m = np.full((len(ss), T), -1, np.int16)
        for r, s in zip(m, ss): q = new[np.array([0] + s + [0])][:T]; r[:len(q)] = q
        return m
    np.savez("tokens.npz", train=pack(a), held=pack(b)); tk.save("tokenizer.json")
    json.dump({"pieces": pieces, "eos": int(new[0]), "new": new.tolist()}, open("vocab.json", "w"))
    print(len(train), "stories,", sum(map(len, a)) / 1e6, "M tokens;", sum(map(len, held)) / sum(map(len, b)), "chars/token; eos", int(new[0]))
    for g in (3, 11, 20, 28): print(pieces[g * 32:g * 32 + 14])
