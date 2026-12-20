"""Word-piece (BPE) vocabulary for LovelaceLM-WP.

Pieces never cross a word start: pre-tokens are " word", "word", punctuation runs, a space or a newline.
Token ids fit in one byte (vocab <= 256), so the on-chain state format is unchanged.
"""
import json, re
from collections import Counter
import os
TEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "model", "shakespeare.txt")  # shared training text

PRE = re.compile(r" ?[a-z']+| ?[^a-z' \n]+|\n| ")


def pretok(text):
    return PRE.findall(text)


def train_bpe(text, vocab_size):
    chars = sorted(set(text))
    pieces = list(chars)
    words = Counter(pretok(text))
    split = {w: list(w) for w in words}
    merges = []
    while len(pieces) < vocab_size:
        pairs = Counter()
        for w, n in words.items():
            s = split[w]
            for a, b in zip(s, s[1:]):
                pairs[a, b] += n
        if not pairs:
            break
        (a, b), _ = pairs.most_common(1)[0]
        merges.append([a, b])
        pieces.append(a + b)
        for w in words:
            s = split[w]
            i, out = 0, []
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(a + b); i += 2
                else:
                    out.append(s[i]); i += 1
            split[w] = out
    return pieces, merges


def encode(text, pieces, merges):
    idx = {p: i for i, p in enumerate(pieces)}
    rank = {(a, b): r for r, (a, b) in enumerate(merges)}
    out, cache = [], {}
    for w in pretok(text):
        if w not in cache:
            s = list(w)
            while len(s) > 1:
                best = min(((rank.get((s[i], s[i + 1]), 1 << 30), i) for i in range(len(s) - 1)))
                if best[0] == 1 << 30:
                    break
                i = best[1]
                s = s[:i] + [s[i] + s[i + 1]] + s[i + 2:]
            cache[w] = [idx[p] for p in s]
        out += cache[w]
    return out


if __name__ == "__main__":
    import sys
    V = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    text = open(TEXT, encoding="utf-8").read().lower()
    pieces, merges = train_bpe(text, V)
    ids = encode(text, pieces, merges)
    assert "".join(pieces[i] for i in ids) == text
    print(f"vocab {len(pieces)}: {len(text)} chars -> {len(ids)} tokens ({len(text) / len(ids):.2f} chars/token)")
    print("longest pieces:", sorted(pieces, key=len)[-25:])
    json.dump({"pieces": pieces, "merges": merges}, open(f"bpe{V}.json", "w"))
