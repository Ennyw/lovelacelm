// Word-piece encoding, identical to wordpiece/model/bpe.py: text -> piece numbers (-1 for a letter the model doesn't know).
export function makeEncoder(merges, pieces) {
  const rank = new Map(merges.map(([a, b], r) => [a + "\u0000" + b, r]));
  return (text) => {
    const out = [];
    for (const w of text.match(/ ?[a-z']+| ?[^a-z' \n]+|\n| /g) ?? []) {
      let s = [...w];
      while (s.length > 1) {
        let best = Infinity, bi = -1;
        for (let i = 0; i < s.length - 1; i++) { const r = rank.get(s[i] + "\u0000" + s[i + 1]); if (r !== undefined && r < best) { best = r; bi = i; } }
        if (bi < 0) break;
        s = [...s.slice(0, bi), s[bi] + s[bi + 1], ...s.slice(bi + 2)];
      }
      for (const p of s) out.push(pieces.indexOf(p));
    }
    return out;
  };
}
