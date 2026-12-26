// One train of thought: the pieces written so far and what the model was doing at each of them.
// Used by the "Open its head" section. Same integer model as the chain, so the odds shown are the real ones.
export function makeThought(model) {
  const { chars, CTX } = model;
  let steps = [], promptLen = 0;

  // Read one piece and note everything worth showing.
  function read(tok, picked) {
    const pos = steps.length, before = pos ? steps[pos - 1].state : model.blank();
    const { state, logits, looks, fires } = model.step(before, tok, pos);
    const w = model.chances(logits), total = w.reduce((a, b) => a + b, 0);
    const odds = w.map((x, i) => ({ tok: i, piece: chars[i], p: x / total })).sort((a, b) => b.p - a.p || b.tok - a.tok);
    steps.push({ tok, piece: chars[tok], picked, state, logits, looks, fires, odds });
  }
  const last = () => steps[steps.length - 1];
  return {
    start(ids) { steps = []; promptLen = ids.length; for (const t of ids) read(t, null); },
    /** Write the next piece. `seed` plays the part of the transaction id on chain. */
    write(seed) { const s = last(), tok = model.sample(s.logits, seed); read(tok, s.odds.find((o) => o.tok === tok).p); },
    /** Go back to just after piece `i`, then carry on with `tok` instead of what it wrote. */
    detour(i, tok) { const p = steps[i].odds.find((o) => o.tok === tok).p; steps.length = i + 1; promptLen = Math.min(promptLen, i + 1); read(tok, p); },
    get steps() { return steps; },
    get promptLen() { return promptLen; },
    get full() { return steps.length >= CTX; },
    CTX,
  };
}
