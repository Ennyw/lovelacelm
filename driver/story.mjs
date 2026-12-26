// Read a story from any of its transactions, and re-check it against the model. Shared by both drivers.
//
// Nothing here trusts the contracts. Version 1 of them can be tricked (see FINDINGS.md), so the datum of one
// transaction shows what a story says, not that the model wrote it. `verifyStory` walks back to the transaction that
// started the story and works out every state again; only then is each token known to be the model's own.
const NAME = Buffer.from("brain").toString("hex");

// Koios sometimes returns lists as JSON strings
const list = (x) => (typeof x === "string" ? JSON.parse(x) : x ?? []);
const has = (o, policy) => list(o.asset_list).some((a) => a.policy_id === policy && a.asset_name === NAME && BigInt(a.quantity) > 0n);

// Koios gives a datum as JSON (`value`) and may leave its raw bytes out, so states are read from the JSON
function stateOf(value) {
  const f = value?.fields, c = f?.[0]?.fields;
  if (value?.constructor !== 0 || f?.length !== 7 || c?.length !== 6) throw new Error("the datum is not a story");
  const [k0, ks0, v0, k1, ks1, v1] = c.map((x) => x.bytes);
  return {
    cache: { k0, ks0, v0, k1, ks1, v1 }, pos: Number(f[1].int), tok: Number(f[2].int),
    prompt: f[3].bytes, text: f[4].bytes, ys: f[5].list.map((x) => Number(x.int)), cop: f[6].bytes,
  };
}

// the same JSON from Lucid's decoded data, for transactions on the emulator
export function datumJson(d) {
  if (typeof d === "bigint") return { int: Number(d) };
  if (typeof d === "string") return { bytes: d };
  if (Array.isArray(d)) return { list: d.map(datumJson) };
  return { constructor: d.index, fields: d.fields.map(datumJson) };
}

export function koios(url) {
  return async (hash) => {
    const r = await fetch(`${url}/tx_info`, {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ _tx_hashes: [hash], _inputs: true, _assets: true, _scripts: true }),
    });
    if (!r.ok) throw new Error(`Koios answered ${r.status}`);
    const [tx] = await r.json();
    if (!tx) throw new Error(`transaction not found: ${hash}`);
    return tx;
  };
}

// the story in a transaction: an output holding a "brain" token issued by the very script it sits at
export function storyIn(tx) {
  const found = tx.outputs.filter((o) => o.inline_datum && o.payment_addr?.cred && has(o, o.payment_addr.cred));
  if (!found.length) throw new Error(`no story in transaction ${tx.tx_hash}`);
  if (found.length > 1) throw new Error(`more than one story in transaction ${tx.tx_hash}`);
  const [o] = found;
  return { tx: tx.tx_hash, index: Number(o.tx_index), policy: o.payment_addr.cred, state: stateOf(o.inline_datum.value) };
}

// h: { getTx, brainDatum, genesisOf(promptHex, copHash), nextBrain, ctx }; cop: the real checker's hash
export async function verifyStory(h, hash, cop) {
  const steps = [];
  let tx = await h.getTx(hash);
  const { policy } = storyIn(tx);
  for (;;) {
    if (list(tx.plutus_contracts).some((c) => c.valid_contract === false)) throw new Error(`the network rejected ${tx.tx_hash}`);
    const s = storyIn(tx);
    steps.unshift(s);
    const from = tx.inputs.filter((i) => has(i, policy));
    if (!from.length) break;
    if (from.length > 1) throw new Error(`${tx.tx_hash} spends more than one story`);
    if (steps.length > h.ctx + 1) throw new Error("longer than any real story");
    tx = await h.getTx(from[0].tx_hash);
    const prev = storyIn(tx);
    if (prev.index !== Number(from[0].tx_index)) throw new Error(`the token in ${s.tx} did not come from a story state`);
  }
  const same = (a, b) => h.brainDatum(a) === h.brainDatum(b);
  const [first] = steps;
  if (!same(first.state, h.genesisOf(first.state.prompt, cop))) throw new Error(`${first.tx} is not an honest start`);
  for (let i = 1; i < steps.length; i++) {
    const [prev, now] = [steps[i - 1], steps[i]];
    if (!same(now.state, h.nextBrain(prev.state, prev.tx))) throw new Error(`${now.tx} is not what the model does next`);
  }
  return steps;
}
