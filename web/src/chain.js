// Reading and writing LovelaceLM stories on Cardano Preprod. Used by the web page (with a CIP-30 wallet)
// and by test_chain.mjs (with the local test wallet), so the page's transactions are the tested ones.
import { Lucid, Koios, Data, Constr } from "@lucid-evolution/lucid";

const ADA = 1_000_000n;
const hexToBytes = (h) => Array.from({ length: h.length / 2 }, (_, i) => parseInt(h.substr(i * 2, 2), 16));
const bytesToHex = (b) => b.map((x) => x.toString(16).padStart(2, "0")).join("");
const latin1 = (s) => bytesToHex([...s].map((c) => c.charCodeAt(0)));

export async function makeChain({ koiosUrl, cfg, model }) {
  const lucid = await Lucid(new Koios(koiosUrl), cfg.network);
  const pieces = cfg.pieces, ctx = cfg.ctx;
  const pieceHex = (t) => latin1(pieces[t]);
  const textOf = (hex) => hexToBytes(hex).map((b) => String.fromCharCode(b)).join("");

  // word-piece encoding, identical to model/bpe.py
  const rank = new Map(cfg.merges.map(([a, b], r) => [a + "\u0000" + b, r]));
  function encode(text) {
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
  }

  const cacheData = (c) => new Constr(0, [c.k0, c.ks0, c.v0, c.k1, c.ks1, c.v1]);
  const brainDatum = (b) => Data.to(new Constr(0, [cacheData(b.cache), BigInt(b.pos), BigInt(b.tok), b.prompt, b.text, b.ys.map(BigInt), b.cop]));
  function readBrain(cbor) {
    const [c, pos, tok, prompt, text, ys, cop] = Data.from(cbor).fields;
    const [k0, ks0, v0, k1, ks1, v1] = c.fields;
    return { cache: { k0, ks0, v0, k1, ks1, v1 }, pos: Number(pos), tok: Number(tok), prompt, text, ys: ys.map(Number), cop };
  }

  let refs = null;
  // the vault can never be spent, so its outputs are fixed; Koios' lookup-by-outref trips Lucid's parser, listing works
  const getRefs = async () => {
    if (refs) return refs;
    const vu = await lucid.utxosAt(cfg.vaultAddr);
    refs = cfg.refs.map((o) => vu.find((u) => u.txHash === o.txHash && u.outputIndex === o.outputIndex));
    if (refs.includes(undefined)) { refs = null; throw new Error("Couldn't find the model's weights on chain."); }
    return refs;
  };

  // every story ever started, newest-looking first: the unfinished one with the most text leads.
  // The contracts now on Preprod let a story name its own checker, whose words nobody checked: leave those out,
  // and anything that isn't a story at all, so neither can break the page.
  const readHonest = (utxo) => { try { const b = readBrain(utxo.datum); return b.cop === cfg.copHash ? b : null; } catch { return null; } };
  async function stories() {
    const us = await lucid.utxosAtWithUnit(cfg.brainAddr, cfg.brainUnit);
    return us.map((utxo) => ({ utxo, b: readHonest(utxo) })).filter((x) => x.b).map(({ utxo, b }) => { return { utxo, b, text: textOf(b.text), promptText: hexToBytes(b.prompt).map((i) => pieces[i]).join(""), finished: b.pos >= ctx }; })
      .sort((a, b) => (a.finished - b.finished) || (b.b.pos - a.b.pos));
  }

  function checkPrompt(p) {
    const ids = encode(p.toLowerCase());
    if (!ids.length) return { error: "Type a few words to start the story." };
    if (ids.includes(-1)) return { error: "Use lower-case letters, spaces and simple punctuation only." };
    if (ids.length > 8) return { error: "Keep the opening short: a few words." };
    return { ids };
  }

  async function startStory(prompt) {
    const { ids, error } = checkPrompt(prompt);
    if (error) throw new Error(error);
    const r = await getRefs();
    const b = { cache: { k0: "", ks0: "", v0: "", k1: "", ks1: "", v1: "" }, pos: 0, tok: ids[0], prompt: bytesToHex(ids), text: pieceHex(ids[0]), ys: [], cop: cfg.copHash };
    const tx = await lucid.newTx()
      .readFrom([r[0]])
      .mintAssets({ [cfg.brainUnit]: 1n }, Data.to(0n))
      .pay.ToContract(cfg.brainAddr, { kind: "inline", value: brainDatum(b) }, { lovelace: 45n * ADA, [cfg.brainUnit]: 1n })
      .pay.ToAddress(cfg.copAddr, { lovelace: 3n * ADA })        // one more worker UTxO, so visitors rarely collide
      .complete();
    return (await tx.sign.withWallet().complete()).submit();
  }

  async function writeNext(story) {
    const { utxo, b } = story;
    if (story.finished) throw new Error("This story is finished. Start a new one.");
    const nb = model.offchain({ pos: b.pos, tok: b.tok, prompt: hexToBytes(b.prompt), cache: b.cache, txid: utxo.txHash });
    const next = { ...b, cache: nb.cache, pos: b.pos + 1, tok: nb.tok, ys: nb.ys, text: b.text + pieceHex(nb.tok) };
    const [r, cops] = await Promise.all([getRefs(), lucid.utxosAt(cfg.copAddr)]);
    const cop = cops[Math.floor(Math.random() * cops.length)];
    const tx = await lucid.newTx()
      .collectFrom([utxo], Data.to(0n))
      .collectFrom([cop], Data.void())
      .readFrom(r)
      .pay.ToContract(cfg.brainAddr, { kind: "inline", value: brainDatum(next) }, { lovelace: utxo.assets.lovelace, [cfg.brainUnit]: 1n })
      .pay.ToAddress(cfg.copAddr, { lovelace: cop.assets.lovelace })
      .complete();
    const hash = await (await tx.sign.withWallet().complete()).submit();
    return { hash, piece: pieces[nb.tok], text: textOf(next.text) };
  }

  async function confirmed(hash) {
    const r = await fetch(`${koiosUrl}/tx_status`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ _tx_hashes: [hash] }) });
    const [st] = await r.json();
    return (st?.num_confirmations ?? 0) >= 1;
  }

  return { lucid, stories, startStory, writeNext, confirmed, checkPrompt, textOf };
}
