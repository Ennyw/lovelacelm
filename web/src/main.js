// LovelaceLM page: the live story (anyone with a Preprod wallet can write the next word) and a replay of the first runs.
import { setup as setupXray } from "./xray.js";
const $ = (id) => document.getElementById(id);
const EXPLORER = "https://preprod.cardanoscan.io/transaction/";
const FAUCET = "https://docs.cardano.org/cardano-testnets/tools/faucet";
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
if (reduce) { $("bg").removeAttribute("autoplay"); $("bg").pause(); }

// ---------------------------------------------------------------- the live story
const ui = { chain: null, story: null, wallet: null, busy: false, fresh: "", lastTx: null };
const msg = (html, err = false) => { $("msg").innerHTML = html; $("msg").classList.toggle("err", err); };
const txLink = (h, label = "view transaction") => `<a href="${EXPLORER + h}" target="_blank" rel="noopener">${label} ↗</a>`;

// Lucid and its WebAssembly are a few MB, so they load after the page has drawn
let chainP = null;
const chainReady = () => (chainP ??= (async () => {
  const [{ makeChain }, { makeModel }, cfg, quant] = await Promise.all([
    import("./chain.js"), import("./model.js"), import("./config.json").then((m) => m.default), import("./quant.json").then((m) => m.default)]);
  ui.chain = await makeChain({ koiosUrl: location.origin + "/api/koios", cfg, model: makeModel(quant) });
  return ui.chain;
})());

function drawStory() {
  const s = ui.story;
  if (!s) { $("story").className = "story loading"; $("story").textContent = "No story on the chain yet. Start the first one."; return; }
  const p = s.promptText, t = s.text, fresh = ui.fresh && t.endsWith(ui.fresh) ? ui.fresh : "";
  const body = t.slice(p.length, t.length - fresh.length);
  const nl = (x) => esc(x).replace(/\n/g, '<span class="nl">↵</span>\n');
  $("story").className = "story";
  $("story").innerHTML = `<span class="p">${nl(t.slice(0, Math.min(p.length, t.length)))}</span>${nl(body)}${fresh ? `<span class="fresh">${nl(fresh)}</span>` : ""}${s.finished ? "" : '<span class="caret"></span>'}`;
  $("liveTop").innerHTML = `<span><span class="dot${s.finished ? " done" : ""}"></span><b>${s.finished ? "Finished story" : "Live story"}</b></span>` +
    `<span>Word <b>${s.b.pos}</b> of 32</span><span>${txLink(s.utxo.txHash, "latest transaction")}</span>`;
}

function wallets() {
  const c = window.cardano || {}, seen = new Set();
  return Object.entries(c).filter(([k, w]) => w && typeof w.enable === "function" && w.name && !seen.has(w.name) && seen.add(w.name))
    .map(([key, w]) => ({ key, name: w.name, icon: w.icon }));
}

function drawActions() {
  const s = ui.story, act = $("act");
  if (ui.busy) return;
  if (!ui.wallet) {
    const ws = wallets();
    act.innerHTML = ws.length
      ? `<div class="wallets">${ws.map((w) => `<button type="button" class="btn ${ws.length === 1 ? "primary big" : ""}" data-wallet="${esc(w.key)}">${w.icon ? `<img src="${esc(w.icon)}" alt="">` : ""}Connect ${esc(w.name)}</button>`).join("")}</div>
         <span class="hint">Switch your wallet to <b>Preprod</b> first. Each word costs about 2 test ADA, free from the <a href="${FAUCET}" target="_blank" rel="noopener">faucet</a>.</span>`
      : `<a class="btn primary big" href="https://www.lace.io" target="_blank" rel="noopener">Get a Cardano wallet</a>
         <span class="hint">Install a wallet like Lace or Eternl, switch it to <b>Preprod</b>, and grab free test ADA from the <a href="${FAUCET}" target="_blank" rel="noopener">faucet</a>. Then reload.</span>`;
    act.querySelectorAll("[data-wallet]").forEach((b) => b.onclick = () => connect(b.dataset.wallet));
    return;
  }
  if (!s || s.finished) {
    act.innerHTML = `<input class="prompt" id="prompt" maxlength="40" value="juliet:" aria-label="How the new story starts">
      <button type="button" class="btn primary big" id="start">Start a new story</button>
      <span class="hint">Locks about 48 test ADA with the story, plus the fee.</span>`;
    $("start").onclick = start;
    return;
  }
  act.innerHTML = `<button type="button" class="btn primary big" id="write">Write the next word</button><span class="hint">Connected to ${esc(ui.wallet)}. About 2 test ADA.</span>`;
  $("write").onclick = write;
}

async function refresh() {
  try {
    const chain = await chainReady();
    const all = await chain.stories();
    const keep = ui.story && all.find((x) => x.utxo.txHash === ui.story.utxo.txHash);
    ui.story = all.find((x) => !x.finished) ?? keep ?? all[0] ?? null;
    drawStory(); drawActions();
  } catch (e) {
    if (!ui.story) { $("story").className = "story loading"; $("story").textContent = "Couldn't reach Cardano Preprod just now. Trying again shortly."; }
  }
}

async function connect(key) {
  try {
    msg('<span class="spin"></span>Asking your wallet to connect…');
    const api = await window.cardano[key].enable();
    if ((await api.getNetworkId()) !== 0) return msg("Your wallet is on mainnet. Switch it to <b>Preprod</b> in its settings, then connect again.", true);
    const chain = await chainReady();
    chain.lucid.selectWallet.fromAPI(api);
    ui.wallet = window.cardano[key].name;
    msg("");
    drawActions();
  } catch (e) {
    msg(`Couldn't connect: ${esc(e?.info || e?.message || e)}`, true);
  }
}

async function waitFor(hash) {
  for (let i = 0; i < 100; i++) {
    await new Promise((r) => setTimeout(r, 3000));
    try { if (await ui.chain.confirmed(hash)) return true; } catch {}
  }
  return false;
}

function busy(on, label) {
  ui.busy = on;
  if (on) $("act").innerHTML = `<button type="button" class="btn primary big" disabled><span class="spin"></span>${label}</button>`;
}

async function write() {
  const s = ui.story;
  busy(true, "Working out the next word…");
  msg("Your browser is doing the same maths the chain will check. Then your wallet asks you to sign.");
  try {
    const r = await ui.chain.writeNext(s);
    busy(true, "Waiting for the next block…");
    msg(`Sent. The network is checking every multiplication. ${txLink(r.hash)}`);
    ui.fresh = r.piece;
    ui.story = { ...s, text: r.text, b: { ...s.b, pos: s.b.pos + 1 }, utxo: { ...s.utxo, txHash: r.hash } };
    drawStory();
    const ok = await waitFor(r.hash);
    msg(ok ? `The chain accepted it and wrote <b>“${esc(r.piece.replace(/\n/g, "↵"))}”</b>. ${txLink(r.hash)}` : `Still waiting for a block. It'll show up here once it lands. ${txLink(r.hash)}`);
  } catch (e) {
    const t = String(e?.info || e?.message || e);
    if (/declin|reject|cancel|refus/i.test(t)) msg("You cancelled in your wallet. Nothing was sent.");
    else if (/BadInputs|already been spent|UTxO|inputs/i.test(t)) msg("Someone else wrote the next word a moment before you. Here's the story now. Try again!");
    else if (/insufficient|balance|enough/i.test(t)) msg(`Not enough test ADA. Get some free from the <a href="${FAUCET}" target="_blank" rel="noopener">faucet</a>.`, true);
    else msg(`That didn't go through: ${esc(t.slice(0, 220))}`, true);
  } finally {
    ui.busy = false; await refresh();
  }
}

async function start() {
  const p = $("prompt").value.toLowerCase();
  const check = ui.chain.checkPrompt(p);
  if (check.error) return msg(check.error, true);
  busy(true, "Starting the story…");
  msg("Your wallet will ask you to sign. This locks test ADA with the story so the chain can hold its memory.");
  try {
    const h = await ui.chain.startStory(p);
    busy(true, "Waiting for the next block…");
    msg(`Sent. ${txLink(h)}`);
    const ok = await waitFor(h);
    msg(ok ? `New story started. Now write its first word. ${txLink(h)}` : `Still waiting for a block. ${txLink(h)}`);
  } catch (e) {
    const t = String(e?.info || e?.message || e);
    msg(/declin|reject|cancel|refus/i.test(t) ? "You cancelled in your wallet. Nothing was sent." : `That didn't go through: ${esc(t.slice(0, 220))}`, !/declin|reject|cancel|refus/i.test(t));
  } finally {
    ui.busy = false; await refresh();
  }
}

// the claude.ai preview can't reach wallets or the chain: show a snapshot and say where it works
const PREVIEW = document.documentElement.dataset.preview === "1";
if (PREVIEW) {
  $("story").className = "story"; $("story").innerHTML = '<span class="p">juliet</span><span class="caret"></span>';
  $("liveTop").innerHTML = '<span><span class="dot"></span><b>Live story</b></span><span>Snapshot: word <b>3</b> of 32</span>';
  $("act").innerHTML = '<button type="button" class="btn primary big" disabled>Connect a wallet</button><span class="hint">This preview can\'t reach wallets. On the deployed site, this button connects your Preprod wallet.</span>';
} else { drawActions(); refresh(); }
if (!PREVIEW) setInterval(() => { if (!ui.busy && !document.hidden) refresh(); }, 15000);

// ---------------------------------------------------------------- the first runs, replayed
let runs, cur = 0, timer = null;
const confirmedTx = new Set();
const show = (c) => (c === "\n" ? "↵" : c === " " ? "␣" : c);
function tile(s, i) {
  const a = document.createElement("a");
  a.className = "tile" + (s.reading ? " p" : "") + (confirmedTx.has(s.tx) ? " ok" : "");
  a.href = EXPLORER + s.tx; a.target = "_blank"; a.rel = "noopener"; a.dataset.tx = s.tx;
  a.setAttribute("aria-label", `Transaction ${i + 1}, wrote “${s.piece.replace(/\n/g, "new line")}”`);
  a.innerHTML = `<b>${esc([...s.piece].map(show).join(""))}</b><small>${s.tx.slice(0, 8)}</small>`;
  return a;
}
function render(n) {
  const r = runs[cur];
  const read = r.steps.slice(0, n).filter((s) => s.reading).map((s) => s.piece).join("");
  const wrote = r.steps.slice(0, n).filter((s) => !s.reading).map((s) => s.piece).join("");
  $("sentence").innerHTML = `<span class="p">${esc(read)}</span>${esc(wrote).replace(/\n/g, '<span class="nl">↵</span>\n')}<span class="caret"></span>`;
  $("count").innerHTML = `Transaction <b>${n}</b> of ${r.steps.length}, sped up a lot`;
}
function play() {
  clearTimeout(timer);
  const r = runs[cur], rail = $("rail"); rail.textContent = "";
  if (reduce) { r.steps.forEach((s, k) => rail.append(tile(s, k))); render(r.steps.length); return; }
  let i = 0;
  const step = () => {
    if (i >= r.steps.length) return;
    rail.querySelector(".new")?.classList.remove("new");
    const t = tile(r.steps[i], i); t.classList.add("new"); rail.append(t); i++; render(i);
    rail.scrollLeft = rail.scrollWidth;
    timer = setTimeout(step, 170 + Math.random() * 110);
  };
  step();
}
async function checkRuns() {
  const r = runs[cur], hashes = [r.start, ...r.steps.map((s) => s.tx)];
  $("check").disabled = true; $("status").textContent = `Asking Cardano Preprod about ${hashes.length} transactions…`;
  try {
    const res = await fetch("/api/koios/tx_status", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ _tx_hashes: hashes }) });
    if (!res.ok) throw new Error(res.status);
    const rows = await res.json(); let ok = 0, min = Infinity;
    for (const row of rows) if (row.num_confirmations > 0) { confirmedTx.add(row.tx_hash); ok++; min = Math.min(min, row.num_confirmations); }
    document.querySelectorAll(".tile").forEach((a) => confirmedTx.has(a.dataset.tx) && a.classList.add("ok"));
    $("status").innerHTML = ok === hashes.length
      ? `Confirmed: all <b>${ok}</b> transactions are on Cardano Preprod, each buried under at least <b>${min.toLocaleString()}</b> blocks.`
      : `${ok} of ${hashes.length} transactions confirmed.`;
  } catch {
    $("status").textContent = "Couldn't reach the chain just now. Every tile still opens its transaction on Cardanoscan.";
  } finally { $("check").disabled = false; }
}
fetch("runs.json").then((r) => r.json()).then((r) => { runs = r; play(); });
document.querySelectorAll(".seg button").forEach((b) => b.onclick = () => {
  cur = +b.dataset.run; document.querySelectorAll(".seg button").forEach((x) => x.setAttribute("aria-pressed", x === b)); play(); });
$("replay").onclick = play;
$("check").onclick = checkRuns;
setupXray();
