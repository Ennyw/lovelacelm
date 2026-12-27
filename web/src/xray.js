// "Open its head": the model running in this browser, with its attention, its neurons and its second choices on show.
import { makeModel } from "./model.js";
import { makeEncoder } from "./bpe.js";
import { makeThought } from "./thought.js";
import { makeVoice } from "./sound.js";

const $ = (id) => document.getElementById(id);
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const show = (p) => p.replace(/\n/g, "↵");
const label = (p) => (p === "\n" ? "new line" : p === " " ? "a space" : p.trim());
const COLORS = ["143,208,255", "255,176,120"];

let mind = null, encode = null, at = 0, timer = null, ears = null, voice = null, aloud = false;
// nothing makes a noise until someone asks for it
const heard = () => { if (aloud) voice.play(mind.steps[at]); };

async function load() {
  if (mind) return;
  const Q = (await import("./quant.json")).default;
  mind = makeThought(makeModel(Q));
  encode = makeEncoder(Q.merges, Q.chars);
}

const seed = () => crypto.getRandomValues(new Uint32Array(1))[0];
const playing = () => timer !== null;
function stop() { clearTimeout(timer); timer = null; $("xPlay").textContent = mind.full ? "Write another" : "Carry on"; }
function run() {
  $("xPlay").textContent = "Pause";
  timer = setTimeout(() => {
    mind.write(seed()); at = mind.steps.length - 1; draw(); heard();
    if (mind.full) stop(); else run();
  }, 620);
}
function begin() {
  const ids = encode($("xPrompt").value.toLowerCase());
  const err = !ids.length ? "Type a few words for it to start from." : ids.includes(-1) ? "It only knows small letters and simple punctuation." : ids.length > 12 ? "That's a lot for a small mind. Try fewer words." : "";
  $("xNote").textContent = err || $("xNote").dataset.text;
  $("xNote").classList.toggle("err", !!err);
  if (err) return false;
  mind.start(ids); at = ids.length - 1;
  if (reduce) while (!mind.full) { mind.write(seed()); at = mind.steps.length - 1; }
  draw();
  return true;
}

function draw() {
  const box = $("xWords"), step = mind.steps[at];
  box.replaceChildren(...mind.steps.map((s, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "piece" + (i < mind.promptLen ? " p" : "") + (i === at ? " at" : "") + (i > at ? " later" : "");
    b.textContent = show(s.piece);
    b.setAttribute("aria-label", `Piece ${i + 1}, ${label(s.piece)}. Look at this moment`);
    b.onclick = () => { stop(); at = i; draw(); heard(); };
    return b;
  }));
  $("xCount").innerHTML = `Reading piece <b>${at + 1}</b> of ${mind.CTX}`;

  // the 128 neurons of the hidden layer: 0 is asleep, 255 is as loud as it gets
  const cv = $("xBrain"), dpr = Math.min(2, devicePixelRatio || 1), w = cv.clientWidth, cols = 16, cell = w / cols, h = cell * (128 / cols);
  cv.width = w * dpr; cv.height = h * dpr; cv.style.height = `${h}px`;
  const c = cv.getContext("2d"); c.scale(dpr, dpr);
  step.fires.forEach((v, i) => {
    const x = (i % cols + .5) * cell, y = (Math.floor(i / cols) + .5) * cell, a = v / 255;
    c.fillStyle = `rgba(143,208,255,${.1 + .9 * a})`;
    if (a > .35) { c.shadowColor = "rgba(143,208,255,.9)"; c.shadowBlur = 14 * a; } else c.shadowBlur = 0;
    c.beginPath(); c.arc(x, y, cell * (.13 + .25 * a), 0, 7); c.fill();
  });
  const awake = step.fires.filter((v) => v > 0).length;
  $("xAwake").innerHTML = `<b>${awake}</b> of 128 neurons awake`;

  // what it might write next; tapping one takes that road instead
  const next = mind.steps[at + 1], top = step.odds.slice(0, 6);
  if (next && !top.some((o) => o.tok === next.tok)) top[5] = step.odds.find((o) => o.tok === next.tok);
  $("xNext").replaceChildren(...top.map((o) => {
    const li = document.createElement("li"), b = document.createElement("button");
    b.type = "button"; b.disabled = at + 1 >= mind.CTX;
    b.className = next?.tok === o.tok ? "took" : "";
    b.style.setProperty("--p", `${Math.max(1, (o.p / step.odds[0].p) * 100)}%`);
    b.innerHTML = "<span></span><em></em>";
    b.firstChild.textContent = o.piece === " " ? "␣" : show(o.piece).trim();
    b.lastChild.textContent = `${(o.p * 100).toFixed(o.p < .1 ? 1 : 0)}%`;
    b.setAttribute("aria-label", `${label(o.piece)}, ${(o.p * 100).toFixed(1)} percent${next?.tok === o.tok ? ", what it wrote" : ". Write this instead"}`);
    b.onclick = () => { clearTimeout(timer); mind.detour(at, o.tok); at = mind.steps.length - 1; draw(); heard(); if (!reduce && !mind.full) run(); else stop(); };
    li.append(b);
    return li;
  }));
  $("xNextTitle").textContent = next ? "What it could have written" : "What it might write next";
  arcs();
}

// Lines from the piece it's reading back to the pieces each attention head is looking at.
function arcs() {
  const svg = $("xArcs"), box = $("xStage").getBoundingClientRect(), els = [...$("xWords").children];
  svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
  const spot = (i) => { const r = els[i].getBoundingClientRect(); return [r.left - box.left + r.width / 2, r.top - box.top]; };
  const [x2, y2] = spot(at);
  let out = "";
  mind.steps[at].looks.forEach((look, h) => look.forEach((a, i) => {
    if (a < .04 || i === at) return;
    const [x1, y1] = spot(i), lift = Math.min(y1, y2) - 14 - Math.min(46, Math.abs(x2 - x1) * .16) - h * 9;
    out += `<path d="M${x1} ${y1 + 4}C${x1} ${lift} ${x2} ${lift} ${x2} ${y2 + 4}" stroke="rgba(${COLORS[h]},${Math.min(1, .2 + a)})" stroke-width="${1 + a * 7}"/>`;
  }));
  svg.innerHTML = out;
}

export function setup() {
  $("xPlay").onclick = async () => {
    await load();
    if (playing()) return stop();
    if (!mind.steps.length || mind.full) { if (!begin()) return; if (mind.full) return stop(); }
    run();
  };
  $("xForm").onsubmit = async (e) => {
    e.preventDefault(); await load();
    clearTimeout(timer); timer = null;
    if (begin()) { if (mind.full) stop(); else run(); }
  };
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) $("xHear").remove();
  else $("xHear").onclick = async () => {
    if (!ears) { ears = new AC(); voice = makeVoice(ears); }
    const on = aloud = !aloud;
    await (on ? ears.resume() : ears.suspend());
    $("xHear").textContent = on ? "Sound off" : "Hear it think"; $("xHear").setAttribute("aria-pressed", on);
    if (!on) return;
    await load();
    if (mind.full) { if (begin() && !mind.full) run(); } else if (mind.steps.length && !playing()) heard();
  };
  let w = innerWidth;
  addEventListener("resize", () => { if (innerWidth !== w && mind?.steps.length) { w = innerWidth; draw(); } });
  // start thinking when it's scrolled to, so nobody has to find the button first
  const seen = new IntersectionObserver(async ([e]) => { if (!e.isIntersecting) return; seen.disconnect(); await load(); await document.fonts?.ready; if (!mind.steps.length && begin() && !mind.full) run(); else if (mind.full) stop(); }, { threshold: .35 });
  seen.observe($("xStage"));
}
