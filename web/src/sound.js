// What a thought sounds like. Each neuron has its own note, so the same thought always plays the same way:
// left to right along a row climbs the scale, and the harder a neuron fires the louder it is.
const SCALE = [0, 3, 5, 7, 10];            // minor pentatonic: no two of these ever clash
const LOW = 45;                            // A2, in MIDI numbers
const hz = (n) => 440 * 2 ** ((n - 69) / 12);

/** The neurons worth hearing in one step, and the bass note under them. Times are in seconds. */
export function score(step, most = 9) {
  const loud = step.fires.map((v, i) => [v / 255, i]).filter(([v]) => v > 0).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, most);
  const notes = loud.sort((a, b) => a[1] % 16 - b[1] % 16 || a[1] - b[1]).map(([v, i], k) => {
    const n = i % 16 + 3;                  // 16 columns of the picture are 16 notes of the scale
    return { neuron: i, note: LOW + 12 * Math.floor(n / 5) + SCALE[n % 5], loud: v, at: k * .058, pan: (i % 16) / 7.5 - 1 };
  });
  return { bass: LOW - 12 + SCALE[step.tok % 5], sure: step.odds[0].p, notes };
}

/** Plays steps through an audio context (a live one, or an offline one for making a recording). */
export function makeVoice(ctx) {
  const out = ctx.createGain(), wet = ctx.createGain(), echo = ctx.createDelay(1), back = ctx.createGain(), dark = ctx.createBiquadFilter(), limit = ctx.createDynamicsCompressor();
  out.gain.value = .5; wet.gain.value = .32; echo.delayTime.value = .31; back.gain.value = .42; dark.type = "lowpass"; dark.frequency.value = 1900;
  out.connect(limit); out.connect(echo); echo.connect(dark); dark.connect(back); back.connect(echo); dark.connect(wet); wet.connect(limit); limit.connect(ctx.destination);
  const ring = (f, t, len, vol, pan, type) => {
    const o = ctx.createOscillator(), g = ctx.createGain(), p = ctx.createStereoPanner?.();
    o.type = type; o.frequency.value = f;
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + .008); g.gain.exponentialRampToValueAtTime(.0001, t + len);
    o.connect(g); if (p) { p.pan.value = pan * .7; g.connect(p); p.connect(out); } else g.connect(out);
    o.start(t); o.stop(t + len + .02);
  };
  return {
    play(step, t = ctx.currentTime + .02) {
      const s = score(step);
      // the bass is firm when the model is sure of what comes next and faint when it's guessing
      ring(hz(s.bass), t, 1.1, .12 + .3 * s.sure, 0, "sine"); ring(hz(s.bass + 12), t, .5, .05 * s.sure, 0, "triangle");
      for (const n of s.notes) { ring(hz(n.note), t + n.at, .75, .05 + .17 * n.loud, n.pan, "triangle"); ring(hz(n.note + 12), t + n.at, .28, .05 * n.loud, n.pan, "sine"); }
    },
  };
}
