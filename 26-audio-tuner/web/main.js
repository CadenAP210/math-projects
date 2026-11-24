import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = ["tunefx/__init__.py", "tunefx/tones.py", "tunefx/pitch.py", "tunefx/filters.py", "tunefx/effects.py",
  "tunefx/measure.py", "tunefx/vocoder.py", "web/__init__.py", "web/bridge.py"].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every pitch, filter and effect on this page is computed in it.");
runtime.ready.then(() => runtime.call("warm")).catch(() => {});

const reduced = prefersReducedMotion();
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const minus = (s) => String(s).replace(/-/g, "−");
const signed = (x, d = 1) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
const noteName = (m) => `${NAMES[((m % 12) + 12) % 12]}${Math.floor(m / 12) - 1}`;
const midiToFreq = (m) => 440 * 2 ** ((m - 69) / 12);
const freqToMidi = (f) => 69 + 12 * Math.log2(f / 440);
const LABEL = { yin: "YIN", autocorrelation: "Autocorrelation", unbiased: "Unbiased autocorrelation", fft: "FFT peak" };

const theme = () => ({
  ink: cssColor("--ink"), soft: cssColor("--ink-soft"), faint: cssColor("--ink-faint"), rule: cssColor("--rule"),
  panel: cssColor("--panel"), eq: cssColor("--eq"), echo: cssColor("--echo"), verb: cssColor("--verb"),
  tune: cssColor("--tune"), neon: cssColor("--neon"), cin: cssColor("--chart-in"), cout: cssColor("--chart-out"),
});
let T = theme();

// --------------------------------------------------------------------------------------- audio plumbing

function enc(f32) {
  const u8 = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}

function dec(b64) {
  const s = atob(b64);
  const u8 = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u8[i] = s.charCodeAt(i);
  return new Float32Array(u8.buffer);
}

let RATE = 48000; // until an AudioContext exists; then its own rate
let A = null; // { ctx, tap, pedals }
let audioP = null;

function audio() {
  if (!audioP) {
    audioP = (async () => {
      const ctx = new AudioContext({ latencyHint: "interactive" });
      await ctx.audioWorklet.addModule("./worklet.js");
      const tap = new AudioWorkletNode(ctx, "tap", { processorOptions: { chunk: 1024 } });
      tap.port.onmessage = ({ data }) => onTunerChunk(data);
      const sink = ctx.createGain();
      sink.gain.value = 0;
      tap.connect(sink).connect(ctx.destination); // keeps the tap pulled by the graph without making a sound
      A = { ctx, tap };
      if (ctx.sampleRate !== RATE) {
        RATE = ctx.sampleRate;
        redesign();
        refreshEcho();
        refreshRoom();
      }
      return A;
    })();
  }
  return audioP.then(async (a) => {
    if (a.ctx.state !== "running") await a.ctx.resume();
    return a;
  });
}

let micP = null;
async function mic() {
  const { ctx } = await audio();
  if (!micP) {
    micP = navigator.mediaDevices
      .getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } })
      .then((stream) => ({ stream, source: ctx.createMediaStreamSource(stream) }))
      .catch((err) => {
        micP = null;
        throw err;
      });
  }
  return micP;
}

function micMessage(err) {
  return err && err.name === "NotAllowedError"
    ? "The browser didn't allow the microphone. Allow it in the address bar and try again."
    : "No microphone was found.";
}

let playing = null;
function stopPlaying() {
  if (playing) {
    try {
      playing.stop();
    } catch {}
    playing = null;
  }
}

async function play(samples, also = []) {
  const { ctx } = await audio();
  stopPlaying();
  const buf = ctx.createBuffer(1, samples.length, RATE);
  buf.copyToChannel(samples, 0);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  src.connect(ctx.destination);
  for (const node of also) src.connect(node);
  src.start();
  playing = src;
  return src;
}

/** Capture `seconds` of microphone audio. */
async function record(seconds, onTick) {
  const { ctx } = await audio();
  const { source } = await mic();
  const node = new AudioWorkletNode(ctx, "tap", { processorOptions: { chunk: 2048 } });
  const sink = ctx.createGain();
  sink.gain.value = 0;
  const total = Math.round(seconds * ctx.sampleRate);
  const out = new Float32Array(total);
  let filled = 0;
  return new Promise((resolve) => {
    node.port.onmessage = ({ data }) => {
      const n = Math.min(data.length, total - filled);
      out.set(data.subarray(0, n), filled);
      filled += n;
      if (onTick) onTick(filled / total);
      if (filled >= total) {
        source.disconnect(node);
        node.disconnect();
        resolve(out);
      }
    };
    source.connect(node);
    node.connect(sink).connect(ctx.destination);
  });
}

// --------------------------------------------------------------------------------------- tuner

const frameSize = () => (RATE > 50000 ? 4096 : 2048);
let ring = new Float32Array(2048);
let busy = false;
const tuner = { cents: 0, shown: 0, active: false, lastHeard: 0, history: [], hz: null };

function onTunerChunk(chunk) {
  const n = frameSize();
  if (ring.length !== n) ring = new Float32Array(n);
  const k = Math.min(chunk.length, n);
  ring.copyWithin(0, k);
  ring.set(chunk.subarray(chunk.length - k), n - k);
  if (!busy) analyse();
}

async function analyse() {
  busy = true;
  try {
    const res = await runtime.call("pitch", { samples: enc(ring), rate: RATE, method: radio("method") });
    showReading(res);
  } catch (err) {
    console.error(err);
  } finally {
    busy = false;
  }
}

function showReading(res) {
  const now = performance.now();
  if (res.freq) {
    // Median of the last few readings in cents, ignoring anything more than half an octave from the newest.
    tuner.history = [...tuner.history, res.freq].slice(-5);
    const ref = res.freq;
    const near = tuner.history.filter((f) => Math.abs(1200 * Math.log2(f / ref)) < 600).map((f) => Math.log2(f)).sort((a, b) => a - b);
    const f = 2 ** near[Math.floor(near.length / 2)];
    const m = Math.round(freqToMidi(f));
    const c = 1200 * Math.log2(f / midiToFreq(m));
    tuner.cents = c;
    tuner.active = true;
    tuner.lastHeard = now;
    tuner.hz = f;
    $("note").textContent = noteName(m);
    $("cents").textContent = Math.abs(c) < 1 ? "in tune" : `${signed(c)} cents ${c > 0 ? "sharp" : "flat"}`;
    $("hz").textContent = `${f.toFixed(2)} Hz`;
    $("strobe-box").dataset.inTune = String(Math.abs(c) < 2);
    noteForGuitar(f);
  } else if (now - tuner.lastHeard > 900) {
    tuner.active = false;
    tuner.history = [];
    $("note").textContent = "–";
    $("cents").textContent = res.level > 3e-4 ? "no clear pitch" : "listening for a string";
    $("hz").textContent = "";
    $("strobe-box").dataset.inTune = "false";
    endGuitarNote();
  }
  if (res.curve) drawDetector(res);
}

// The strobe: three rings of bands at 1, 2 and 4 times the pattern density, as on a strobe disc. Their apparent
// motion is the beat between the note and the target, so it is proportional to the error in cents; in tune,
// they stand still.
const strobe = { phase: [0, 0, 0], last: performance.now() };

function drawStrobe() {
  const canvas = $("strobe");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  const now = performance.now();
  const dt = Math.min(0.1, (now - strobe.last) / 1000);
  strobe.last = now;
  const active = tuner.active && now - tuner.lastHeard < 1500;
  tuner.shown += (tuner.cents - tuner.shown) * Math.min(1, dt * 10);
  ctx.fillStyle = "#101415";
  ctx.fillRect(0, 0, w, h);
  const rows = 3;
  const top = h * 0.1;
  const rowH = (h * 0.56) / rows;
  for (let r = 0; r < rows; r++) {
    const period = 72 / 2 ** r;
    if (reduced) strobe.phase[r] = active ? tuner.shown * 0.9 * 2 ** r : 0;
    else if (active) strobe.phase[r] += tuner.shown * 2.2 * 2 ** r * dt;
    const y = top + r * (rowH + 6);
    const glow = active ? 1 : 0.18;
    const grad = ctx.createLinearGradient(0, y, 0, y + rowH);
    grad.addColorStop(0, `rgba(255,140,60,${0.55 * glow})`);
    grad.addColorStop(0.5, `rgba(255,123,34,${glow})`);
    grad.addColorStop(1, `rgba(255,140,60,${0.55 * glow})`);
    ctx.fillStyle = grad;
    const off = ((strobe.phase[r] % period) + period) % period;
    for (let x = -period + off; x < w + period; x += period) ctx.fillRect(x, y, period / 2, rowH);
  }
  // centre index and a vignette, like the window of a strobe unit
  ctx.fillStyle = "rgba(255,230,210,0.35)";
  ctx.fillRect(w / 2 - 0.5, top - 8, 1, rows * (rowH + 6) + 4);
  const v = ctx.createLinearGradient(0, 0, w, 0);
  v.addColorStop(0, "rgba(16,20,21,0.95)");
  v.addColorStop(0.12, "rgba(16,20,21,0)");
  v.addColorStop(0.88, "rgba(16,20,21,0)");
  v.addColorStop(1, "rgba(16,20,21,0.95)");
  ctx.fillStyle = v;
  ctx.fillRect(0, 0, w, h);
  requestAnimationFrame(drawStrobe);
}
requestAnimationFrame(drawStrobe);

function axes(ctx, w, h, pad) {
  ctx.strokeStyle = T.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, h - pad.b + 0.5);
  ctx.lineTo(w - pad.r, h - pad.b + 0.5);
  ctx.stroke();
}

function drawDetector(res) {
  const { ctx, width: w, height: h } = fitCanvas($("detector"));
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 8, r: 8, t: 12, b: 24 };
  const cv = res.curve;
  const vals = cv.values;
  const n = vals.length;
  ctx.font = "12px 'Atkinson Hyperlegible', sans-serif";
  axes(ctx, w, h, pad);
  let xOf;
  let yOf;
  if (cv.kind === "lag") {
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    const ymin = Math.min(0, lo);
    const ymax = Math.max(1, hi);
    xOf = (i) => pad.l + (i / (n - 1)) * (w - pad.l - pad.r);
    yOf = (v) => pad.t + (1 - (v - ymin) / (ymax - ymin)) * (h - pad.t - pad.b);
    if (cv.threshold != null) {
      ctx.strokeStyle = T.faint;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, yOf(cv.threshold));
      ctx.lineTo(w - pad.r, yOf(cv.threshold));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = T.soft;
    ctx.textAlign = "left";
    ctx.fillText(`lag ${(cv.start / RATE * 1000).toFixed(1)} ms`, pad.l, h - 6);
    ctx.textAlign = "right";
    ctx.fillText(`${((cv.start + n) / RATE * 1000).toFixed(1)} ms`, w - pad.r, h - 6);
  } else {
    xOf = (i) => pad.l + (i / (n - 1)) * (w - pad.l - pad.r);
    yOf = (v) => pad.t + (1 - v) * (h - pad.t - pad.b);
    ctx.fillStyle = T.soft;
    ctx.textAlign = "left";
    ctx.fillText("0 Hz", pad.l, h - 6);
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(n * cv.step)} Hz`, w - pad.r, h - 6);
  }
  ctx.strokeStyle = T.ink;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  for (let i = 0; i < n; i++) (i ? ctx.lineTo : ctx.moveTo).call(ctx, xOf(i), yOf(vals[i]));
  ctx.stroke();
  if (cv.pick != null) {
    const i = cv.kind === "lag" ? cv.pick - cv.start : cv.pick / cv.step;
    if (i >= 0 && i < n) {
      ctx.strokeStyle = T.neon;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(xOf(i), pad.t);
      ctx.lineTo(xOf(i), h - pad.b);
      ctx.stroke();
    }
  }
  const method = radio("method");
  const what = {
    yin: "YIN's normalised difference d′(τ). The pitch is the first dip below the dashed threshold.",
    autocorrelation: "Autocorrelation r(τ). The pitch is the highest peak.",
    unbiased: "Unbiased autocorrelation. Peaks at one, two and three periods are all about as tall; watch it pick the wrong one.",
    fft: "Magnitude spectrum. The pitch is the tallest peak, which is the loudest partial, not necessarily the fundamental.",
  }[method];
  $("detector-caption").textContent = `${what}${res.freq ? ` This frame: ${res.freq.toFixed(2)} Hz.` : ""}`;
}

for (const input of document.querySelectorAll('input[name="method"]')) {
  input.addEventListener("change", () => {
    tuner.history = [];
  });
}

$("listen").addEventListener("click", async () => {
  const btn = $("listen");
  const on = btn.getAttribute("aria-pressed") !== "true";
  try {
    const { tap } = await audio();
    const { source } = await mic();
    if (on) source.connect(tap);
    else source.disconnect(tap);
    btn.setAttribute("aria-pressed", String(on));
    btn.querySelector(".power-text").textContent = on ? "Listening. Click to stop" : "Listen with the microphone";
  } catch (err) {
    $("string-note").textContent = micMessage(err);
  }
});

let toneSeed = 1;
for (const btn of document.querySelectorAll(".strings button")) {
  btn.addEventListener("click", async () => {
    const midi = Number(btn.dataset.midi);
    const { tap } = await audio();
    let detune = Math.round((Math.random() * 2 - 1) * 25);
    if (Math.abs(detune) < 4) detune = detune < 0 ? -7 : 7;
    const weak = $("weak").checked;
    const t = await runtime.call("tone", { midi, rate: RATE, detune, weak, seed: toneSeed++ });
    tuner.history = [];
    play(dec(t.audio), [tap]);
    const dir = detune > 0 ? "sharp" : "flat";
    $("string-note").textContent = `Playing ${noteName(midi)}, ${Math.abs(detune)} cents ${dir}${weak ? " with a weak fundamental" : ""}. The string's stiffness adds a cent or two more.`;
  });
}

// --------------------------------------------------------------------------------------- your guitar

const STANDARD = [["E2", 40], ["A2", 45], ["D3", 50], ["G3", 55], ["B3", 59], ["E4", 64]];
const heard = new Map(); // string → readings in the current note
let currentString = null;

function guitarTable() {
  const body = $("yours").querySelector("tbody");
  body.innerHTML = STANDARD.map(([name, m]) => `<tr data-s="${name}"><td>${name}</td><td>${midiToFreq(m).toFixed(2)} Hz</td><td class="heard">–</td><td class="off">–</td></tr>`).join("");
}
guitarTable();

function noteForGuitar(f) {
  if ($("listen").getAttribute("aria-pressed") !== "true") return; // only the reader's own guitar fills the table
  let best = null;
  for (const [name, m] of STANDARD) {
    const c = 1200 * Math.log2(f / midiToFreq(m));
    if (Math.abs(c) < 250 && (!best || Math.abs(c) < Math.abs(best.c))) best = { name, c };
  }
  if (!best) return;
  if (currentString !== best.name) endGuitarNote();
  currentString = best.name;
  const list = heard.get(best.name) || [];
  list.push(f);
  heard.set(best.name, list.slice(-80));
  if (list.length % 6 === 0) settleString(best.name);
}

function endGuitarNote() {
  if (currentString) settleString(currentString);
  currentString = null;
}

async function settleString(name) {
  const readings = heard.get(name) || [];
  if (readings.length < 6) return;
  const res = await runtime.call("guitar_check", { readings });
  if (!res.ok) return;
  const m = STANDARD.find(([n]) => n === name)[1];
  const c = 1200 * Math.log2(res.freq / midiToFreq(m));
  const row = $("yours").querySelector(`tr[data-s="${name}"]`);
  row.querySelector(".heard").textContent = `${res.freq.toFixed(2)} Hz`;
  const off = row.querySelector(".off");
  off.textContent = Math.abs(c) < 2 ? "in tune" : `${signed(c)} ¢ ${c > 0 ? "sharp" : "flat"}`;
  off.className = `off ${Math.abs(c) < 3 ? "off-ok" : c > 0 ? "off-sharp" : "off-flat"}`;
}

// --------------------------------------------------------------------------------------- accuracy table

metricsP.then((M) => {
  const methods = ["fft", "autocorrelation", "unbiased", "yin"];
  const head = `<thead><tr><th scope="col">String</th>${methods.map((k) => `<th scope="col" class="${k}">${LABEL[k]}</th>`).join("")}</tr></thead>`;
  const rows = M.strings
    .map((r) => {
      const cells = methods
        .map((k) => {
          const v = r[k];
          const med = v.median_abs == null ? "–" : `${v.median_abs.toFixed(1)}¢`;
          const g = Math.round(100 * v.octave_errors);
          return `<td class="${k}">${med}<span class="gross${g >= 5 ? " bad" : ""}">${g}%</span></td>`;
        })
        .join("");
      return `<tr><th scope="row">${r.string}</th>${cells}</tr>`;
    })
    .join("");
  $("accuracy").insertAdjacentHTML("beforeend", head + `<tbody>${rows}</tbody>`);
  const ideal = M.ideal;
  const worst = Math.max(...Object.values(ideal).map((o) => Math.abs(o.yin)));
  $("accuracy-note").textContent = `Errors are against the string's lowest partial. YIN's remaining cent or so is real: a stiff string's upper partials run sharp, so the whole waveform repeats slightly faster than its first partial. On perfectly flexible strings YIN is within ${worst.toFixed(2)} cents on all six.`;
  const rt = M.realtime;
  $("verb-cost").textContent = `${rt.reverb_block_ms.toFixed(2)} ms in CPython against a ${rt.reverb_budget_ms.toFixed(1)} ms budget (direct convolution of the same block: ${rt.reverb_direct_ms.toFixed(1)} ms)`;
});

// --------------------------------------------------------------------------------------- equaliser

let bands = [
  { kind: "lowshelf", freq: 120, gain: 3, q: 0.7071 },
  { kind: "peaking", freq: 380, gain: -3, q: 1.2 },
  { kind: "peaking", freq: 1500, gain: 0, q: 1.0 },
  { kind: "peaking", freq: 3200, gain: 4, q: 1.4 },
  { kind: "highshelf", freq: 9000, gain: -2, q: 0.7071 },
];
const BAND_LABEL = ["Low shelf", "Low mid", "Mid", "High mid", "High shelf"];
let selected = 3;
let design = null;
let measured = null;
const FMIN = 20;
const FMAX = 20000;
const GMAX = 15;
const eqPad = { l: 34, r: 10, t: 12, b: 26 };

function eqGeom() {
  const { width: w, height: h } = $("eq").getBoundingClientRect();
  const x = (f) => eqPad.l + (Math.log(f / FMIN) / Math.log(FMAX / FMIN)) * (w - eqPad.l - eqPad.r);
  const fOf = (px) => FMIN * (FMAX / FMIN) ** ((px - eqPad.l) / (w - eqPad.l - eqPad.r));
  const y = (g) => eqPad.t + ((GMAX + 3 - g) / (2 * GMAX + 6)) * (h - eqPad.t - eqPad.b);
  const gOf = (py) => GMAX + 3 - ((py - eqPad.t) / (h - eqPad.t - eqPad.b)) * (2 * GMAX + 6);
  return { w, h, x, y, fOf, gOf };
}

function drawEq() {
  const { ctx, width: w, height: h } = fitCanvas($("eq"));
  const G = eqGeom();
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px 'Atkinson Hyperlegible', sans-serif";
  ctx.lineWidth = 1;
  for (const f of [50, 100, 200, 500, 1000, 2000, 5000, 10000]) {
    ctx.strokeStyle = T.rule;
    ctx.beginPath();
    ctx.moveTo(G.x(f) + 0.5, eqPad.t);
    ctx.lineTo(G.x(f) + 0.5, h - eqPad.b);
    ctx.stroke();
    ctx.fillStyle = T.faint;
    ctx.textAlign = "center";
    ctx.fillText(f >= 1000 ? `${f / 1000}k` : String(f), G.x(f), h - 8);
  }
  for (const g of [-12, -6, 0, 6, 12]) {
    ctx.strokeStyle = g === 0 ? T.faint : T.rule;
    ctx.beginPath();
    ctx.moveTo(eqPad.l, G.y(g) + 0.5);
    ctx.lineTo(w - eqPad.r, G.y(g) + 0.5);
    ctx.stroke();
    ctx.fillStyle = T.faint;
    ctx.textAlign = "right";
    ctx.fillText(minus(g > 0 ? `+${g}` : g), eqPad.l - 6, G.y(g) + 4);
  }
  if (design) {
    const fr = design.freqs;
    design.bands.forEach((curve, i) => {
      ctx.strokeStyle = i === selected ? T.eq : T.faint;
      ctx.globalAlpha = i === selected ? 0.75 : 0.45;
      ctx.lineWidth = 1;
      ctx.beginPath();
      fr.forEach((f, k) => (k ? ctx.lineTo : ctx.moveTo).call(ctx, G.x(f), G.y(Math.max(-GMAX - 3, curve[k]))));
      ctx.stroke();
    });
    ctx.globalAlpha = 1;
    ctx.strokeStyle = T.eq;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    fr.forEach((f, k) => (k ? ctx.lineTo : ctx.moveTo).call(ctx, G.x(f), G.y(Math.max(-GMAX - 3, design.total[k]))));
    ctx.stroke();
  }
  if (measured) {
    ctx.fillStyle = T.neon;
    measured.freqs.forEach((f, k) => {
      if (k % 2) return;
      ctx.beginPath();
      ctx.arc(G.x(f), G.y(Math.max(-GMAX - 3, measured.measured[k])), 2.6, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
  bands.forEach((b, i) => {
    const gy = b.kind.endsWith("pass") ? 0 : b.gain;
    ctx.beginPath();
    ctx.arc(G.x(b.freq), G.y(gy), i === selected ? 8 : 6, 0, 2 * Math.PI);
    ctx.fillStyle = i === selected ? T.eq : T.panel;
    ctx.fill();
    ctx.strokeStyle = T.eq;
    ctx.lineWidth = 2;
    ctx.stroke();
  });
  drawMiniEq();
}

function drawMiniEq() {
  const { ctx, width: w, height: h } = fitCanvas($("eq-mini"));
  ctx.clearRect(0, 0, w, h);
  if (!design) return;
  const fr = design.freqs;
  const x = (f) => 6 + (Math.log(f / FMIN) / Math.log(FMAX / FMIN)) * (w - 12);
  const y = (g) => h / 2 - (g / (GMAX + 3)) * (h / 2 - 6);
  ctx.strokeStyle = "rgba(255,255,255,0.25)";
  ctx.beginPath();
  ctx.moveTo(0, h / 2 + 0.5);
  ctx.lineTo(w, h / 2 + 0.5);
  ctx.stroke();
  ctx.strokeStyle = "#f3f1ea";
  ctx.lineWidth = 2;
  ctx.beginPath();
  fr.forEach((f, k) => (k ? ctx.lineTo : ctx.moveTo).call(ctx, x(f), y(Math.max(-GMAX, design.total[k]))));
  ctx.stroke();
}

function drawZ(canvas, poles, zeros, opts = {}) {
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const ink = opts.ink || T.ink;
  const faint = opts.faint || T.rule;
  const R = Math.min(w, h) / 2 - 12;
  const cx = opts.cx != null ? opts.cx : w / 2;
  const cy = h / 2;
  const scale = opts.zoom || 1;
  const px = (re) => cx + (re - (opts.centre || 0)) * R * scale;
  const py = (im) => cy - im * R * scale;
  ctx.strokeStyle = faint;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(px(-1.2), cy + 0.5);
  ctx.lineTo(px(1.2), cy + 0.5);
  ctx.moveTo(px(0) + 0.5, py(1.2));
  ctx.lineTo(px(0) + 0.5, py(-1.2));
  ctx.stroke();
  ctx.strokeStyle = ink;
  ctx.globalAlpha = 0.6;
  ctx.beginPath();
  ctx.arc(px(0), py(0), R * scale, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.lineWidth = 1.6;
  for (const [re, im] of zeros || []) {
    ctx.strokeStyle = opts.zeroColor || ink;
    ctx.beginPath();
    ctx.arc(px(re), py(im), opts.mark || 5, 0, 2 * Math.PI);
    ctx.stroke();
  }
  const s = opts.mark || 5;
  for (const [re, im] of poles || []) {
    ctx.strokeStyle = opts.poleColor || T.neon;
    ctx.beginPath();
    ctx.moveTo(px(re) - s, py(im) - s);
    ctx.lineTo(px(re) + s, py(im) + s);
    ctx.moveTo(px(re) + s, py(im) - s);
    ctx.lineTo(px(re) - s, py(im) + s);
    ctx.stroke();
  }
  if (opts.label) {
    ctx.fillStyle = opts.labelColor || T.soft;
    ctx.font = "11px 'Atkinson Hyperlegible', sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(opts.label, 6, h - 6);
  }
}

function showBand() {
  const b = bands[selected];
  const tabs = $("band-tabs");
  tabs.innerHTML = bands.map((_, i) => `<button type="button" role="tab" aria-selected="${i === selected}" data-i="${i}">${BAND_LABEL[i]}</button>`).join("");
  const sec = design && design.sections[selected];
  const rows = [
    ["Kind", b.kind === "lowshelf" ? "low shelf" : b.kind === "highshelf" ? "high shelf" : "peaking"],
    ["Frequency", b.freq >= 1000 ? `${(b.freq / 1000).toFixed(2)} kHz` : `${Math.round(b.freq)} Hz`],
    ["Gain", `${signed(b.gain)} dB`],
    ["Q", b.q.toFixed(2)],
  ];
  if (sec) {
    const r = Math.max(...sec.poles.map(([re, im]) => Math.hypot(re, im)));
    rows.push(["b", sec.b.map((v) => minus(v.toFixed(4))).join(", ")]);
    rows.push(["a", sec.a.map((v) => minus(v.toFixed(4))).join(", ")]);
    rows.push(["Pole radius", r.toFixed(4)]);
  }
  $("band-readout").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
  $("band-q").value = b.q;
  if (sec) {
    // Zoom on the poles: for audio filters they crowd near z = 1.
    drawZ($("zplane"), sec.poles, sec.zeros, { label: "× poles   ○ zeros" });
  }
}

$("band-tabs").addEventListener("click", (e) => {
  const i = e.target.closest("button")?.dataset.i;
  if (i == null) return;
  selected = Number(i);
  showBand();
  drawEq();
});

$("band-q").addEventListener("input", (e) => {
  bands[selected].q = Number(e.target.value);
  changed();
});

$("eq-flat").addEventListener("click", () => {
  bands.forEach((b) => (b.gain = 0));
  changed();
});

let inflight = false;
let again = false;
async function redesign() {
  if (inflight) {
    again = true;
    return;
  }
  inflight = true;
  try {
    design = await runtime.call("design", { bands, rate: RATE });
    sendPedals();
    drawEq();
    showBand();
  } finally {
    inflight = false;
    if (again) {
      again = false;
      redesign();
    }
  }
}

function changed() {
  measured = null;
  $("eq-result").textContent = "";
  drawEq();
  showBand();
  redesign();
}

// Dragging handles: x is frequency (log), y is gain; the wheel changes Q.
const eqCanvas = $("eq");
eqCanvas.tabIndex = 0;
let dragging = null;
function nearest(evt) {
  const r = eqCanvas.getBoundingClientRect();
  const px = evt.clientX - r.left;
  const py = evt.clientY - r.top;
  const G = eqGeom();
  let best = -1;
  let bd = 28;
  bands.forEach((b, i) => {
    const d = Math.hypot(G.x(b.freq) - px, G.y(b.kind.endsWith("pass") ? 0 : b.gain) - py);
    if (d < bd) {
      bd = d;
      best = i;
    }
  });
  return { best, px, py, G };
}
eqCanvas.addEventListener("pointerdown", (e) => {
  const { best } = nearest(e);
  if (best < 0) return;
  selected = best;
  dragging = best;
  eqCanvas.setPointerCapture(e.pointerId);
  eqCanvas.style.cursor = "grabbing";
  showBand();
  drawEq();
});
eqCanvas.addEventListener("pointermove", (e) => {
  if (dragging == null) return;
  const r = eqCanvas.getBoundingClientRect();
  const G = eqGeom();
  const b = bands[dragging];
  b.freq = Math.min(18000, Math.max(25, G.fOf(e.clientX - r.left)));
  b.gain = Math.round(Math.min(GMAX, Math.max(-GMAX, G.gOf(e.clientY - r.top))) * 10) / 10;
  changed();
});
const endDrag = () => {
  dragging = null;
  eqCanvas.style.cursor = "";
};
eqCanvas.addEventListener("pointerup", endDrag);
eqCanvas.addEventListener("pointercancel", endDrag);
eqCanvas.addEventListener(
  "wheel",
  (e) => {
    const { best } = nearest(e);
    if (best < 0) return;
    e.preventDefault();
    selected = best;
    const b = bands[best];
    b.q = Math.min(8, Math.max(0.3, b.q * Math.exp(-e.deltaY * 0.002)));
    changed();
  },
  { passive: false },
);
eqCanvas.addEventListener("keydown", (e) => {
  const b = bands[selected];
  const k = e.key;
  if (k === "ArrowLeft") b.freq = Math.max(25, b.freq / 1.06);
  else if (k === "ArrowRight") b.freq = Math.min(18000, b.freq * 1.06);
  else if (k === "ArrowUp") b.gain = Math.min(GMAX, b.gain + 0.5);
  else if (k === "ArrowDown") b.gain = Math.max(-GMAX, b.gain - 0.5);
  else if (k === "Tab" || !/^[1-5]$/.test(k)) return;
  if (/^[1-5]$/.test(k)) selected = Number(k) - 1;
  e.preventDefault();
  changed();
});
eqCanvas.setAttribute("aria-label", "Equaliser response. Arrow keys move the selected band (left and right for frequency, up and down for gain); keys 1 to 5 choose a band.");

$("eq-measure").addEventListener("click", async () => {
  const btn = $("eq-measure");
  btn.disabled = true;
  $("eq-result").textContent = "Running three seconds of noise through the audio-thread filter…";
  try {
    if (!design) await redesign();
    const len = Math.round(3 * RATE);
    const off = new OfflineAudioContext(1, len, RATE);
    await off.audioWorklet.addModule("./worklet.js");
    const node = new AudioWorkletNode(off, "pedals", { processorOptions: { sections: design.sections.map(({ b, a }) => ({ b, a })), echo: null } });
    const noise = new Float32Array(len);
    for (let i = 0; i < len; i++) noise[i] = (Math.random() * 2 - 1) * 0.4;
    const buf = off.createBuffer(1, len, RATE);
    buf.copyToChannel(noise, 0);
    const src = off.createBufferSource();
    src.buffer = buf;
    src.connect(node).connect(off.destination);
    src.start();
    const out = await off.startRendering();
    const y = out.getChannelData(0);
    measured = await runtime.call("measure", { x: enc(noise), y: enc(new Float32Array(y)), rate: RATE, bands });
    $("eq-result").textContent = `Dots: measured from the audio thread's output. Largest difference from the transfer function (above −40 dB, 50 Hz to 18 kHz): ${measured.max_err.toFixed(3)} dB. Coherence at least ${measured.coherence.toFixed(4)}.`;
    drawEq();
  } catch (err) {
    console.error(err);
    $("eq-result").textContent = `The measurement didn't run: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// --------------------------------------------------------------------------------------- pedalboard

const echoState = () => ({
  delay: Number($("echo-delay").value),
  feedback: Number($("echo-fb").value),
  damping: Number($("echo-tone").value),
  mix: Number($("echo-mix").value),
});

function sendPedals() {
  if (!livePedals) return;
  livePedals.port.postMessage({
    sections: $("on-eq").checked && design ? design.sections.map(({ b, a }) => ({ b, a })) : [],
    echo: $("on-echo").checked ? echoState() : null,
  });
}

function echoLabels() {
  const e = echoState();
  $("echo-delay-out").textContent = `${Math.round(e.delay * 1000)} ms`;
  $("echo-fb-out").textContent = `${Math.round(e.feedback * 100)}%`;
  $("echo-tone-out").textContent = e.damping >= 1000 ? `${(e.damping / 1000).toFixed(1)} kHz` : `${e.damping} Hz`;
  $("echo-mix-out").textContent = `${Math.round(e.mix * 100)}%`;
}

const refreshEcho = debounce(async () => {
  const e = echoState();
  const info = await runtime.call("echo_info", { rate: RATE, delay: e.delay, feedback: e.feedback, damping: e.damping });
  drawZ($("echo-z"), info.poles, [], { ink: "#f3f1ea", faint: "rgba(255,255,255,0.25)", poleColor: "#ffd2c4", mark: 2.5, cx: null });
  const perEcho = e.feedback;
  $("echo-note").textContent = `Drawn for a 24-sample delay so the ring is visible: all poles within radius ${info.radius.toFixed(4)}. The real ${Math.round(e.delay * RATE).toLocaleString("en-US")}-sample loop has its comb's peaks every ${info.spacing.toFixed(2)} Hz, and each repeat is ${Math.round(perEcho * 100)}% of the last.`;
}, 80);

for (const id of ["echo-delay", "echo-fb", "echo-tone", "echo-mix"]) {
  $(id).addEventListener("input", () => {
    echoLabels();
    sendPedals();
    refreshEcho();
  });
}
echoLabels();

function roomLabels() {
  const s = Number($("verb-size").value);
  $("verb-size-out").textContent = `${(7 * s).toFixed(1)} × ${(5 * s).toFixed(1)} m`;
  $("verb-rt-out").textContent = `${Number($("verb-rt").value).toFixed(2)} s`;
  $("verb-mix-out").textContent = `${Math.round(Number($("verb-mix").value) * 100)}%`;
}

function drawIr(env) {
  const { ctx, width: w, height: h } = fitCanvas($("verb-ir"));
  ctx.clearRect(0, 0, w, h);
  const n = env.length;
  ctx.fillStyle = "#f3f1ea";
  for (let i = 0; i < n; i++) {
    const v = Math.sqrt(env[i]); // square root so the tail is visible
    const x = 6 + (i / n) * (w - 12);
    ctx.fillRect(x, h - 6 - v * (h - 12), Math.max(1, (w - 12) / n), v * (h - 12));
  }
}

let irSource = "room";
const refreshRoom = debounce(async () => {
  const s = Number($("verb-size").value);
  const ir = await runtime.call("room", { rate: RATE, width: 7 * s, depth: 5 * s, height: 3.2 * Math.min(1.4, s), rt60: Number($("verb-rt").value) });
  irSource = "room";
  drawIr(ir.envelope);
  $("verb-note").textContent = `A shoebox room from image sources. Decay measured from its impulse response: ${ir.rt60.toFixed(2)} s; ${Math.round(ir.seconds * RATE).toLocaleString("en-US")} taps.`;
}, 120);

for (const id of ["verb-size", "verb-rt"]) {
  $(id).addEventListener("input", () => {
    roomLabels();
    refreshRoom();
  });
}
$("verb-mix").addEventListener("input", roomLabels);
roomLabels();

$("verb-clap").addEventListener("click", async () => {
  const btn = $("verb-clap");
  btn.disabled = true;
  try {
    $("verb-note").textContent = "Clap once, sharply, in the next 2.5 seconds…";
    const clip = await record(2.5);
    const ir = await runtime.call("recorded_ir", { audio: enc(clip), rate: RATE });
    irSource = "recorded";
    drawIr(ir.envelope);
    $("verb-note").textContent = `Your room, from the clap: decay ${Number.isFinite(ir.rt60) ? `${ir.rt60.toFixed(2)} s` : "too short to measure"}, ${ir.seconds.toFixed(2)} s long. Move a room slider to go back to the model.`;
  } catch (err) {
    $("verb-note").textContent = err.name ? micMessage(err) : `That didn't work: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

let riffSamples = null;
let boardRecording = null;
async function boardSource() {
  if (radio("board-source") === "recording") {
    if (!boardRecording) throw new Error("Record something first.");
    return boardRecording;
  }
  if (!riffSamples) riffSamples = dec((await runtime.call("riff", { rate: RATE })).audio);
  return riffSamples;
}

$("board-record").addEventListener("click", async () => {
  const btn = $("board-record");
  btn.disabled = true;
  try {
    boardRecording = await record(6, (p) => ($("board-status").textContent = `Recording… ${Math.round(6 * (1 - p))} s left`));
    $("board-status").textContent = "Recorded. It's selected below.";
    document.querySelector('input[name="board-source"][value="recording"]').checked = true;
  } catch (err) {
    $("board-status").textContent = micMessage(err);
  } finally {
    btn.disabled = false;
  }
});

$("play-dry").addEventListener("click", async () => {
  try {
    play(await boardSource());
    $("transport-note").textContent = "Dry: straight from the source.";
  } catch (err) {
    $("transport-note").textContent = err.message;
  }
});

$("play-wet").addEventListener("click", async () => {
  const btn = $("play-wet");
  btn.disabled = true;
  try {
    const x = await boardSource();
    if ($("on-verb").checked && irSource === "room") await refreshRoomNow();
    const t0 = performance.now();
    const res = await runtime.call("render", {
      audio: enc(x),
      rate: RATE,
      eq: $("on-eq").checked ? bands : null,
      echo: $("on-echo").checked ? echoState() : null,
      reverb: $("on-verb").checked ? { mix: Number($("verb-mix").value) } : null,
    });
    const ms = performance.now() - t0;
    play(dec(res.audio));
    $("transport-note").textContent = `Rendered ${res.seconds.toFixed(1)} s of audio in Python in ${(ms / 1000).toFixed(2)} s${res.peak > 0.98 ? ", turned down to avoid clipping" : ""}.`;
  } catch (err) {
    $("transport-note").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
});

async function refreshRoomNow() {
  const s = Number($("verb-size").value);
  await runtime.call("room", { rate: RATE, width: 7 * s, depth: 5 * s, height: 3.2 * Math.min(1.4, s), rt60: Number($("verb-rt").value) });
}

let livePedals = null;
$("play-live").addEventListener("click", async () => {
  const btn = $("play-live");
  const on = btn.getAttribute("aria-pressed") !== "true";
  try {
    const { ctx } = await audio();
    const { source } = await mic();
    if (on) {
      livePedals = new AudioWorkletNode(ctx, "pedals");
      source.connect(livePedals).connect(ctx.destination);
      sendPedals();
      $("transport-note").textContent = "Live: the microphone through the audio-thread equaliser and echo. Reverb is rendered only.";
    } else if (livePedals) {
      source.disconnect(livePedals);
      livePedals.disconnect();
      livePedals = null;
      $("transport-note").textContent = "Use headphones for the live mode.";
    }
    btn.setAttribute("aria-pressed", String(on));
  } catch (err) {
    $("transport-note").textContent = micMessage(err);
  }
});

for (const id of ["on-eq", "on-echo"]) $(id).addEventListener("change", sendPedals);

// --------------------------------------------------------------------------------------- pitch correction

$("tune-key").innerHTML = NAMES.map((n) => `<option value="${n}"${n === "C" ? " selected" : ""}>${n}</option>`).join("");
let singerSamples = null;
let voiceRecording = null;
let corrected = null;

function tuneLabels() {
  $("tune-strength-out").textContent = `${Math.round(Number($("tune-strength").value) * 100)}%`;
  const r = Number($("tune-retune").value);
  $("tune-retune-out").textContent = r === 0 ? "instant" : `${r} ms`;
}
for (const id of ["tune-strength", "tune-retune"]) $(id).addEventListener("input", tuneLabels);
tuneLabels();

async function voice() {
  if (radio("tune-source") === "recording") {
    if (!voiceRecording) throw new Error("Record your voice first.");
    return voiceRecording;
  }
  if (!singerSamples) singerSamples = dec((await runtime.call("singer", { rate: RATE })).audio);
  return singerSamples;
}

const tuneParams = () => ({
  key: $("tune-key").value,
  scale: $("tune-scale").value,
  strength: Number($("tune-strength").value),
  retune: Number($("tune-retune").value),
  formants: $("tune-formants").checked,
});

let lastTrack = null;
$("tune-run").addEventListener("click", async () => {
  const btn = $("tune-run");
  btn.disabled = true;
  $("tune-status").textContent = "Correcting…";
  try {
    const x = await voice();
    const t0 = performance.now();
    const p = tuneParams();
    const res = await runtime.call("correct", { audio: enc(x), rate: RATE, ...p });
    corrected = dec(res.audio);
    lastTrack = res;
    drawTrack();
    const secs = ((performance.now() - t0) / 1000).toFixed(2);
    $("tune-status").textContent =
      res.before == null
        ? "No pitched voice found in that clip."
        : `Median distance from the nearest note in ${p.key} ${p.scale}: ${res.before.toFixed(1)} cents sung, ${res.after.toFixed(1)} cents corrected. Took ${secs} s.`;
    play(corrected);
  } catch (err) {
    $("tune-status").textContent = err.message;
  } finally {
    btn.disabled = false;
  }
});

$("tune-play-in").addEventListener("click", async () => {
  try {
    play(await voice());
  } catch (err) {
    $("tune-status").textContent = err.message;
  }
});
$("tune-play-out").addEventListener("click", () => {
  if (corrected) play(corrected);
  else $("tune-status").textContent = "Press Correct it first.";
});

$("tune-record").addEventListener("click", async () => {
  const btn = $("tune-record");
  btn.disabled = true;
  try {
    voiceRecording = await record(6, (p) => ($("tune-status").textContent = `Recording… sing a few notes. ${Math.round(6 * (1 - p))} s left`));
    document.querySelector('input[name="tune-source"][value="recording"]').checked = true;
    corrected = null;
    $("tune-status").textContent = "Recorded. Press Correct it.";
  } catch (err) {
    $("tune-status").textContent = micMessage(err);
  } finally {
    btn.disabled = false;
  }
});

function drawTrack() {
  const res = lastTrack;
  const { ctx, width: w, height: h } = fitCanvas($("track"));
  ctx.clearRect(0, 0, w, h);
  if (!res) return;
  const pad = { l: 44, r: 12, t: 12, b: 26 };
  const mids = [...res.f_in, ...res.f_out].filter((f) => f).map(freqToMidi);
  if (!mids.length) return;
  mids.sort((a, b) => a - b);
  const lo = Math.floor(mids[Math.floor(mids.length * 0.02)]) - 1;
  const hi = Math.ceil(mids[Math.floor(mids.length * 0.98)]) + 1;
  const t = res.times;
  const x = (s) => pad.l + ((s - t[0]) / (t[t.length - 1] - t[0])) * (w - pad.l - pad.r);
  const y = (m) => pad.t + ((hi - m) / (hi - lo)) * (h - pad.t - pad.b);
  ctx.font = "12px 'Atkinson Hyperlegible', sans-serif";
  for (const m of res.notes) {
    if (m < lo || m > hi) continue;
    ctx.strokeStyle = T.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.l, y(m) + 0.5);
    ctx.lineTo(w - pad.r, y(m) + 0.5);
    ctx.stroke();
    ctx.fillStyle = T.faint;
    ctx.textAlign = "right";
    ctx.fillText(noteName(m), pad.l - 6, y(m) + 4);
  }
  const line = (series, color, width) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    let pen = false;
    series.forEach((f, i) => {
      if (!f) {
        pen = false;
        return;
      }
      const m = freqToMidi(f);
      if (m < lo - 1 || m > hi + 1) {
        pen = false;
        return;
      }
      if (pen) ctx.lineTo(x(t[i]), y(m));
      else ctx.moveTo(x(t[i]), y(m));
      pen = true;
    });
    ctx.stroke();
  };
  line(res.f_in, T.cin, 1.4);
  line(res.f_out, T.cout, 2.4);
  ctx.textAlign = "left";
  ctx.fillStyle = T.cin;
  ctx.fillText("sung", pad.l + 6, h - 8);
  ctx.fillStyle = T.cout;
  ctx.fillText("corrected", pad.l + 50, h - 8);
  ctx.fillStyle = T.faint;
  ctx.textAlign = "right";
  ctx.fillText(`${t[t.length - 1].toFixed(1)} s`, w - pad.r, h - 8);
}

let liveNode = null;
let liveInflight = 0;
$("tune-live").addEventListener("click", async () => {
  const btn = $("tune-live");
  const on = btn.getAttribute("aria-pressed") !== "true";
  try {
    const { ctx } = await audio();
    const { source } = await mic();
    if (on) {
      const p = tuneParams();
      const info = await runtime.call("live_start", { rate: RATE, key: p.key, scale: p.scale, strength: p.strength, retune: p.retune, formants: p.formants });
      liveNode = new AudioWorkletNode(ctx, "stream", { processorOptions: { hop: info.hop } });
      const node = liveNode;
      node.port.onmessage = async ({ data }) => {
        if (liveInflight > 3) {
          node.port.postMessage({ audio: new Float32Array(info.hop) }); // Python fell behind: send silence, keep time
          return;
        }
        liveInflight++;
        try {
          const r = await runtime.call("live_push", { block: enc(data) });
          if (r.audio && liveNode === node) node.port.postMessage({ audio: dec(r.audio) });
          if (r.f0) $("tune-status").textContent = `Live: hearing ${r.f0.toFixed(1)} Hz (${noteName(Math.round(freqToMidi(r.f0)))}), shifting ${signed(r.cents)} cents.`;
        } finally {
          liveInflight--;
        }
      };
      source.connect(node).connect(ctx.destination);
      $("tune-status").textContent = `Live, with about ${Math.round(info.latency * 1000)} ms of delay from the analysis window, plus the browser's own. Headphones on.`;
    } else if (liveNode) {
      source.disconnect(liveNode);
      liveNode.disconnect();
      liveNode = null;
      $("tune-status").textContent = "Live correction stopped.";
    }
    btn.setAttribute("aria-pressed", String(on));
  } catch (err) {
    $("tune-status").textContent = err.name ? micMessage(err) : err.message;
  }
});

// --------------------------------------------------------------------------------------- start-up

async function demoTrack() {
  // Show the bundled correction result straight away, so the chart isn't empty before anyone presses a button.
  const M = await metricsP;
  const c = M.correction;
  lastTrack = { times: c.times, f_in: c.f_in, f_out: c.f_out, notes: [] };
  for (let m = 24; m <= 108; m++) if ([0, 2, 4, 5, 7, 9, 11].includes(m % 12)) lastTrack.notes.push(m);
  drawTrack();
  $("track-caption").textContent = `The synthetic singer, sung and corrected to C major (computed offline): median distance from the scale ${c.before_median.toFixed(1)} cents before, ${c.after_median.toFixed(1)} after. Press Correct it to run it here.`;
}
demoTrack();

redesign();
refreshEcho();
refreshRoom();

function redraw() {
  T = theme();
  drawEq();
  drawTrack();
  showBand();
  refreshEcho();
}
onThemeChange(redraw);
new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
window.addEventListener("resize", debounce(redraw, 150));
