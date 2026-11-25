import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, hexToRgb, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = [
  "sparsity/__init__.py", "sparsity/filters.py", "sparsity/dwt.py", "sparsity/compress.py", "sparsity/cs.py",
  "sparsity/camera.py", "sparsity/experiments.py", "web/__init__.py", "web/bridge.py", "data/images.npz",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every picture below is computed in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});

const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const reducedMotion = prefersReducedMotion();
const minus = (s) => String(s).replace(/-/g, "−");
const thousands = (n) => n.toLocaleString("en-US");

const theme = () => ({
  paper: cssColor("--paper"), surface: cssColor("--surface"), ink: cssColor("--ink"), soft: cssColor("--ink-soft"),
  faint: cssColor("--ink-faint"), rule: cssColor("--rule"), red: cssColor("--safelight"), redSoft: cssColor("--safelight-soft"),
  cyan: cssColor("--cyan"), cyanSoft: cssColor("--cyan-soft"),
});
let T = theme();
const MONO = (size = 11) => `${size}px "Fragment Mono", ui-monospace, Menlo, monospace`;

/** Run a Python endpoint so that only the latest request matters: calls made while one is in flight collapse. */
function latest(fn, onResult, onError = (e) => console.error(e)) {
  let busy = false;
  let queued = null;
  const run = async (args) => {
    busy = true;
    try {
      onResult(await runtime.call(fn, args), args);
    } catch (err) {
      onError(err);
    }
    busy = false;
    if (queued) {
      const next = queued;
      queued = null;
      run(next);
    }
  };
  return (args) => {
    if (busy) queued = args;
    else run(args);
  };
}

// ---------------------------------------------------------------------------------------------- pixels

function bytes(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/** Draw one byte per pixel into a canvas whose backing store is exactly the image size. */
function paint(canvas, size, data, colour) {
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(size, size);
  for (let i = 0; i < size * size; i++) {
    const [r, g, b] = colour(data[i], i);
    img.data[4 * i] = r;
    img.data[4 * i + 1] = g;
    img.data[4 * i + 2] = b;
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

const grey = (v) => [v, v, v];
const PRINT_ZERO = [239, 233, 225];
const PRINT_POS = [163, 52, 28];
const PRINT_NEG = [29, 102, 128];
function signed(v) {
  const t = (v - 128) / 127;
  const end = t >= 0 ? PRINT_POS : PRINT_NEG;
  const a = Math.min(1, Math.abs(t));
  return PRINT_ZERO.map((z, i) => Math.round(z + (end[i] - z) * a));
}

// ---------------------------------------------------------------------------------------------- charts

function niceTicks(a, b, n = 5) {
  const span = b - a || 1;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
  const ticks = [];
  for (let v = Math.ceil(a / step) * step; v <= b + 1e-9 * span; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

function logTicks(a, b, most = 7) {
  const lo = Math.ceil(Math.log10(a) - 1e-9);
  const hi = Math.floor(Math.log10(b) + 1e-9);
  const step = Math.max(1, Math.ceil((hi - lo + 1) / most));
  const out = [];
  for (let e = hi; e >= lo; e -= step) out.unshift(10 ** e);
  return out;
}

/** Axes on a canvas. Returns pixel mappers and the plot box. */
function frame(canvas, { x, y, logX = false, logY = false, xLabel = "", yLabel = "", xFmt, yFmt, pad = {} }) {
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const P = { l: 52, r: 14, t: 12, b: 40, ...pad };
  const f = (v, lg) => (lg ? Math.log10(v) : v);
  const [x0, x1] = x.map((v) => f(v, logX));
  const [y0, y1] = y.map((v) => f(v, logY));
  const X = (v) => P.l + ((f(v, logX) - x0) / (x1 - x0)) * (width - P.l - P.r);
  const Y = (v) => height - P.b - ((f(v, logY) - y0) / (y1 - y0)) * (height - P.t - P.b);
  ctx.font = MONO(10.5);
  ctx.lineWidth = 1;
  const xt = logX ? logTicks(...x) : niceTicks(...x, Math.max(3, Math.floor(width / 90)));
  const yt = logY ? logTicks(...y) : niceTicks(...y, 5);
  ctx.strokeStyle = T.rule;
  ctx.fillStyle = T.faint;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of yt) {
    const py = Math.round(Y(v)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(P.l, py);
    ctx.lineTo(width - P.r, py);
    ctx.stroke();
    ctx.fillText(yFmt ? yFmt(v) : minus(formatNumber(v, 3)), P.l - 6, py);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of xt) ctx.fillText(xFmt ? xFmt(v) : minus(formatNumber(v, 3)), X(v), height - P.b + 6);
  ctx.fillStyle = T.soft;
  ctx.fillText(xLabel, P.l + (width - P.l - P.r) / 2, height - 16);
  if (yLabel) {
    ctx.save();
    ctx.translate(12, P.t + (height - P.t - P.b) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "middle";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
  }
  return { ctx, X, Y, width, height, P };
}

function line(ctx, pts, colour, width = 1.6, dash = []) {
  ctx.save();
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  let started = false;
  for (const [x, y] of pts) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      started = false;
      continue;
    }
    if (started) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
    started = true;
  }
  ctx.stroke();
  ctx.restore();
}

function legend(ctx, items, x, y) {
  ctx.save();
  ctx.font = MONO(10.5);
  const w = 32 + Math.max(...items.map(([label]) => ctx.measureText(label).width));
  ctx.fillStyle = T.paper;
  ctx.globalAlpha = 0.85;
  ctx.fillRect(x - 6, y - 10, w + 6, items.length * 16 + 4);
  ctx.globalAlpha = 1;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  items.forEach(([label, colour, dash = []], i) => {
    const yy = y + i * 16;
    line(ctx, [[x, yy], [x + 18, yy]], colour, 2, dash);
    ctx.fillStyle = T.soft;
    ctx.fillText(label, x + 24, yy);
  });
  ctx.restore();
}

// ---------------------------------------------------------------------------------------------- hero

const hero = {
  token: 0,
  start: null,
  trace: [],
  last: null,
  iterations: 300,
};

function cameraSettings() {
  const form = $("camera-form");
  return {
    image: form.scene.value,
    percent: +$("percent").value,
    noise: +$("noise").value,
    strategy: form.strategy.value,
    fast: form.solver.value === "fista",
  };
}

function showSettings() {
  const s = cameraSettings();
  $("percent-out").value = `${s.percent}%`;
  $("noise-out").value = s.noise === 0 ? "none" : `${s.noise}%`;
  $("m-out").value = thousands(Math.round((s.percent / 100) * 16384));
}

function drawHeroStatic(r) {
  paint($("hero-scene"), r.size, bytes(r.image), grey);
  paint($("hero-linear"), r.size, bytes(r.linear), grey);
  const mask = bytes(r.mask);
  const on = hexToRgb(T.red);
  const off = hexToRgb(T.surface);
  paint($("mask"), r.size, mask, (v) => (v ? on : off));
  const film = $("film");
  film.replaceChildren();
  for (const p of r.patterns) {
    const c = document.createElement("canvas");
    paint(c, r.size, bytes(p), (v) => (v ? [236, 229, 218] : [16, 13, 12]));
    film.append(c);
  }
  $("linear-psnr").value = r.linear_psnr === null ? "exact" : `${r.linear_psnr.toFixed(1)} dB`;
}

function drawTrace() {
  const canvas = $("hero-trace");
  const pts = hero.trace;
  const lin = hero.start?.linear_psnr ?? 20;
  const top = Math.max(lin, ...pts.map((p) => p.psnr ?? 0)) + 2;
  const bottom = Math.min(lin, ...pts.slice(1).map((p) => p.psnr ?? lin)) - 3;
  const { ctx, X, Y, width, P } = frame(canvas, {
    x: [0, hero.iterations], y: [Math.max(0, Math.floor(bottom)), Math.ceil(top)],
    xLabel: "iteration", yLabel: "dB", pad: { l: 34, b: 34, t: 6, r: 16 },
  });
  line(ctx, [[P.l, Y(lin)], [width - P.r, Y(lin)]], T.cyan, 1.4, [4, 3]);
  line(ctx, pts.filter((p) => p.psnr !== null).map((p) => [X(p.k), Y(p.psnr)]), T.red, 2);
}

async function develop() {
  const token = ++hero.token;
  const s = cameraSettings();
  $("develop").disabled = true;
  hero.trace = [];
  try {
    await ready;
    if (token !== hero.token) return;
    const r = await runtime.call("camera_start", { image: s.image, size: 128, percent: s.percent, strategy: s.strategy, noise: s.noise });
    if (token !== hero.token) return;
    hero.start = r;
    drawHeroStatic(r);
    $("l1-psnr").value = "—";
    $("iter").value = "0";
    $("nnz").value = "—";
    hero.trace = [{ k: 0, psnr: null }];
    const chunk = reducedMotion ? hero.iterations : 10;
    for (let k = 0; k < hero.iterations; k += chunk) {
      const step = await runtime.call("camera_step", { iters: chunk, fast: s.fast });
      if (token !== hero.token) return;
      hero.last = step;
      hero.trace.push({ k: step.k, psnr: step.psnr });
      paint($("hero-l1"), r.size, bytes(step.image), grey);
      $("l1-psnr").value = step.psnr === null ? "exact" : `${step.psnr.toFixed(1)} dB`;
      $("iter").value = String(step.k);
      $("nnz").value = `${thousands(step.nonzero)} of ${thousands(r.n)}`;
      drawTrace();
    }
  } catch (err) {
    console.error(err);
  } finally {
    if (token === hero.token) $("develop").disabled = false;
  }
}

const redevelop = debounce(develop, 250);
for (const el of $("camera-form").querySelectorAll("input")) {
  el.addEventListener("input", showSettings);
  el.addEventListener("change", redevelop);
}
$("develop").addEventListener("click", develop);
showSettings();
develop();

// ---------------------------------------------------------------------------------------------- compression

const comp = { last: null, basis: null };
const keepPercent = () => 0.1 * 500 ** (+$("keep").value / 1000);

function compressSettings() {
  const form = $("compress-form");
  return { image: form.cimg.value, wavelet: form.wavelet.value, percent: keepPercent() };
}

function showKeep() {
  const p = keepPercent();
  $("keep-out").value = `${p < 1 ? p.toFixed(2) : p < 10 ? p.toFixed(1) : p.toFixed(0)}%`;
}

function drawPyramid(r) {
  const pyr = bytes(r.pyramid);
  const kept = bytes(r.kept);
  const hot = [214, 92, 60];
  paint($("c-pyramid"), r.size, pyr, (v, i) => {
    if (kept[i]) {
      const t = 0.35 + 0.65 * (v / 255);
      return [Math.round(hot[0] * t + 40 * (1 - t)), Math.round(hot[1] * t + 20 * (1 - t)), Math.round(hot[2] * t + 15 * (1 - t))];
    }
    const g = Math.round(26 + v * 0.28);
    return [g, g, g];
  });
  // Subband outlines, so the levels read as a pyramid.
  const ctx = $("c-pyramid").getContext("2d");
  ctx.strokeStyle = "rgba(240, 232, 220, 0.35)";
  ctx.lineWidth = 1;
  for (const b of r.bands) {
    ctx.strokeRect(b.cols[0] + 0.5, b.rows[0] + 0.5, b.cols[1] - b.cols[0] - 1, b.rows[1] - b.rows[0] - 1);
  }
}

function drawHist(r) {
  const n = r.pixel_hist.length;
  const top = Math.max(...r.pixel_hist, ...r.detail_hist);
  const { ctx, X, Y } = frame($("c-hist"), {
    x: [-1, 1], y: [1, top * 1.5], logY: true, xLabel: "value (pixels and details each scaled to ±1)", yLabel: "count",
    yFmt: (v) => (v >= 1000 ? `${v / 1000}k` : String(v)),
  });
  const w = (X(1) - X(-1)) / n;
  const bar = (h, i, colour) => {
    if (h <= 0) return;
    ctx.fillStyle = colour;
    const x = X(-1 + (2 * i) / n);
    ctx.fillRect(x + 0.5, Y(h), Math.max(1, w - 1), Y(1) - Y(h));
  };
  ctx.globalAlpha = 0.55;
  r.pixel_hist.forEach((h, i) => bar(h, i, T.faint));
  ctx.globalAlpha = 0.85;
  r.detail_hist.forEach((h, i) => bar(h, i, T.red));
  ctx.globalAlpha = 1;
  legend(ctx, [["pixels", T.faint], ["wavelet details", T.red]], X(-0.95), Y(top * 1.1));
}

function drawCurve(r) {
  const fr = r.curve_fractions.map((f) => f * 100);
  const s = compressSettings();
  const { ctx, X, Y } = frame($("c-curve"), {
    x: [fr[0], fr[fr.length - 1]], y: [10, 60], logX: true, xLabel: "coefficients kept (%)", yLabel: "PSNR (dB)",
    xFmt: (v) => (v < 1 ? String(v) : String(Math.round(v))),
  });
  const names = { haar: "Haar", d4: "D4", d6: "D6", d8: "D8" };
  for (const [w, ys] of Object.entries(r.curve)) {
    if (w === s.wavelet) continue;
    line(ctx, fr.map((f, i) => [X(f), Y(Math.min(ys[i], 60))]), T.faint, 1.2);
  }
  const mine = r.curve[s.wavelet];
  line(ctx, fr.map((f, i) => [X(f), Y(Math.min(mine[i], 60))]), T.red, 2.4);
  const lastI = fr.length - 1;
  legend(ctx, [[names[s.wavelet], T.red], ["the other three", T.faint]], X(fr[0]) + 8, Y(60) + 10);
  if (r.psnr !== null) {
    const px = Math.min(Math.max(s.percent, fr[0]), fr[lastI]);
    ctx.fillStyle = T.red;
    ctx.beginPath();
    ctx.arc(X(px), Y(Math.min(r.psnr, 60)), 4.5, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function drawCompression(r) {
  comp.last = r;
  paint($("c-approx"), r.size, bytes(r.approx), grey);
  paint($("c-error"), r.size, bytes(r.error), signed);
  drawPyramid(r);
  $("c-count").value = `${thousands(r.count)} of ${thousands(r.total)} coefficients`;
  $("c-psnr").value = r.psnr === null ? "exact" : `${r.psnr.toFixed(1)} dB`;
  drawHist(r);
  drawCurve(r);
}

const runCompress = latest("compress_image", drawCompression);
const runBasis = latest("basis", (r, args) => {
  comp.basis = { r, args };
  paint($("c-basis"), 256, bytes(r.image), signed);
  const names = { HL: "vertical edges", LH: "horizontal edges", HH: "diagonal detail", LL: "coarse average" };
  $("c-basis-label").value = `Basis image: ${names[r.band]}, level ${r.level}`;
});
const runShapes = latest("wavelet_shapes", drawShapes);

function compressNow() {
  const s = compressSettings();
  runCompress({ image: s.image, wavelet: s.wavelet, percent: s.percent });
}

function pickBasis(ev) {
  const rect = $("c-pyramid").getBoundingClientRect();
  const col = Math.min(255, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * 256)));
  const row = Math.min(255, Math.max(0, Math.floor(((ev.clientY - rect.top) / rect.height) * 256)));
  runBasis({ wavelet: compressSettings().wavelet, row, col, size: 256 });
}

$("c-pyramid").addEventListener("click", pickBasis);
$("c-pyramid").addEventListener("keydown", (ev) => {
  if (ev.key !== "Enter" && ev.key !== " ") return;
  ev.preventDefault();
  // Keyboard users get a coarse vertical-edge coefficient, whose shape is easy to see.
  runBasis({ wavelet: compressSettings().wavelet, row: 3, col: 11, size: 256 });
});
$("keep").addEventListener("input", () => {
  showKeep();
  compressNow();
});
for (const el of $("compress-form").querySelectorAll("input[type=radio]")) {
  el.addEventListener("change", () => {
    compressNow();
    if (el.name === "wavelet") {
      runShapes({ wavelet: el.value });
      if (comp.basis) runBasis({ ...comp.basis.args, wavelet: el.value });
    }
  });
}
showKeep();
ready.then(() => {
  compressNow();
  runBasis({ wavelet: compressSettings().wavelet, row: 3, col: 11, size: 256 });
  runShapes({ wavelet: compressSettings().wavelet });
});

// ---------------------------------------------------------------------------------------------- wavelet shapes

let shapes = null;
function drawShapes(r) {
  shapes = r;
  const L = r.support;
  const all = [...r.phi, ...r.psi];
  const top = Math.max(...all.map(Math.abs)) * 1.12;
  const { ctx, X, Y } = frame($("w-shapes"), { x: [0, L], y: [-top, top], xLabel: "t", yFmt: (v) => minus(formatNumber(v, 2)) });
  const pts = (a) => a.map((v, i) => [X((i / (a.length - 1)) * L), Y(v)]);
  line(ctx, [[X(0), Y(0)], [X(L), Y(0)]], T.rule, 1);
  line(ctx, pts(r.phi), T.cyan, 2);
  line(ctx, pts(r.psi), T.red, 2);
  legend(ctx, [["φ, scaling function", T.cyan], ["ψ, wavelet", T.red]], X(0) + 8, Y(top) + 12);
  const name = { 2: "Haar", 4: "Daubechies 4", 6: "Daubechies 6", 8: "Daubechies 8" }[r.taps.length];
  const taps = r.taps.map((v) => minus(v.toFixed(4))).join(", ");
  $("w-caption").textContent = `${name}: low-pass taps ${taps}. Both functions live on [0, ${L}]; they are drawn by running the inverse transform on a single coefficient.`;
}

// ---------------------------------------------------------------------------------------------- phase diagram

const phase = { metrics: null, pick: null, trial: null };

function phaseLayout() {
  return { x: [0, 1], y: [0, 1], xLabel: "δ = m / n, measurements per unknown", yLabel: "ρ = k / m, nonzeros per measurement" };
}

function drawPhase() {
  const m = phase.metrics;
  if (!m) return;
  const { ctx, X, Y } = frame($("phase"), phaseLayout());
  const dx = m.deltas[1] - m.deltas[0];
  const dy = m.rhos[1] - m.rhos[0];
  const dark = hexToRgb("#1a1513");
  const light = hexToRgb("#f4efe8");
  m.rhos.forEach((rho, i) =>
    m.deltas.forEach((d, j) => {
      const t = m.rate[i][j];
      const c = dark.map((v, q) => Math.round(v + (light[q] - v) * t));
      ctx.fillStyle = `rgb(${c})`;
      const x0 = X(d - dx / 2);
      const y0 = Y(rho + dy / 2);
      ctx.fillRect(x0, y0, X(d + dx / 2) - x0 + 0.6, Y(rho - dy / 2) - y0 + 0.6);
    }),
  );
  const th = m.theory_fine;
  line(ctx, th.delta.map((d, i) => [X(d), Y(th.rho[i])]), T.red, 2.4);
  if (phase.pick) {
    const { d, rho } = phase.pick;
    ctx.strokeStyle = T.red;
    ctx.lineWidth = 2;
    ctx.strokeRect(X(d - dx / 2), Y(rho + dy / 2), X(d + dx / 2) - X(d - dx / 2), Y(rho - dy / 2) - Y(rho + dy / 2));
  }
}

function pickPhase(ev) {
  const m = phase.metrics;
  if (!m) return;
  const { X, Y } = frame($("phase"), phaseLayout()); // recompute mappers (cheap) then redraw
  const rect = $("phase").getBoundingClientRect();
  const px = ev.clientX - rect.left;
  const py = ev.clientY - rect.top;
  const near = (vals, f, p) => vals.reduce((best, v) => (Math.abs(f(v) - p) < Math.abs(f(best) - p) ? v : best));
  phase.pick = { d: near(m.deltas, X, px), rho: near(m.rhos, Y, py) };
  drawPhase();
  $("phase-caption").textContent = `Solving 20 problems at δ = ${phase.pick.d.toFixed(2)}, ρ = ${phase.pick.rho.toFixed(2)}…`;
  runTrial({ delta: phase.pick.d, rho: phase.pick.rho, n: 200, trials: 20, seed: Math.floor(Math.random() * 1e6) });
}

const runTrial = latest("vector_trial", (r) => {
  phase.trial = r;
  const { d, rho } = phase.pick;
  const side = rho < r.theory_rho ? "below" : "above";
  $("phase-caption").textContent =
    `δ = ${d.toFixed(2)}, ρ = ${rho.toFixed(2)} (m = ${r.m}, k = ${r.k}): ${r.success} of ${r.trials} recovered exactly. ` +
    `This point is ${side} the large-n curve, which crosses δ = ${d.toFixed(2)} at ρ = ${r.theory_rho.toFixed(2)}.`;
  drawTrial();
});

function drawTrial() {
  const r = phase.trial;
  if (!r) return;
  const n = r.n;
  const top = Math.max(...r.truth.map(Math.abs), ...r.least_squares.map(Math.abs)) * 1.1;
  const { ctx, X, Y } = frame($("stems"), { x: [0, n], y: [-top, top], pad: { t: 58 }, xLabel: "entry", yFmt: (v) => minus(formatNumber(v, 2)) });
  const y0 = Y(0);
  r.least_squares.forEach((v, i) => line(ctx, [[X(i + 0.5), y0], [X(i + 0.5), Y(v)]], T.cyan, 1.2));
  r.l1.forEach((v, i) => {
    if (Math.abs(v) < 1e-9) return;
    line(ctx, [[X(i + 0.5), y0], [X(i + 0.5), Y(v)]], T.red, 1.6);
    ctx.fillStyle = T.red;
    ctx.beginPath();
    ctx.arc(X(i + 0.5), Y(v), 2.6, 0, 2 * Math.PI);
    ctx.fill();
  });
  ctx.strokeStyle = T.ink;
  ctx.lineWidth = 1.3;
  r.truth.forEach((v, i) => {
    if (v === 0) return;
    ctx.beginPath();
    ctx.arc(X(i + 0.5), Y(v), 5, 0, 2 * Math.PI);
    ctx.stroke();
  });
  legend(ctx, [["true vector (rings)", T.ink], ["L1", T.red], ["least squares", T.cyan]], X(2), 10);
  const pct = (e) => (e < 1e-6 ? minus(e.toExponential(0)) : `${(100 * e).toFixed(e < 0.01 ? 2 : 0)}%`);
  $("stems-caption").textContent =
    `The first of those problems: ${r.k} nonzeros among ${n} entries, ${r.m} measurements. ` +
    `L1 is off by ${pct(r.l1_error)} of the vector's length, least squares by ${pct(r.ls_error)}.`;

  const k = r.ista.map((_, i) => i + 1);
  const { ctx: c2, X: X2, Y: Y2 } = frame($("conv"), {
    x: [1, k.length], y: [1e-15, 1e3], logX: true, logY: true, xLabel: "iteration k", yLabel: "(F − F*) / F*",
    pad: { l: 60 },
    yFmt: (v) => minus(`1e${Math.round(Math.log10(v))}`), xFmt: (v) => String(v),
  });
  line(c2, k.map((kk) => [X2(kk), Y2(Math.min(1e3, r.bound_scale / (2 * kk)))]), T.faint, 1.2, [3, 3]);
  line(c2, k.map((kk) => [X2(kk), Y2(Math.min(1e3, (2 * r.bound_scale) / (kk + 1) ** 2))]), T.red, 1.2, [3, 3]);
  line(c2, k.map((kk, i) => [X2(kk), Y2(Math.max(1e-15, r.ista[i]))]), T.soft, 2);
  line(c2, k.map((kk, i) => [X2(kk), Y2(Math.max(1e-15, r.fista[i]))]), T.red, 2);
  legend(c2, [["ISTA", T.soft], ["FISTA", T.red], ["bounds", T.faint, [3, 3]]], X2(1.3), Y2(1e-11));
}

$("phase").addEventListener("click", pickPhase);
$("phase").addEventListener("keydown", (ev) => {
  if (ev.key !== "Enter" && ev.key !== " ") return;
  ev.preventDefault();
  const rect = $("phase").getBoundingClientRect();
  pickPhase({ clientX: rect.left + rect.width * 0.45, clientY: rect.top + rect.height * 0.62 });
});

// ---------------------------------------------------------------------------------------------- results table

function drawTable(m) {
  const body = $("results").querySelector("tbody");
  body.replaceChildren();
  const names = { pagoda: "Pagoda", dahlia: "Dahlia", shapes: "Shapes", digit: "Digit" };
  for (const [img, rows] of Object.entries(m.images.table)) {
    Object.entries(rows).forEach(([f, cell], i) => {
      const tr = document.createElement("tr");
      if (i === 0) tr.className = "first";
      const vals = [cell.multilevel, cell.random, cell.gaussian, cell.least_squares, cell.lowpass];
      const best = Math.max(...vals);
      const cells = [i === 0 ? names[img] : "", `${Math.round(+f * 100)}%`, ...vals.map((v) => v.toFixed(1))];
      cells.forEach((text, j) => {
        const td = document.createElement("td");
        td.textContent = text;
        if (j >= 1) td.className = "num";
        if (j >= 2 && vals[j - 2] === best) td.classList.add("best");
        if (j === 5) td.classList.add("ls");
        tr.append(td);
      });
      body.append(tr);
    });
  }
}

metricsP.then((m) => {
  phase.metrics = m.phase;
  drawPhase();
  drawTable(m);
  ready.then(() => {
    phase.pick = { d: 0.4, rho: m.phase.rhos.reduce((b, v) => (Math.abs(v - 0.3) < Math.abs(b - 0.3) ? v : b)) };
    phase.pick.d = m.phase.deltas.reduce((b, v) => (Math.abs(v - 0.4) < Math.abs(b - 0.4) ? v : b));
    drawPhase();
    runTrial({ delta: phase.pick.d, rho: phase.pick.rho, n: 200, trials: 20, seed: 1 });
  });
});

// ---------------------------------------------------------------------------------------------- redraw

function redrawAll() {
  T = theme();
  if (hero.start) {
    drawHeroStatic(hero.start);
    drawTrace();
  }
  if (comp.last) drawCompression(comp.last);
  if (shapes) drawShapes(shapes);
  drawPhase();
  drawTrial();
}
onThemeChange(redrawAll);
window.addEventListener("resize", debounce(redrawAll, 150));
