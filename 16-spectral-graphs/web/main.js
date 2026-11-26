import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, hexToRgb, mix, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = [
  "spectral/__init__.py", "spectral/graph.py", "spectral/pagerank.py", "spectral/eigen.py", "spectral/cluster.py",
  "spectral/cheeger.py", "spectral/ppr.py", "web/__init__.py", "web/bridge.py", "data/graphs.npz",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every number on the page is computed in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const reducedMotion = prefersReducedMotion();
const thousands = (n) => Math.round(n).toLocaleString("en-US");
const minus = (s) => String(s).replace(/-/g, "−");
const fixed = (x, d = 3) => minus(Number(x).toFixed(d));
const pct = (x, d = 1) => `${(100 * x).toFixed(d)}%`;

const theme = () => ({
  stone: cssColor("--stone"), surface: cssColor("--surface"), ink: cssColor("--ink"), soft: cssColor("--ink-soft"),
  faint: cssColor("--ink-faint"), rule: cssColor("--rule"), plate: cssColor("--plate"), edge: cssColor("--plate-edge"),
  line: cssColor("--plate-line"), sand: cssColor("--sand"), pos: cssColor("--pos"), neg: cssColor("--neg"),
  teal: cssColor("--teal"), red: cssColor("--vermilion"),
});
let T = theme();
const MONO = (size = 10) => `${size}px "Martian Mono", ui-monospace, Menlo, monospace`;
const rgba = (hex, a) => {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
};
const rgb = (c) => `rgb(${c.join(",")})`;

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

// ---------------------------------------------------------------------------------------------- chart helpers

function niceTicks(lo, hi, count = 5) {
  const span = hi - lo || 1;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function frame(canvas, { x, y, pad = {}, xLabel = "", yLabel = "", xFmt = String, yFmt = String, logY = false, yTicks }) {
  // fitCanvas keeps the context when the size is unchanged, so undo the previous draw's clip first.
  if (canvas._clipped) canvas.getContext("2d").restore();
  const { ctx, width, height } = fitCanvas(canvas);
  const P = { l: 52, r: 14, t: 12, b: 36, ...pad };
  ctx.clearRect(0, 0, width, height);
  const ly = (v) => (logY ? Math.log10(v) : v);
  const X = (v) => P.l + ((v - x[0]) / (x[1] - x[0] || 1)) * (width - P.l - P.r);
  const Y = (v) => height - P.b - ((ly(v) - ly(y[0])) / (ly(y[1]) - ly(y[0]) || 1)) * (height - P.t - P.b);
  ctx.font = MONO(9);
  ctx.strokeStyle = T.rule;
  ctx.fillStyle = T.faint;
  ctx.lineWidth = 1;
  const yt = yTicks || (logY ? logTicks(y[0], y[1]) : niceTicks(y[0], y[1], 4));
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of yt) {
    ctx.beginPath();
    ctx.moveTo(P.l, Y(v));
    ctx.lineTo(width - P.r, Y(v));
    ctx.stroke();
    ctx.fillText(minus(yFmt(v)), P.l - 6, Y(v));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of niceTicks(x[0], x[1], 5)) ctx.fillText(minus(xFmt(v)), X(v), height - P.b + 6);
  ctx.fillText(xLabel, P.l + (width - P.l - P.r) / 2, height - 14);
  if (yLabel) {
    ctx.save();
    ctx.translate(11, P.t + (height - P.t - P.b) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, -4);
    ctx.restore();
  }
  // Everything drawn after this stays inside the plot area.
  ctx.save();
  canvas._clipped = true;
  ctx.beginPath();
  ctx.rect(P.l, P.t - 2, width - P.l - P.r, height - P.t - P.b + 4);
  ctx.clip();
  return { ctx, X, Y, width, height, P };
}

function logTicks(a, b) {
  const out = [];
  const lo = Math.ceil(Math.log10(a));
  const hi = Math.floor(Math.log10(b));
  const step = Math.max(1, Math.ceil((hi - lo) / 5));
  for (let e = lo; e <= hi; e += step) out.push(10 ** e);
  return out;
}

const sup = (e) => String(e).replace(/-/g, "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]);
const logFmt = (v) => `10${sup(Math.round(Math.log10(v)))}`;

function line(ctx, xs, ys, X, Y, color, width = 1.6, dash = []) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  let started = false;
  xs.forEach((x, i) => {
    const y = ys[i];
    if (y === null || !Number.isFinite(Y(y))) {
      started = false;
      return;
    }
    if (started) ctx.lineTo(X(x), Y(y));
    else ctx.moveTo(X(x), Y(y));
    started = true;
  });
  ctx.stroke();
  ctx.restore();
}

function legend(ctx, items, x, y) {
  ctx.save();
  ctx.font = MONO(9);
  const w = Math.max(...items.map(([t]) => ctx.measureText(t).width)) + 34;
  ctx.fillStyle = rgba(T.surface, 0.92);
  ctx.fillRect(x - 6, y - 4, w, items.length * 16 + 6);
  items.forEach(([text, color, dash], i) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dash || []);
    ctx.beginPath();
    ctx.moveTo(x, y + 8 + i * 16);
    ctx.lineTo(x + 18, y + 8 + i * 16);
    ctx.stroke();
    ctx.fillStyle = T.soft;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x + 24, y + 8 + i * 16);
  });
  ctx.restore();
}

// ---------------------------------------------------------------------------------------------- the plate

/** Deterministic pseudo-random numbers, so the sand doesn't shimmer between redraws. */
function hash(i) {
  let x = (i + 1) * 2654435761;
  x ^= x >>> 15;
  x = Math.imul(x, 2246822519);
  x ^= x >>> 13;
  return ((x >>> 0) % 100000) / 100000;
}

/** The dark plate itself: blued steel with a faint sheen. */
function drawPlate(ctx, width, height) {
  ctx.fillStyle = T.plate;
  ctx.fillRect(0, 0, width, height);
  const g = ctx.createRadialGradient(width * 0.3, height * 0.25, 0, width * 0.3, height * 0.25, width * 0.9);
  g.addColorStop(0, "rgba(255,255,255,0.06)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, width, height);
}

/** Sand grains scattered around a point; `amount` scales how many. */
function sandAt(ctx, x, y, seed, amount, radius) {
  const n = Math.round(14 * amount);
  ctx.fillStyle = T.sand;
  for (let k = 0; k < n; k++) {
    const a = hash(seed * 97 + k) * 2 * Math.PI;
    const r = radius * Math.sqrt(hash(seed * 131 + k + 7));
    const s = 0.7 + hash(seed * 17 + k) * 0.9;
    ctx.fillRect(x + r * Math.cos(a), y + r * Math.sin(a), s, s);
  }
}

/** Colour of a vertex with eigenvector value v, relative to the largest |v|. */
function vertexColour(v, vmax) {
  const t = Math.min(1, Math.abs(v) / (vmax || 1));
  const base = hexToRgb(T.edge);
  return mix(base, hexToRgb(v >= 0 ? T.pos : T.neg), 0.25 + 0.75 * Math.sqrt(t));
}

const PL = { data: null, k: 1, normalized: true, draw: false, pos: [], edges: [], bowing: false, phase: 0, drag: null, hover: -1 };

function plateGeometry() {
  const c = $("plate");
  const { width, height } = c.getBoundingClientRect();
  const m = 26;
  const s = Math.min(width, height) - 2 * m;
  return { s, map: (x, y) => [m + x * s, m + y * s], inv: (px, py) => [(px - m) / s, (py - m) / s] };
}

function nodalDomains(vec, edges, n) {
  const tol = 1e-9 * Math.max(...vec.map(Math.abs));
  const sign = vec.map((v) => (v > tol ? 1 : v < -tol ? -1 : 0));
  const parent = Array.from({ length: n }, (_, i) => i);
  const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  for (let k = 0; k < edges.length; k += 2) {
    const a = edges[k], b = edges[k + 1];
    if (sign[a] !== 0 && sign[a] === sign[b]) parent[find(a)] = find(b);
  }
  const roots = new Set();
  for (let i = 0; i < n; i++) if (sign[i] !== 0) roots.add(find(i));
  return roots.size;
}

function multiplicity(values, k) {
  const tol = 1e-6 * Math.max(1, Math.abs(values[values.length - 1]));
  let lo = k, hi = k;
  while (lo > 0 && Math.abs(values[lo - 1] - values[k]) < tol) lo--;
  while (hi < values.length - 1 && Math.abs(values[hi + 1] - values[k]) < tol) hi++;
  return { first: lo, count: hi - lo + 1 };
}

function drawPlateGraph() {
  const c = $("plate");
  const { ctx, width, height } = fitCanvas(c);
  drawPlate(ctx, width, height);
  const d = PL.data;
  const g = plateGeometry();
  const pos = PL.draw ? PL.pos : d ? Array.from({ length: d.n }, (_, i) => [d.pos[2 * i], d.pos[2 * i + 1]]) : [];
  const edges = PL.draw ? PL.edges.flat() : d ? d.edges : [];
  const n = pos.length;
  const P = pos.map(([x, y]) => g.map(x, y));
  // Vertex sizes follow the plate, so a phone-sized plate isn't all rings.
  const z = Math.max(0.5, Math.min(1, g.s / 520));
  const vec = d && d.n === n && n > 0 ? d.vectors.slice(PL.k * n, PL.k * n + n) : null;
  const amp = PL.bowing ? Math.cos(PL.phase) : 1;
  ctx.lineWidth = 1.1;
  ctx.strokeStyle = T.line;
  ctx.beginPath();
  for (let k = 0; k < edges.length; k += 2) {
    ctx.moveTo(...P[edges[k]]);
    ctx.lineTo(...P[edges[k + 1]]);
  }
  ctx.stroke();
  const vmax = vec ? Math.max(...vec.map(Math.abs)) : 1;
  // Sand: where an edge's endpoints have opposite signs the mode passes through zero, at the fraction
  // t = vᵢ / (vᵢ − vⱼ) along the edge. On a real plate that is where sand collects.
  if (vec) {
    for (let k = 0; k < edges.length; k += 2) {
      const a = edges[k], b = edges[k + 1];
      if (vec[a] * vec[b] < 0) {
        const t = vec[a] / (vec[a] - vec[b]);
        const x = P[a][0] + t * (P[b][0] - P[a][0]);
        const y = P[a][1] + t * (P[b][1] - P[a][1]);
        sandAt(ctx, x, y, k, z, 5.5 * z);
      }
    }
    for (let i = 0; i < n; i++) if (Math.abs(vec[i]) < 1e-6 * vmax) sandAt(ctx, P[i][0], P[i][1], 5000 + i, 1.4 * z, 8 * z);
  }
  const clubs = PL.data && PL.data.labels && !PL.draw && $("p-clubs").checked;
  for (let i = 0; i < n; i++) {
    const v = vec ? vec[i] * amp : 0;
    const r = z * (vec ? 4 + 9 * Math.sqrt(Math.abs(v) / vmax) : 7);
    ctx.beginPath();
    ctx.arc(P[i][0], P[i][1], r, 0, 2 * Math.PI);
    ctx.fillStyle = vec ? rgb(vertexColour(v, vmax)) : T.sand;
    ctx.fill();
    if (clubs) {
      ctx.beginPath();
      ctx.arc(P[i][0], P[i][1], 15 * z, 0, 2 * Math.PI);
      ctx.strokeStyle = d.labels[i] ? rgba(T.sand, 0.85) : rgba(T.sand, 0.35);
      ctx.setLineDash(d.labels[i] ? [] : [2, 3]);
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (i === PL.hover) {
      ctx.beginPath();
      ctx.arc(P[i][0], P[i][1], r + 4, 0, 2 * Math.PI);
      ctx.strokeStyle = T.sand;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
  if (PL.drag && PL.drag.to) {
    ctx.beginPath();
    ctx.moveTo(...P[PL.drag.from]);
    ctx.lineTo(...PL.drag.to);
    ctx.strokeStyle = T.sand;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (PL.draw && n === 0) {
    ctx.fillStyle = rgba(T.sand, 0.6);
    ctx.font = '16px "Newsreader", Georgia, serif';
    ctx.textAlign = "center";
    ctx.fillText("Click to place a vertex.", width / 2, height / 2);
  }
  drawStrip();
}

function drawStrip() {
  const c = $("strip");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  const d = PL.data;
  if (!d || !d.values.length) return;
  const vals = d.values;
  const top = PL.normalized ? 2 : Math.max(1, vals[vals.length - 1]);
  const m = 14;
  const X = (v) => m + (v / top) * (width - 2 * m);
  ctx.strokeStyle = T.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(m, height - 20);
  ctx.lineTo(width - m, height - 20);
  ctx.stroke();
  vals.forEach((v, i) => {
    const sel = i === PL.k;
    ctx.strokeStyle = sel ? T.pos : rgba(T.ink, 0.45);
    ctx.lineWidth = sel ? 2.5 : 1;
    ctx.beginPath();
    ctx.moveTo(X(v), height - 20);
    ctx.lineTo(X(v), sel ? 6 : 18);
    ctx.stroke();
  });
  ctx.font = MONO(9);
  ctx.fillStyle = T.faint;
  ctx.textBaseline = "top";
  for (const t of niceTicks(0, top, 4)) {
    ctx.textAlign = t === 0 ? "left" : t >= top ? "right" : "center";
    ctx.fillText(minus(t), X(t), height - 14);
  }
}

function updatePlateText() {
  const d = PL.data;
  if (!d) return;
  const n = d.n;
  const k = Math.min(PL.k, n - 1);
  $("mode-k").textContent = k + 1;
  $("mode-n").textContent = n;
  $("mode-lambda").textContent = fixed(d.values[k], 4);
  const vec = d.vectors.slice(k * n, k * n + n);
  const dom = nodalDomains(vec, d.edges, n);
  const mult = multiplicity(d.values, k);
  // Courant's theorem for graphs (Davies, Gladwell, Leydold and Stadler): an eigenvector of the k-th eigenvalue
  // with multiplicity r has at most k + r − 1 strong nodal domains.
  $("p-domains").textContent = dom;
  $("p-courant").textContent = `≤ ${mult.first + mult.count}`;
  $("p-phi").textContent = d.split ? fixed(d.split.phi, 3) : "–";
  $("p-ms").textContent = `${formatNumber(d.ms, 3)} ms`;
  let note;
  if (d.components > 1) {
    note = `The graph has ${d.components} pieces, so λ = 0 appears ${d.components} times: one constant mode per piece.`;
  } else if (k === 0) {
    note = "Mode 1 is the constant mode with λ = 0. Nothing moves, so there is no sand. (For the normalized Laplacian it is constant after dividing by √degree.)";
  } else if (k === 1) {
    note = "Mode 2 is the Fiedler vector. Its sign cuts the graph where the fewest edges have to break for the size of the pieces.";
    if (d.accuracy !== undefined) {
      const w = d.wrong.length;
      note += ` The best sweep along it puts ${n - w} of the 34 members with the club they joined after the split in 1977${w ? `; the exception is member ${d.wrong.map((i) => i + 1).join(", ")}` : ""}. Solid rings mark the officer's club, dotted ones Mr. Hi's.`;
    }
  } else {
    note = `Mode ${k + 1} cuts the graph into ${dom} regions of one sign. Higher modes vibrate faster and break into more pieces.`;
  }
  if (mult.count > 1) note += ` This eigenvalue is repeated ${mult.count} times, so any mix of its modes is also a mode.`;
  $("mode-note").textContent = note;
}

const computePlate = latest("plate", (r) => {
  PL.data = r;
  PL.k = Math.min(PL.k, Math.max(0, r.n - 1));
  $("mode").max = Math.max(1, r.n);
  $("mode").value = PL.k + 1;
  if (!PL.draw && !PL.karatePos) {
    PL.karatePos = Array.from({ length: r.n }, (_, i) => [r.pos[2 * i], r.pos[2 * i + 1]]);
    PL.karateEdges = r.edges;
    drawKppr();
  }
  updatePlateText();
  drawPlateGraph();
});

function requestPlate() {
  const normalized = PL.normalized;
  if (PL.draw) {
    if (PL.pos.length === 0) {
      PL.data = null;
      drawPlateGraph();
      return;
    }
    computePlate({ n: PL.pos.length, edges: PL.edges.flat(), normalized, layout: PL.pos.flat() });
  } else computePlate({ normalized });
}

function vertexAt(px, py) {
  const g = plateGeometry();
  const pos = PL.draw ? PL.pos : PL.data ? Array.from({ length: PL.data.n }, (_, i) => [PL.data.pos[2 * i], PL.data.pos[2 * i + 1]]) : [];
  let best = -1, bd = 14;
  pos.forEach(([x, y], i) => {
    const [qx, qy] = g.map(x, y);
    const dd = Math.hypot(qx - px, qy - py);
    if (dd < bd) {
      bd = dd;
      best = i;
    }
  });
  return best;
}

function setupPlate() {
  const c = $("plate");
  const local = (e) => {
    const b = c.getBoundingClientRect();
    return [e.clientX - b.left, e.clientY - b.top];
  };
  c.addEventListener("pointerdown", (e) => {
    if (!PL.draw || e.button === 2) return;
    const [px, py] = local(e);
    const i = vertexAt(px, py);
    if (i >= 0) {
      PL.drag = { from: i, to: null };
      c.setPointerCapture(e.pointerId);
      return;
    }
    const [x, y] = plateGeometry().inv(px, py);
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    PL.pos.push([x, y]);
    requestPlate();
  });
  c.addEventListener("pointermove", (e) => {
    const [px, py] = local(e);
    if (PL.drag) {
      PL.drag.to = [px, py];
      drawPlateGraph();
      return;
    }
    const h = vertexAt(px, py);
    if (h !== PL.hover) {
      PL.hover = h;
      if (!PL.bowing) drawPlateGraph();
    }
  });
  c.addEventListener("pointerup", (e) => {
    if (!PL.drag) return;
    const [px, py] = local(e);
    const j = vertexAt(px, py);
    const i = PL.drag.from;
    PL.drag = null;
    if (j >= 0 && j !== i) {
      const at = PL.edges.findIndex(([a, b]) => (a === i && b === j) || (a === j && b === i));
      if (at >= 0) PL.edges.splice(at, 1);
      else PL.edges.push([i, j]);
      requestPlate();
    } else drawPlateGraph();
  });
  c.addEventListener("contextmenu", (e) => {
    if (!PL.draw) return;
    e.preventDefault();
    const [px, py] = local(e);
    const i = vertexAt(px, py);
    if (i < 0) return;
    PL.pos.splice(i, 1);
    PL.edges = PL.edges.filter(([a, b]) => a !== i && b !== i).map(([a, b]) => [a > i ? a - 1 : a, b > i ? b - 1 : b]);
    requestPlate();
  });
  $("mode").addEventListener("input", () => {
    PL.k = +$("mode").value - 1;
    updatePlateText();
    drawPlateGraph();
  });
  $("strip").addEventListener("click", (e) => {
    const d = PL.data;
    if (!d) return;
    const b = $("strip").getBoundingClientRect();
    const top = PL.normalized ? 2 : Math.max(1, d.values[d.values.length - 1]);
    const v = ((e.clientX - b.left - 14) / (b.width - 28)) * top;
    let best = 0;
    d.values.forEach((x, i) => {
      if (Math.abs(x - v) < Math.abs(d.values[best] - v)) best = i;
    });
    PL.k = best;
    $("mode").value = best + 1;
    updatePlateText();
    drawPlateGraph();
  });
  document.querySelectorAll('input[name="lap"]').forEach((el) =>
    el.addEventListener("change", () => {
      PL.normalized = el.value === "norm" && el.checked;
      requestPlate();
    }),
  );
  $("p-clubs").addEventListener("change", drawPlateGraph);
  $("p-bow").addEventListener("click", () => {
    PL.bowing = !PL.bowing;
    $("p-bow").textContent = PL.bowing ? "Stop" : "Bow the plate";
    if (PL.bowing) bow();
    else drawPlateGraph();
  });
  $("p-draw").addEventListener("click", () => {
    PL.draw = true;
    // Start from a ring of eight, which has easy-to-read modes.
    PL.pos = Array.from({ length: 8 }, (_, i) => [0.5 + 0.35 * Math.cos((2 * Math.PI * i) / 8), 0.5 + 0.35 * Math.sin((2 * Math.PI * i) / 8)]);
    PL.edges = Array.from({ length: 8 }, (_, i) => [i, (i + 1) % 8]);
    PL.k = 1;
    $("p-help").hidden = false;
    requestPlate();
  });
  $("p-reset").addEventListener("click", () => {
    PL.draw = false;
    PL.k = 1;
    $("p-help").hidden = true;
    requestPlate();
  });
}

function bow() {
  let last = performance.now();
  const step = (now) => {
    if (!PL.bowing) return;
    const d = PL.data;
    // Frequency grows like √λ, as for a vibrating membrane; scaled so the slowest mode is easy to follow.
    const lam = d ? Math.max(0.02, d.values[PL.k]) : 1;
    PL.phase += ((now - last) / 1000) * 2 * Math.PI * 0.9 * Math.sqrt(lam / 0.13);
    last = now;
    drawPlateGraph();
    if (!reducedMotion) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------------------------------------- PageRank

let prData = null;
const computePr = latest("pagerank", (r) => {
  prData = r;
  const ol = $("pr-top");
  ol.innerHTML = "";
  const max = r.top[0].score;
  for (const a of r.top) {
    const li = document.createElement("li");
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = a.name;
    const bar = document.createElement("span");
    bar.className = "bar";
    bar.style.width = `${(100 * a.score) / max}%`;
    name.appendChild(bar);
    const val = document.createElement("span");
    val.className = "val";
    val.textContent = `${(100 * a.score).toFixed(2)}%`;
    li.append(name, val);
    ol.appendChild(li);
  }
  $("pr-its").textContent = thousands(r.iterations);
  $("pr-rate").textContent = fixed(r.rate, 4);
  $("pr-l2").textContent = fixed(r.lambda2, 4);
  $("pr-mass").textContent = fixed(r.mass[r.mass.length - 1], 4);
  drawPrChart();
});

function drawPrChart() {
  const r = prData;
  if (!r) return;
  const e = r.error.map((v) => (v > 1e-15 ? v : null));
  const n = e.length;
  const { ctx, X, Y } = frame($("pr-chart"), {
    x: [1, Math.max(10, n)], y: [1e-14, 2], logY: true, xLabel: "iteration", yLabel: "error ‖xₖ − π‖₁", xFmt: thousands, yFmt: logFmt,
  });
  const ks = Array.from({ length: n }, (_, i) => i + 1);
  line(ctx, ks, ks.map((k) => 2 * r.alpha ** k), X, Y, T.faint, 1, [2, 3]);
  const k0 = Math.min(5, n - 1);
  if (e[k0]) line(ctx, ks, ks.map((k) => Math.max(1e-15, e[k0] * r.lambda2 ** (k - k0 - 1))), X, Y, T.teal, 1, [6, 4]);
  line(ctx, ks, e, X, Y, r.mass[r.mass.length - 1] < 0.999 ? T.red : T.ink, 2);
  legend(ctx, [["error", r.mass[r.mass.length - 1] < 0.999 ? T.red : T.ink], ["bound 2αᵏ", T.faint, [2, 3]], ["slope |λ₂(G)|", T.teal, [6, 4]]], X(1) + 10, Y(1e-12) - 50);
}

function prArgs() {
  return { alpha: +$("pr-alpha").value / 100, dangling: document.querySelector('input[name="dangle"]:checked').value };
}

async function fillPrTable() {
  const m = await metricsP;
  const body = $("pr-table").querySelector("tbody");
  body.innerHTML = "";
  const names = { karate: "Karate club (undirected)", email: "Email, who wrote to whom", polblogs: "Political blogs", wiki: "Wikipedia (Wikispeedia)" };
  for (const k of ["karate", "email", "polblogs", "wiki"]) {
    const g = m.pagerank.graphs[k];
    const d = m.datasets[k];
    const tr = document.createElement("tr");
    const classes = !g.closed_classes.length
      ? "none"
      : g.closed_classes.length === 1 && g.closed_classes[0].size === d.lcc_nodes
        ? `the whole graph, period ${g.closed_classes[0].period}`
        : g.closed_classes.map((c) => `(${c.size}, ${c.period})`).join(", ");
    [names[k], thousands(d.nodes), thousands(d.dangling), thousands(g.iterations), fixed(g.measured_rate, 4), fixed(g.lambda2, 4), classes].forEach((v, i) => {
      const td = document.createElement("td");
      td.textContent = v;
      if (i > 0 && i < 6) td.className = "num";
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
  const pb = m.pagerank.graphs.polblogs;
  $("pr-text").textContent =
    `In every network the error falls at the rate |λ₂(G)|, measured from the slope and computed independently by Arnoldi. ` +
    `On the political blogs it is exactly α = 0.85. The reason is a closed class: ${pb.closed_members.join(" and ")} ` +
    `link only to each other, so a reader who reaches them can only leave by teleporting. That pair is a cycle of period 2, ` +
    `which gives the link matrix an eigenvalue of −1 and G one of −α. The other networks have no closed class, ` +
    `and their rates are well below α.`;
}

// ---------------------------------------------------------------------------------------------- Lanczos

const LZ = { data: null, s: 0, playing: false, token: 0 };

function drawLanczos() {
  const d = LZ.data;
  const c = $("lanczos");
  if (!d) return;
  const steps = d.history.length;
  const { ctx, X, Y, width, P } = frame(c, { x: [0, steps + 1], y: [0, 2], xLabel: "Lanczos step", yLabel: "Ritz values", xFmt: thousands, yFmt: (v) => v.toFixed(1) });
  ctx.strokeStyle = rgba(T.teal, 0.55);
  ctx.lineWidth = 0.8;
  for (const v of [...d.low, ...d.high]) {
    ctx.beginPath();
    ctx.moveTo(P.l, Y(v));
    ctx.lineTo(width - P.r, Y(v));
    ctx.stroke();
  }
  for (let j = 0; j < LZ.s; j++) {
    const h = d.history[j];
    ctx.fillStyle = j === LZ.s - 1 ? T.pos : T.ink;
    for (const v of h) ctx.fillRect(X(j + 1) - 1, Y(v) - 1, 2.2, 2.2);
  }
  const h = d.history[Math.max(0, LZ.s - 1)];
  const gap = LZ.s >= 2 ? Math.abs(h[1] - d.low[1]) : null;
  $("lz-caption").textContent = LZ.s
    ? `Step ${LZ.s} of ${steps}, on the ${thousands(d.n)}-vertex email network. Second smallest Ritz value ${fixed(h[1] ?? 0, 6)}; true λ₂ ${fixed(d.low[1], 6)}${gap === null ? "" : gap < 1e-12 ? ", equal to 12 digits" : `, gap ${formatNumber(gap, 2)}`}.`
    : "Press Run Lanczos.";
}

async function playLanczos() {
  if (!LZ.data) LZ.data = await runtime.call("lanczos", { name: "email", steps: 80 });
  const token = ++LZ.token;
  LZ.s = 0;
  while (token === LZ.token && LZ.s < LZ.data.history.length) {
    LZ.s++;
    drawLanczos();
    await new Promise((res) => setTimeout(res, reducedMotion ? 0 : 70));
  }
}

async function fillLzTable() {
  const m = await metricsP;
  const body = $("lz-table").querySelector("tbody");
  body.innerHTML = "";
  for (const k of ["karate", "email", "polblogs", "wiki"]) {
    const g = m.eigen.graphs[k];
    const tr = document.createElement("tr");
    [k === "polblogs" ? "blogs" : k, thousands(g.n), thousands(g.lanczos_steps), formatNumber(g.lanczos_diff, 2), thousands(g.inverse_matvecs)].forEach((v, i) => {
      const td = document.createElement("td");
      td.textContent = v;
      if (i) td.className = "num";
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
}

// ---------------------------------------------------------------------------------------------- blogs

let blogData = null;
const tauOf = (v) => (v === 0 ? 0 : 0.05 * 10 ** ((v / 100) * 3));
const computeBlogs = latest("blogs", (r) => {
  blogData = r;
  $("cl-acc").textContent = pct(r.accuracy);
  $("cl-small").textContent = `${thousands(r.smaller)} blogs`;
  $("cl-l2").textContent = fixed(r.lambda2, 4);
  drawBlogs();
});

function drawBlogs() {
  const r = blogData;
  const c = $("blogs");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  if (!r) return;
  const n = r.labels.length;
  const xs = [], ys = [];
  for (let i = 0; i < n; i++) {
    xs.push(r.xy[2 * i]);
    ys.push(r.xy[2 * i + 1]);
  }
  // Scale by robust ranges so a few far-out points don't squash the rest.
  const q = (a, p) => [...a].sort((u, v) => u - v)[Math.floor(p * (a.length - 1))];
  const sx = Math.max(Math.abs(q(xs, 0.01)), Math.abs(q(xs, 0.99))) * 1.25 || 1;
  const sy = Math.max(Math.abs(q(ys, 0.01)), Math.abs(q(ys, 0.99))) * 1.25 || 1;
  const m = 16;
  const X = (x) => width / 2 + (x / sx) * (width / 2 - m);
  const Y = (y) => height / 2 - (y / sy) * (height / 2 - m);
  ctx.strokeStyle = T.rule;
  ctx.beginPath();
  ctx.moveTo(m, height / 2);
  ctx.lineTo(width - m, height / 2);
  ctx.stroke();
  ctx.strokeStyle = T.ink;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(X(0), m);
  ctx.lineTo(X(0), height - m);
  ctx.stroke();
  ctx.setLineDash([]);
  for (let i = 0; i < n; i++) {
    const x = Math.max(m, Math.min(width - m, X(xs[i])));
    const y = Math.max(m, Math.min(height - m, Y(ys[i])));
    ctx.beginPath();
    ctx.arc(x, y, 1.6 + Math.min(4, Math.sqrt(r.degree[i]) / 3), 0, 2 * Math.PI);
    ctx.fillStyle = rgba(r.labels[i] ? T.pos : T.neg, 0.75);
    ctx.fill();
  }
}

const CL = { net: "polblogs" };

async function fillClTable() {
  const m = await metricsP;
  const t = m.clustering.table[CL.net];
  const body = $("cl-table").querySelector("tbody");
  body.innerHTML = "";
  const best = Math.max(...Object.entries(t).filter(([k]) => k !== "Known groups").map(([, r]) => r.accuracy));
  for (const [name, r] of Object.entries(t)) {
    const tr = document.createElement("tr");
    if (name === "Known groups") tr.className = "truth";
    [name, thousands(r.groups), pct(r.accuracy), fixed(r.ari, 3), fixed(r.nmi, 3), fixed(r.modularity, 3)].forEach((v, i) => {
      const td = document.createElement("td");
      td.textContent = v;
      if (i) td.className = "num";
      if (i === 2 && name !== "Known groups" && r.accuracy === best) td.className += " good";
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
}

// ---------------------------------------------------------------------------------------------- Cheeger

let chData = null;
const computeCh = latest("cheeger", (r) => {
  chData = r;
  drawCheeger();
  drawChLine();
  drawChScatter();
});

function drawCheeger() {
  const r = chData;
  const c = $("cheeger");
  const { ctx, width, height } = fitCanvas(c);
  drawPlate(ctx, width, height);
  if (!r) return;
  const m = 24;
  const s = Math.min(width, height) - 2 * m;
  const ox = (width - s) / 2, oy = (height - s) / 2;
  const P = Array.from({ length: r.n }, (_, i) => [ox + r.pos[2 * i] * s, oy + r.pos[2 * i + 1] * s]);
  const best = new Set(r.best);
  const sweep = new Set(r.sweep_set);
  for (let k = 0; k < r.edges.length; k += 2) {
    const a = r.edges[k], b = r.edges[k + 1];
    const cut = best.has(a) !== best.has(b);
    ctx.beginPath();
    ctx.moveTo(...P[a]);
    ctx.lineTo(...P[b]);
    ctx.strokeStyle = cut ? T.sand : T.line;
    ctx.lineWidth = cut ? 1.6 : 1;
    ctx.setLineDash(cut ? [4, 3] : []);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (let i = 0; i < r.n; i++) {
    ctx.beginPath();
    ctx.arc(...P[i], 8, 0, 2 * Math.PI);
    ctx.fillStyle = best.has(i) ? T.pos : T.neg;
    ctx.fill();
    if (sweep.has(i)) {
      ctx.beginPath();
      ctx.arc(...P[i], 12.5, 0, 2 * Math.PI);
      ctx.strokeStyle = T.sand;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
  const same = r.best.length === r.sweep_set.length && r.best.every((i) => sweep.has(i));
  const sameComp = r.best.length + r.sweep_set.length === r.n && r.best.every((i) => !sweep.has(i));
  $("ch-caption").textContent =
    `${r.n} vertices, ${r.edges.length / 2} edges. Best cut φ = ${fixed(r.phi, 4)} (dashed edges are the ones it cuts). ` +
    (same || sameComp ? "The sweep found the same cut." : `The sweep found a different cut, with φ = ${fixed(r.sweep, 4)}.`);
}

function drawChLine() {
  const r = chData;
  if (!r) return;
  const c = $("ch-line");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  const top = Math.max(r.upper, 0.2) * 1.08;
  const m = 18;
  const X = (v) => m + (v / top) * (width - 2 * m);
  const yb = height / 2 + 6;
  ctx.strokeStyle = T.rule;
  ctx.lineWidth = 6;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(X(0), yb);
  ctx.lineTo(X(top), yb);
  ctx.stroke();
  ctx.strokeStyle = rgba(T.teal, 0.5);
  ctx.beginPath();
  ctx.moveTo(X(r.lower), yb);
  ctx.lineTo(X(r.upper), yb);
  ctx.stroke();
  ctx.lineCap = "butt";
  const marks = [
    [r.lower, "λ₂/2", T.teal, -1],
    [r.phi, "φ(G)", T.pos, 1],
    [r.sweep, "sweep", T.sand, -1],
    [r.upper, "√(2λ₂)", T.teal, 1],
  ];
  ctx.font = MONO(9);
  ctx.textAlign = "center";
  marks.forEach(([v, label, col, side], i) => {
    ctx.fillStyle = col === T.sand ? T.ink : col;
    ctx.beginPath();
    ctx.arc(X(v), yb, i === 2 ? 3 : 5, 0, 2 * Math.PI);
    ctx.fill();
    if (i === 2 && Math.abs(r.sweep - r.phi) < 1e-9) return;
    ctx.textBaseline = side < 0 ? "bottom" : "top";
    ctx.fillText(`${label} ${fixed(v, 3)}`, Math.min(width - 40, Math.max(40, X(v))), yb + side * 11);
  });
}

async function drawChScatter() {
  const m = await metricsP;
  const pts = m.cheeger.random;
  const { ctx, X, Y, width } = frame($("ch-scatter"), { x: [0, 1.1], y: [0, 0.8], xLabel: "λ₂ of the normalized Laplacian", yLabel: "φ(G) by enumeration", yFmt: (v) => v.toFixed(1), xFmt: String });
  const lam = Array.from({ length: 120 }, (_, i) => (i / 119) * 1.1);
  line(ctx, lam, lam.map((l) => l / 2), X, Y, T.faint, 1.2, [5, 4]);
  line(ctx, lam, lam.map((l) => Math.sqrt(2 * l)), X, Y, T.faint, 1.2, [2, 3]);
  const cols = { "Erdős–Rényi": T.teal, "random 3-regular": T.pos, "two blocks": T.neg };
  for (const p of pts) {
    ctx.beginPath();
    ctx.arc(X(p.lambda2), Y(p.phi), 2.6, 0, 2 * Math.PI);
    ctx.fillStyle = rgba(cols[p.family], 0.75);
    ctx.fill();
  }
  if (chData) {
    ctx.beginPath();
    ctx.arc(X(chData.lambda2), Y(chData.phi), 6, 0, 2 * Math.PI);
    ctx.strokeStyle = T.red;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  legend(ctx, [["λ₂/2", T.faint, [5, 4]], ["√(2λ₂)", T.faint, [2, 3]], ["Erdős–Rényi", T.teal], ["random 3-regular", T.pos], ["two blocks", T.neg], ["this graph", T.red]], Math.min(width - 160, X(0.78)), 14);
  $("ch-text").textContent =
    `${thousands(pts.length)} random graphs of 10 to 18 vertices, each with its best cut found by trying every set. ` +
    `Both bounds held every time${m.cheeger.all_hold ? "" : " except some"}. The sweep found the best cut in ${pct(m.cheeger.sweep_optimal, 0)} of them, ` +
    `and was never worse than ${fixed(m.cheeger.worst_sweep_ratio, 2)} times the best. Every point sits much closer to the lower bound than to the upper one.`;
}

// ---------------------------------------------------------------------------------------------- personalized PageRank

const computeNb = latest("neighbourhood", (r) => {
  const ol = $("pp-members");
  ol.innerHTML = "";
  if (r.error) {
    $("pp-reading").textContent = r.error;
    return;
  }
  r.members.forEach((name, i) => {
    const li = document.createElement("li");
    if (i === 0) li.className = "seed";
    const s = document.createElement("span");
    s.className = "name";
    s.textContent = name;
    li.appendChild(s);
    ol.appendChild(li);
  });
  $("pp-reading").textContent =
    `${thousands(r.members.length)} articles with conductance ${fixed(r.phi, 2)}: ${pct(1 - r.phi, 0)} of their links stay ` +
    `inside, against ${pct(1 - r.random_phi, 0)} for random sets of the same size. Push did ${thousands(r.work)} units of work ` +
    `(the graph has ${thousands(r.edges_total)} link entries) and reached ${thousands(r.touched)} articles. ${formatNumber(r.ms, 3)} ms.`;
  const ul = $("pp-subjects");
  ul.innerHTML = "";
  for (const s of r.subjects) {
    const li = document.createElement("li");
    li.textContent = `${s.name} ${s.count}`;
    ul.appendChild(li);
  }
});

const suggest = latest("search", (r) => {
  const dl = $("pp-list");
  dl.innerHTML = "";
  for (const n of r.names) {
    const o = document.createElement("option");
    o.value = n;
    dl.appendChild(o);
  }
});

const KP = { seed: 0, data: null };
const walksOf = (v) => Math.round(10 ** (1 + (v / 100) * 4));
const computeKp = latest("karate_ppr", (r) => {
  KP.data = r;
  $("kp-mc").textContent = fixed(r.mc_error, 4);
  $("kp-push").textContent = fixed(r.push_error, 4);
  $("kp-cluster").textContent = `${r.cluster.length} members`;
  $("kp-note").textContent =
    `The walks took ${thousands(r.steps)} steps in all; push touched ${thousands(r.push_work)} edge ends. ` +
    `The ringed members are the local cluster from push, with conductance ${fixed(r.phi, 3)}.`;
  drawKppr();
  drawKpBars();
});

function kpArgs() {
  return { seed: KP.seed, walks: walksOf(+$("kp-walks").value), rng_seed: Math.floor(Math.random() * 1e6) };
}

function drawKppr() {
  const c = $("kppr");
  const { ctx, width, height } = fitCanvas(c);
  drawPlate(ctx, width, height);
  if (!PL.karatePos) return;
  const m = 22;
  const s = Math.min(width, height) - 2 * m;
  const ox = (width - s) / 2, oy = (height - s) / 2;
  const P = PL.karatePos.map(([x, y]) => [ox + x * s, oy + y * s]);
  const z = Math.max(0.5, Math.min(1, s / 400));
  const e = PL.karateEdges;
  ctx.strokeStyle = T.line;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let k = 0; k < e.length; k += 2) {
    ctx.moveTo(...P[e[k]]);
    ctx.lineTo(...P[e[k + 1]]);
  }
  ctx.stroke();
  const r = KP.data;
  const inCluster = new Set(r ? r.cluster : []);
  // The seed always has by far the highest score; scale the others by the largest of the rest.
  const max = r ? Math.max(...r.exact.filter((_, i) => i !== KP.seed)) : 1;
  for (let i = 0; i < P.length; i++) {
    const v = r ? Math.min(1, r.exact[i] / max) : 0;
    ctx.beginPath();
    ctx.arc(...P[i], z * (5 + 9 * Math.sqrt(v)), 0, 2 * Math.PI);
    ctx.fillStyle = rgb(mix(hexToRgb(T.edge), hexToRgb(T.sand), 0.15 + 0.85 * Math.sqrt(v)));
    ctx.fill();
    if (inCluster.has(i)) {
      ctx.beginPath();
      ctx.arc(...P[i], 16 * z, 0, 2 * Math.PI);
      ctx.strokeStyle = rgba(T.pos, 0.9);
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
    if (i === KP.seed) {
      ctx.fillStyle = T.plate;
      ctx.font = MONO(9);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(i + 1), ...P[i]);
    }
  }
}

function drawKpBars() {
  const r = KP.data;
  if (!r) return;
  const order = r.exact.map((v, i) => [v, i]).filter(([, i]) => i !== KP.seed).sort((a, b) => b[0] - a[0]).map(([, i]) => i);
  const top = Math.max(...order.map((i) => Math.max(r.exact[i], r.mc[i]))) * 1.1;
  const { ctx, X, Y } = frame($("kp-bars"), { x: [-0.5, order.length - 0.5], y: [0, top], xLabel: "the other 33 members, by exact score", yLabel: "score", xFmt: () => "", yFmt: (v) => v.toFixed(2), pad: { b: 30 } });
  ctx.restore();
  $("kp-bars")._clipped = false;
  const w = Math.max(2, (X(1) - X(0)) * 0.7);
  order.forEach((i, j) => {
    ctx.fillStyle = rgba(T.ink, 0.22);
    ctx.fillRect(X(j) - w / 2, Y(r.exact[i]), w, Y(0) - Y(r.exact[i]));
    ctx.fillStyle = T.red;
    ctx.beginPath();
    ctx.arc(X(j), Y(r.mc[i]), 2.4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = T.teal;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(X(j) - w / 2, Y(r.push[i]));
    ctx.lineTo(X(j) + w / 2, Y(r.push[i]));
    ctx.stroke();
  });
  legend(ctx, [["exact (bar)", rgba(T.ink, 0.4)], ["Monte Carlo", T.red], ["push", T.teal]], X(order.length * 0.6), 14);
}

function setupPpr() {
  $("pp-form").addEventListener("submit", (e) => {
    e.preventDefault();
    computeNb({ article: $("pp-q").value.trim() });
  });
  $("pp-q").addEventListener("input", debounce(() => suggest({ query: $("pp-q").value }), 150));
  $("kp-walks").addEventListener("input", () => {
    $("kp-walks-v").textContent = thousands(walksOf(+$("kp-walks").value));
    computeKp(kpArgs());
  });
  $("kppr").addEventListener("click", (e) => {
    if (!PL.karatePos) return;
    const b = $("kppr").getBoundingClientRect();
    const m = 22;
    const s = Math.min(b.width, b.height) - 2 * m;
    const ox = (b.width - s) / 2, oy = (b.height - s) / 2;
    let best = -1, bd = 18;
    PL.karatePos.forEach(([x, y], i) => {
      const dd = Math.hypot(ox + x * s - (e.clientX - b.left), oy + y * s - (e.clientY - b.top));
      if (dd < bd) {
        bd = dd;
        best = i;
      }
    });
    if (best >= 0) {
      KP.seed = best;
      computeKp(kpArgs());
    }
  });
}

// ---------------------------------------------------------------------------------------------- start

function redrawAll() {
  T = theme();
  drawPlateGraph();
  drawPrChart();
  drawLanczos();
  drawBlogs();
  drawCheeger();
  drawChLine();
  drawChScatter();
  drawKppr();
  drawKpBars();
}

async function main() {
  setupPlate();
  setupPpr();
  $("kp-walks-v").textContent = thousands(walksOf(+$("kp-walks").value));
  fillPrTable();
  fillLzTable();
  fillClTable();
  drawChScatter();
  $("pr-alpha").addEventListener("input", () => {
    $("pr-alpha-v").textContent = (+$("pr-alpha").value / 100).toFixed(2);
    computePr(prArgs());
  });
  document.querySelectorAll('input[name="dangle"]').forEach((el) => el.addEventListener("change", () => computePr(prArgs())));
  $("lz-play").addEventListener("click", playLanczos);
  $("cl-tau").addEventListener("input", () => {
    const tau = tauOf(+$("cl-tau").value);
    $("cl-tau-v").textContent = tau === 0 ? "0" : formatNumber(tau, 2);
    computeBlogs({ tau });
  });
  document.querySelectorAll(".tabs button").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
      CL.net = b.dataset.net;
      fillClTable();
    }),
  );
  let chSeed = 1;
  $("ch-new").addEventListener("click", () => computeCh({ kind: $("ch-kind").value, n: 14, seed: ++chSeed }));
  $("ch-kind").addEventListener("change", () => computeCh({ kind: $("ch-kind").value, n: 14, seed: ++chSeed }));
  try {
    await ready;
  } catch {
    return;
  }
  requestPlate();
  computePr(prArgs());
  computeBlogs({ tau: 0 });
  computeCh({ kind: "er", n: 14, seed: 1 });
  computeKp(kpArgs());
  computeNb({ article: "Jazz" });
  LZ.data = await runtime.call("lanczos", { name: "email", steps: 80 });
  LZ.s = LZ.data.history.length;
  drawLanczos();
}

main();
onThemeChange(redrawAll);
new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
window.addEventListener("resize", debounce(redrawAll, 150));
