import { PyPool, PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, hexToRgb, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = ["fem/__init__.py", "fem/delaunay.py", "fem/mesh.py", "fem/geometry.py", "fem/sparse.py", "fem/poisson.py",
  "fem/elasticity.py", "fem/adaptive.py", "web/__init__.py", "web/bridge.py"].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
// Other fillets and the convergence study run on workers of their own, so dragging stays responsive.
const pool = new PyPool({ files, entry: "web.bridge", primary: runtime, size: Math.min(3, PyPool.defaultSize()), sharePrimary: false });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in your browser. Every mesh and solution below comes from the code in this project.");

const reduced = prefersReducedMotion();
const fmt = (x, d = 3) => formatNumber(x, d);
const SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻" };
const sci = (x, d = 2) => {
  if (x === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)));
  return `${(x / 10 ** e).toFixed(d - 1)} × 10${String(e).replace(/[-0-9]/g, (c) => SUP[c])}`;
};
const int = (n) => Math.round(n).toLocaleString("en-US");
const tally = (el, rows) => {
  el.innerHTML = rows.map(([k, v, bad]) => `<div><dt>${k}</dt><dd${bad ? ' class="bad"' : ""}>${v}</dd></div>`).join("");
};
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const theme = () => ({
  paper: cssColor("--paper"), card: cssColor("--card"), ink: cssColor("--ink"), soft: cssColor("--ink-soft"),
  faint: cssColor("--ink-faint"), rule: cssColor("--rule"), ruleStrong: cssColor("--rule-strong"), tint: cssColor("--tint"),
  tintSoft: cssColor("--tint-soft"), sodium: cssColor("--sodium"), good: cssColor("--good"), bad: cssColor("--bad"),
  lo: cssColor("--field-lo"), mid: cssColor("--field-mid"), hi: cssColor("--field-hi"),
});
const saved = fetch("../data/results.json").then((r) => r.json());

/* ---------------------------------------------------------------------------
 * The title: letters start compressed and relax to full width, like a strain released.
 * ------------------------------------------------------------------------- */

(function title() {
  const h1 = $("title");
  const text = h1.textContent;
  h1.innerHTML = text
    .split(" ")
    .map((w) => `<span class="word">${[...w].map((c) => `<span class="letter" aria-hidden="true">${c}</span>`).join("")}</span>`)
    .join(" ");
  if (reduced) return;
  const letters = h1.querySelectorAll(".letter");
  letters.forEach((el) => (el.style.fontVariationSettings = '"wdth" 50'));
  requestAnimationFrame(() =>
    requestAnimationFrame(() =>
      letters.forEach((el, i) => {
        el.style.transitionDelay = `${i * 35}ms`;
        el.style.fontVariationSettings = '"wdth" 150';
      }),
    ),
  );
})();

/* ---------------------------------------------------------------------------
 * Rasterising a P1 field: every pixel inside a triangle gets the colour of the linearly interpolated value.
 * ------------------------------------------------------------------------- */

/**
 * @param img ImageData to paint into
 * @param P   node positions in device pixels, flat [x0, y0, x1, y1, …]
 * @param T   elements, flat [a, b, c, …]
 * @param V   a value per node, already mapped to a LUT index range [0, lut.length/3)
 * @param lut Uint8ClampedArray of rgb triples
 */
function rasterize(img, P, T, V, lut) {
  const { width: W, height: H, data } = img;
  const n = lut.length / 3 - 1;
  for (let t = 0; t < T.length; t += 3) {
    const a = T[t], b = T[t + 1], c = T[t + 2];
    const ax = P[2 * a], ay = P[2 * a + 1], bx = P[2 * b], by = P[2 * b + 1], cx = P[2 * c], cy = P[2 * c + 1];
    const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    if (area === 0) continue;
    const inv = 1 / area;
    const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(W - 1, Math.ceil(Math.max(ax, bx, cx)));
    const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), y1 = Math.min(H - 1, Math.ceil(Math.max(ay, by, cy)));
    const va = V[a], vb = V[b], vc = V[c];
    for (let y = y0; y <= y1; y++) {
      const py = y + 0.5;
      for (let x = x0; x <= x1; x++) {
        const px = x + 0.5;
        const w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) * inv;
        const w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) * inv;
        const w2 = 1 - w0 - w1;
        if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
        let k = Math.round(w0 * va + w1 * vb + w2 * vc);
        k = k < 0 ? 0 : k > n ? n : k;
        const o = 4 * (y * W + x);
        data[o] = lut[3 * k];
        data[o + 1] = lut[3 * k + 1];
        data[o + 2] = lut[3 * k + 2];
        data[o + 3] = 255;
      }
    }
  }
}

/** Index of the triangle containing (x, y), and its barycentric weights; positions flat like rasterize. */
function locate(P, T, x, y) {
  for (let t = 0; t < T.length; t += 3) {
    const a = T[t], b = T[t + 1], c = T[t + 2];
    const ax = P[2 * a], ay = P[2 * a + 1], bx = P[2 * b], by = P[2 * b + 1], cx = P[2 * c], cy = P[2 * c + 1];
    const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    const w0 = ((bx - x) * (cy - y) - (by - y) * (cx - x)) / area;
    const w1 = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) / area;
    const w2 = 1 - w0 - w1;
    if (w0 >= -1e-9 && w1 >= -1e-9 && w2 >= -1e-9) return { tri: [a, b, c], w: [w0, w1, w2] };
  }
  return null;
}

/* ---------------------------------------------------------------------------
 * Interference colours. Between crossed circular polarisers (a dark field) a retardation δ lets through a
 * fraction sin²(πδ/λ) of each wavelength λ. Summing that over the spectrum against the CIE 1931 colour
 * matching functions gives the Michel-Lévy sequence: black, grey, white, yellow, red, violet, blue, green…
 * ------------------------------------------------------------------------- */

const LAMBDA_REF = 570; // nm; the fringe constant is quoted for white light, centred near here
const MAX_ORDER = 14;
const LUT_SIZE = 2400;

function cieXYZ(l) {
  const g = (x, mu, s1, s2) => Math.exp(-0.5 * ((x - mu) / (x < mu ? s1 : s2)) ** 2);
  // Wyman, Sloan and Shirley (2013), multi-lobe fit to the CIE 1931 2° observer.
  return [
    1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2),
    0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1),
    1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8),
  ];
}

const toLinearRGB = ([X, Y, Z]) => [
  3.2406 * X - 1.5372 * Y - 0.4986 * Z,
  -0.9689 * X + 1.8758 * Y + 0.0415 * Z,
  0.0557 * X - 0.204 * Y + 1.057 * Z,
];
const gamma = (v) => (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);

function buildLuts() {
  const lambdas = [];
  for (let l = 380; l <= 730; l += 4) lambdas.push(l);
  const cmf = lambdas.map(cieXYZ);
  const white = toLinearRGB(cmf.reduce((s, c) => [s[0] + c[0], s[1] + c[1], s[2] + c[2]], [0, 0, 0]));
  const white8 = new Uint8ClampedArray(3 * LUT_SIZE);
  const sodium8 = new Uint8ClampedArray(3 * LUT_SIZE);
  const na = [255, 196, 64];
  for (let k = 0; k < LUT_SIZE; k++) {
    const delta = (k / (LUT_SIZE - 1)) * MAX_ORDER * LAMBDA_REF;
    const xyz = [0, 0, 0];
    lambdas.forEach((l, i) => {
      const s = Math.sin((Math.PI * delta) / l) ** 2;
      xyz[0] += cmf[i][0] * s;
      xyz[1] += cmf[i][1] * s;
      xyz[2] += cmf[i][2] * s;
    });
    // White-balance against the unfiltered lamp, then brighten: a light box is bright.
    const rgb = toLinearRGB(xyz).map((v, i) => Math.max(0, (1.1 * v) / white[i]));
    const m = Math.max(1, ...rgb);
    rgb.forEach((v, i) => (white8[3 * k + i] = 255 * gamma(v / m)));
    const s = Math.sin((Math.PI * delta) / 589) ** 2;
    na.forEach((v, i) => (sodium8[3 * k + i] = v * gamma(s) ** 1.0));
  }
  return { white: white8, sodium: sodium8 };
}
const LUTS = buildLuts();

/* ---------------------------------------------------------------------------
 * The bracket.
 * ------------------------------------------------------------------------- */

const box = $("box");
const BOX = [-8, 128, -8, 128]; // world window in mm
const TIP = [120, 108];
const MAX_LOAD = 60;
const bracketCache = new Map();
const hero = { data: null, load: [0, -20], drag: false, probe: null, fillet: 8 };

function getBracket(fillet, onPool) {
  if (!bracketCache.has(fillet)) {
    const p = (onPool ? pool : runtime).call("bracket", { fillet });
    bracketCache.set(fillet, p);
    p.catch(() => bracketCache.delete(fillet));
  }
  return bracketCache.get(fillet);
}

function boxGeometry() {
  const { width } = box.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const W = Math.max(1, Math.round(width * ratio));
  return { W, H: W, ratio, scale: W / (BOX[1] - BOX[0]) };
}

const toBox = (g, x, y) => [(x - BOX[0]) * g.scale, (BOX[3] - y) * g.scale];
const fromBox = (g, px, py) => [px / g.scale + BOX[0], BOX[3] - py / g.scale];

/** Combine the two unit-load solutions: stress and displacement are linear in the load. */
function combine(d, [fx, fy]) {
  const n = d.nodes.length;
  const s = new Float64Array(3 * n);
  const u = new Float64Array(2 * n);
  const [sx, sy] = d.stress;
  const [ux, uy] = d.u;
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) s[3 * i + c] = fx * sx[i][c] + fy * sy[i][c];
    u[2 * i] = fx * ux[i][0] + fy * uy[i][0];
    u[2 * i + 1] = fx * ux[i][1] + fy * uy[i][1];
  }
  return { s, u };
}

const principalDiff = (sx, sy, txy) => 2 * Math.hypot((sx - sy) / 2, txy);

function drawBox() {
  const d = hero.data;
  const g = boxGeometry();
  if (box.width !== g.W || box.height !== g.H) {
    box.width = g.W;
    box.height = g.H;
  }
  const ctx = box.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, g.W, g.H);
  if (!d) return;
  const { s, u } = combine(d, hero.load);
  const bend = $("show-bend").checked ? 20 : 0;
  const n = d.nodes.length;
  const P = new Float64Array(2 * n);
  const V = new Float64Array(n);
  const k = (LUT_SIZE - 1) / MAX_ORDER;
  let peak = 0, peakAt = 0;
  for (let i = 0; i < n; i++) {
    const [px, py] = toBox(g, d.nodes[i][0] + bend * u[2 * i], d.nodes[i][1] + bend * u[2 * i + 1]);
    P[2 * i] = px;
    P[2 * i + 1] = py;
    const ds = principalDiff(s[3 * i], s[3 * i + 1], s[3 * i + 2]);
    if (ds > peak) {
      peak = ds;
      peakAt = i;
    }
    V[i] = ((d.thickness * ds) / d.fringe_constant) * k;
  }
  const T = d.flat || (d.flat = Int32Array.from(d.elems.flat()));
  const img = ctx.createImageData(g.W, g.H);
  rasterize(img, P, T, V, radio("light") === "sodium" ? LUTS.sodium : LUTS.white);
  ctx.putImageData(img, 0, 0);
  hero.P = P;
  hero.combined = { s, u };

  if ($("show-mesh").checked) {
    ctx.strokeStyle = "rgba(255,255,255,0.28)";
    ctx.lineWidth = Math.max(0.5, g.ratio * 0.4);
    ctx.beginPath();
    for (let t = 0; t < T.length; t += 3) {
      const a = T[t], b = T[t + 1], c = T[t + 2];
      ctx.moveTo(P[2 * a], P[2 * a + 1]);
      ctx.lineTo(P[2 * b], P[2 * b + 1]);
      ctx.lineTo(P[2 * c], P[2 * c + 1]);
      ctx.closePath();
    }
    ctx.stroke();
  }
  // The outline, faintly, as the edge of the plastic catches the light.
  ctx.strokeStyle = "rgba(255,255,255,0.35)";
  ctx.lineWidth = g.ratio;
  ctx.beginPath();
  for (const [a, b] of d.boundary) {
    ctx.moveTo(P[2 * a], P[2 * a + 1]);
    ctx.lineTo(P[2 * b], P[2 * b + 1]);
  }
  ctx.stroke();
  // Bolts.
  ctx.fillStyle = "#2b2930";
  for (const [cx, cy, r] of d.holes) {
    const [px, py] = toBox(g, cx, cy);
    ctx.beginPath();
    ctx.arc(px, py, (r - 0.6) * g.scale, 0, 2 * Math.PI);
    ctx.fill();
  }
  // The load.
  const [fx, fy] = hero.load;
  const mag = Math.hypot(fx, fy);
  let tip = [TIP[0], TIP[1]];
  if (bend) {
    // Follow the tip's displaced midpoint.
    let best = 0, bd = Infinity;
    for (let i = 0; i < n; i++) {
      const dd = Math.hypot(d.nodes[i][0] - TIP[0], d.nodes[i][1] - TIP[1]);
      if (dd < bd) { bd = dd; best = i; }
    }
    tip = [TIP[0] + bend * u[2 * best], TIP[1] + bend * u[2 * best + 1]];
  }
  if (mag > 0.05) {
    const len = 14 + (mag / MAX_LOAD) * 40; // mm on screen
    const dir = [fx / mag, fy / mag];
    // Drawn from the tip outwards along the force, so it stays on the black field below and beside the arm.
    const sodium = radio("light") === "sodium";
    ctx.strokeStyle = ctx.fillStyle = sodium ? "#ffd27a" : "#f4f1fb";
    ctx.lineWidth = 2.5 * g.ratio;
    const [ax, ay] = toBox(g, tip[0] + 2.5 * dir[0], tip[1] + 2.5 * dir[1]);
    const [bx, by] = toBox(g, tip[0] + len * dir[0], tip[1] + len * dir[1]);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
    const ang = Math.atan2(by - ay, bx - ax);
    const hs = 11 * g.ratio;
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(bx - hs * Math.cos(ang - 0.4), by - hs * Math.sin(ang - 0.4));
    ctx.lineTo(bx - hs * Math.cos(ang + 0.4), by - hs * Math.sin(ang + 0.4));
    ctx.closePath();
    ctx.fill();
    ctx.font = `600 ${13 * g.ratio}px "Hanken Grotesk", sans-serif`;
    ctx.textAlign = dir[0] > -0.3 ? "right" : "left";
    ctx.fillText(`${mag.toFixed(1)} N`, bx + (dir[0] > -0.3 ? -12 : 12) * g.ratio, by + (dir[1] > 0 ? 18 : -10) * g.ratio);
    ctx.textAlign = "start";
  }

  // Readouts.
  let tipDefl = 0;
  for (let i = 0; i < n; i++) {
    if (Math.abs(d.nodes[i][0] - 120) < 1e-6) tipDefl = Math.max(tipDefl, Math.hypot(u[2 * i], u[2 * i + 1]));
  }
  const fringes = (d.thickness * peak) / d.fringe_constant;
  const [px, py] = d.nodes[peakAt];
  const where = Math.hypot(px - 12, py - 22) < 7 || Math.hypot(px - 12, py - 70) < 7 ? "at a bolt hole" : "at the inner corner";
  tally($("hero-tally"), [
    ["Load", `${mag.toFixed(1)} N <small>${String(Math.round((Math.atan2(fy, fx) * 180) / Math.PI)).replace("-", "−")}°</small>`],
    ["Peak σ₁ − σ₂", `${peak.toFixed(2)} MPa <small>${where}</small>`],
    ["Peak fringe order", fringes.toFixed(1)],
    ["Tip moves", `${tipDefl.toFixed(3)} mm`],
    ["Unknowns", int(d.dofs)],
    ["CG steps per load", `${d.cg[0]}, ${d.cg[1]}`],
  ]);
  if (hero.probe) drawProbe();
}

function drawProbe() {
  const out = $("probe");
  const d = hero.data;
  if (!hero.probe || !d || !hero.P || hero.drag) {
    out.hidden = true;
    return;
  }
  const g = boxGeometry();
  const [cx, cy] = hero.probe;
  const hit = locate(hero.P, d.flat, cx * g.ratio, cy * g.ratio);
  if (!hit) {
    out.hidden = true;
    return;
  }
  const { s } = hero.combined;
  const comp = [0, 1, 2].map((c) => hit.tri.reduce((acc, v, j) => acc + hit.w[j] * s[3 * v + c], 0));
  const ds = principalDiff(...comp);
  const vm = Math.sqrt(comp[0] ** 2 - comp[0] * comp[1] + comp[1] ** 2 + 3 * comp[2] ** 2);
  out.innerHTML = `σ₁ − σ₂ ${ds.toFixed(2)} MPa<br>fringe order ${((d.thickness * ds) / d.fringe_constant).toFixed(2)}<br>von Mises ${vm.toFixed(2)} MPa`;
  out.hidden = false;
  const { width } = box.getBoundingClientRect();
  out.style.left = `${Math.min(cx + 14, width - 170)}px`;
  out.style.top = `${Math.max(cy - 64, 6)}px`;
}

function setLoadFromPointer(e) {
  const rect = box.getBoundingClientRect();
  const g = boxGeometry();
  const [wx, wy] = fromBox(g, (e.clientX - rect.left) * g.ratio, (e.clientY - rect.top) * g.ratio);
  // The load points from the tip towards the pointer, growing with distance (0.6 N per mm).
  let fx = (wx - TIP[0]) * 0.6, fy = (wy - TIP[1]) * 0.6;
  const mag = Math.hypot(fx, fy);
  if (mag > MAX_LOAD) {
    fx *= MAX_LOAD / mag;
    fy *= MAX_LOAD / mag;
  }
  hero.load = [fx, fy];
  scheduleBox();
}

let boxFrame = 0;
function scheduleBox() {
  if (boxFrame) return;
  boxFrame = requestAnimationFrame(() => {
    boxFrame = 0;
    drawBox();
  });
}

box.addEventListener("pointerdown", (e) => {
  if (!hero.data) return;
  hero.drag = true;
  box.setPointerCapture(e.pointerId);
  $("probe").hidden = true;
  setLoadFromPointer(e);
});
box.addEventListener("pointermove", (e) => {
  if (hero.drag) return setLoadFromPointer(e);
  const rect = box.getBoundingClientRect();
  hero.probe = [e.clientX - rect.left, e.clientY - rect.top];
  drawProbe();
});
box.addEventListener("pointerup", () => (hero.drag = false));
box.addEventListener("pointercancel", () => (hero.drag = false));
box.addEventListener("pointerleave", () => {
  hero.probe = null;
  $("probe").hidden = true;
});
box.addEventListener("keydown", (e) => {
  const step = e.shiftKey ? 5 : 1;
  const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
  if (!d) return;
  e.preventDefault();
  let [fx, fy] = [hero.load[0] + d[0], hero.load[1] + d[1]];
  const mag = Math.hypot(fx, fy);
  if (mag > MAX_LOAD) [fx, fy] = [(fx * MAX_LOAD) / mag, (fy * MAX_LOAD) / mag];
  hero.load = [fx, fy];
  scheduleBox();
});

async function showFillet(fillet) {
  hero.fillet = fillet;
  const status = $("box-status");
  const cached = bracketCache.has(fillet);
  status.textContent = cached ? "" : fillet === 0 ? "Meshing and solving the sharp-cornered bracket…" : `Meshing and solving with a ${fillet} mm fillet…`;
  status.hidden = false;
  try {
    const d = await getBracket(fillet, fillet !== 8);
    if (hero.fillet !== fillet) return;
    hero.data = d;
    status.hidden = true;
    drawBox();
    $("hero-note").textContent =
      `Meshed, graded towards the stress concentrations in 9 rounds of refinement, and solved twice (once for each direction of load) in ${(d.ms / 1000).toFixed(1)} s. Moving the load doesn't solve again: stress is linear in the load, so any load is a weighted sum of the two solutions.`;
  } catch (err) {
    status.textContent = `The solve failed: ${err.message}`;
  }
}

document.querySelectorAll('input[name="fillet"]').forEach((el) => el.addEventListener("change", () => showFillet(Number(radio("fillet")))));
document.querySelectorAll('input[name="light"]').forEach((el) => el.addEventListener("change", drawBox));
$("show-mesh").addEventListener("change", drawBox);
$("show-bend").addEventListener("change", drawBox);

showFillet(8);
runtime.ready.then(() => {
  // Warm the other fillets on the pool while the reader looks at this one.
  [16, 4, 0].forEach((f) => getBracket(f, true));
});

/* ---------------------------------------------------------------------------
 * One triangle.
 * ------------------------------------------------------------------------- */

const triCanvas = $("tri");
const TRI_BOX = [-0.25, 1.25, -0.25, 1.25];
const tri = { pts: [[0.1, 0.12], [0.95, 0.3], [0.32, 0.92]], drag: -1, result: null, busy: false, again: false };

function triGeom() {
  const { ctx, width, height } = fitCanvas(triCanvas);
  const s = Math.min(width, height) / (TRI_BOX[1] - TRI_BOX[0]);
  return { ctx, width, height, s, to: (x, y) => [(x - TRI_BOX[0]) * s, (TRI_BOX[3] - y) * s], from: (px, py) => [px / s + TRI_BOX[0], TRI_BOX[3] - py / s] };
}

function drawTri() {
  const c = theme();
  const g = triGeom();
  const { ctx } = g;
  ctx.clearRect(0, 0, g.width, g.height);
  // Light grid, every 0.25.
  ctx.strokeStyle = c.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let v = -0.25; v <= 1.25001; v += 0.25) {
    const [x] = g.to(v, 0);
    const [, y] = g.to(0, v);
    ctx.moveTo(x, 0);
    ctx.lineTo(x, g.height);
    ctx.moveTo(0, y);
    ctx.lineTo(g.width, y);
  }
  ctx.stroke();
  const P = tri.pts.map(([x, y]) => g.to(x, y));
  const r = tri.result;
  const flipped = r && r.area < 0;
  ctx.fillStyle = flipped ? `${c.bad}22` : `${c.tint}1f`;
  ctx.strokeStyle = flipped ? c.bad : c.ink;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(...P[0]);
  ctx.lineTo(...P[1]);
  ctx.lineTo(...P[2]);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  // Gradients of the barycentric coordinates, from the foot of each altitude towards its vertex.
  if (r) {
    ctx.strokeStyle = ctx.fillStyle = c.tint;
    ctx.lineWidth = 2;
    for (let i = 0; i < 3; i++) {
      const a = tri.pts[(i + 1) % 3], b = tri.pts[(i + 2) % 3];
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const gr = r.grads[i];
      const L = Math.hypot(gr[0], gr[1]);
      const len = Math.min(0.28, 0.12 * L); // drawn length grows with |∇λ| = 1 / height
      const end = [mid[0] + (gr[0] / L) * len, mid[1] + (gr[1] / L) * len];
      const [x0, y0] = g.to(...mid);
      const [x1, y1] = g.to(...end);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
      const ang = Math.atan2(y1 - y0, x1 - x0);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - 9 * Math.cos(ang - 0.45), y1 - 9 * Math.sin(ang - 0.45));
      ctx.lineTo(x1 - 9 * Math.cos(ang + 0.45), y1 - 9 * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
      ctx.font = 'italic 600 14px "Hanken Grotesk", sans-serif';
      ctx.fillText(`∇λ${"₀₁₂"[i]}`, x1 + 6, y1 - 6);
    }
  }
  P.forEach(([x, y], i) => {
    ctx.fillStyle = tri.drag === i ? c.tint : c.ink;
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = c.card;
    ctx.font = '700 11px "Hanken Grotesk", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(i), x, y + 0.5);
    ctx.textAlign = "start";
    ctx.textBaseline = "alphabetic";
  });
}

function matrixHtml(K) {
  return K.map((row, i) => `<tr>${row.map((v, j) => `<td${i === j ? ' class="diag"' : ""}>${fmt(v, 3)}</td>`).join("")}</tr>`).join("");
}

async function updateTri() {
  if (tri.busy) {
    tri.again = true;
    return;
  }
  tri.busy = true;
  try {
    const r = await runtime.call("triangle", { pts: tri.pts });
    tri.result = r;
    $("tri-K").innerHTML = matrixHtml(r.K);
    const cot = -0.5 / Math.tan((r.angles[2] * Math.PI) / 180);
    $("tri-facts").innerHTML =
      `Area ${fmt(Math.abs(r.area), 3)}. Angles ${r.angles.map((a) => a.toFixed(0) + "°").join(", ")}. ` +
      `Each row sums to zero because a constant has no gradient. Off the diagonal, K<sub>01</sub> = −½ cot(angle at corner 2) = ${fmt(cot, 3)}: ` +
      `it turns positive only when that angle is obtuse, which is why meshers avoid obtuse angles.`;
    const pit = $("tri-pitfall");
    pit.classList.toggle("flipped", r.area < 0);
    $("tri-pitfall-text").innerHTML =
      r.area < 0
        ? `The corners now go round clockwise, so the signed area is ${fmt(r.area, 3)}. Code that uses it instead of |area| builds the matrix below: every entry has the wrong sign. One such triangle makes the global matrix indefinite, and conjugate gradients can no longer be trusted to converge.`
        : `The corners go round counter-clockwise, so the signed area is positive and forgetting the absolute value changes nothing. That's why the bug hides until one triangle in a mesh is listed the other way round. Drag a corner across the opposite edge to see it.`;
    $("tri-signed").innerHTML = matrixHtml(r.signed);
    $("tri-signed").hidden = r.area >= 0;
    drawTri();
  } finally {
    tri.busy = false;
    if (tri.again) {
      tri.again = false;
      updateTri();
    }
  }
}

function triPointer(e) {
  const rect = triCanvas.getBoundingClientRect();
  return triGeom().from(e.clientX - rect.left, e.clientY - rect.top);
}

triCanvas.addEventListener("pointerdown", (e) => {
  const [x, y] = triPointer(e);
  const g = triGeom();
  let best = -1, bd = 22 / g.s;
  tri.pts.forEach((p, i) => {
    const d = Math.hypot(p[0] - x, p[1] - y);
    if (d < bd) { bd = d; best = i; }
  });
  if (best < 0) return;
  tri.drag = best;
  triCanvas.setPointerCapture(e.pointerId);
  triCanvas.style.cursor = "grabbing";
  drawTri();
});
triCanvas.addEventListener("pointermove", (e) => {
  if (tri.drag < 0) return;
  const [x, y] = triPointer(e);
  tri.pts[tri.drag] = [Math.min(1.2, Math.max(-0.2, x)), Math.min(1.2, Math.max(-0.2, y))];
  drawTri();
  updateTri();
});
const endTri = () => {
  tri.drag = -1;
  triCanvas.style.cursor = "";
  drawTri();
};
triCanvas.addEventListener("pointerup", endTri);
triCanvas.addEventListener("pointercancel", endTri);
let triFocus = 0;
triCanvas.addEventListener("keydown", (e) => {
  if (e.key === "Tab") return;
  if (["0", "1", "2"].includes(e.key)) {
    triFocus = Number(e.key);
    return;
  }
  const d = { ArrowLeft: [-0.02, 0], ArrowRight: [0.02, 0], ArrowUp: [0, 0.02], ArrowDown: [0, -0.02] }[e.key];
  if (!d) return;
  e.preventDefault();
  const p = tri.pts[triFocus];
  tri.pts[triFocus] = [p[0] + d[0], p[1] + d[1]];
  drawTri();
  updateTri();
});
triCanvas.setAttribute("aria-keyshortcuts", "0 1 2 ArrowLeft ArrowRight ArrowUp ArrowDown");
drawTri();
updateTri();

/* ---------------------------------------------------------------------------
 * Drawing board.
 * ------------------------------------------------------------------------- */

const drawCanvas = $("draw");
const board = { outer: [], holes: [], closed: false, result: null, hover: null, busy: false, pending: false };

function circlePts(cx, cy, r, n, phase = 0) {
  return Array.from({ length: n }, (_, i) => [cx + r * Math.cos(phase + (2 * Math.PI * i) / n), cy + r * Math.sin(phase + (2 * Math.PI * i) / n)]);
}

const PRESETS = {
  square: () => ({ outer: [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], holes: [] }),
  lshape: () => ({ outer: [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.1, 0.9], [0.1, 0.1], [0.5, 0.1]], holes: [] }),
  star: () => ({
    outer: Array.from({ length: 10 }, (_, i) => {
      const r = i % 2 ? 0.19 : 0.42;
      const a = Math.PI / 2 + (i * Math.PI) / 5;
      return [0.5 + r * Math.cos(a), 0.5 + r * Math.sin(a)];
    }),
    holes: [],
  }),
  washer: () => ({ outer: circlePts(0.5, 0.5, 0.42, 40), holes: [circlePts(0.5, 0.5, 0.17, 20)] }),
};

function boardGeom() {
  const { ctx, width, height } = fitCanvas(drawCanvas);
  const s = Math.min(width, height);
  return { ctx, width, height, s, to: (x, y) => [x * s, (1 - y) * s], from: (px, py) => [px / s, 1 - py / s] };
}

function lerpColor(a, b, t) {
  return a.map((v, i) => v + (b[i] - v) * t);
}

function fieldLut(c) {
  const lo = hexToRgb(c.lo), mid = hexToRgb(c.mid), hi = hexToRgb(c.hi);
  const lut = new Uint8ClampedArray(3 * 256);
  for (let k = 0; k < 256; k++) {
    const t = k / 255;
    const col = t < 0.5 ? lerpColor(lo, mid, t / 0.5) : lerpColor(mid, hi, (t - 0.5) / 0.5);
    lut.set(col, 3 * k);
  }
  return lut;
}

function drawBoard() {
  const c = theme();
  const g = boardGeom();
  const { ctx } = g;
  ctx.clearRect(0, 0, g.width, g.height);
  const r = board.result;
  if (r && !r.error) {
    const ratio = window.devicePixelRatio || 1;
    const W = Math.round(g.width * ratio), H = Math.round(g.height * ratio);
    const img = ctx.createImageData(W, H);
    const n = r.nodes.length;
    const P = new Float64Array(2 * n);
    const V = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const [x, y] = g.to(...r.nodes[i]);
      P[2 * i] = x * ratio;
      P[2 * i + 1] = y * ratio;
      V[i] = (r.u[i] / r.max) * 255;
    }
    const T = r.flat || (r.flat = Int32Array.from(r.elems.flat()));
    rasterize(img, P, T, V, fieldLut(c));
    // putImageData ignores the transform, so draw through an offscreen canvas.
    const off = new OffscreenCanvas(W, H);
    off.getContext("2d").putImageData(img, 0, 0);
    ctx.drawImage(off, 0, 0, g.width, g.height);
    // Contours at tenths of the peak, by marching triangles.
    ctx.strokeStyle = c.ink;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let lvl = 1; lvl < 10; lvl++) {
      const v = (lvl / 10) * r.max;
      for (let t = 0; t < T.length; t += 3) {
        const ids = [T[t], T[t + 1], T[t + 2]];
        const pts = [];
        for (let e = 0; e < 3; e++) {
          const a = ids[e], b = ids[(e + 1) % 3];
          const ua = r.u[a], ub = r.u[b];
          if ((ua - v) * (ub - v) < 0) {
            const s = (v - ua) / (ub - ua);
            pts.push([(P[2 * a] + s * (P[2 * b] - P[2 * a])) / ratio, (P[2 * a + 1] + s * (P[2 * b + 1] - P[2 * a + 1])) / ratio]);
          }
        }
        if (pts.length === 2) {
          ctx.moveTo(...pts[0]);
          ctx.lineTo(...pts[1]);
        }
      }
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
    if ($("draw-mesh").checked) {
      ctx.strokeStyle = c.ink;
      ctx.globalAlpha = 0.3;
      ctx.lineWidth = 0.6;
      ctx.beginPath();
      for (let t = 0; t < T.length; t += 3) {
        const a = T[t], b = T[t + 1], cc = T[t + 2];
        ctx.moveTo(P[2 * a] / ratio, P[2 * a + 1] / ratio);
        ctx.lineTo(P[2 * b] / ratio, P[2 * b + 1] / ratio);
        ctx.lineTo(P[2 * cc] / ratio, P[2 * cc + 1] / ratio);
        ctx.closePath();
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }
  // The outline being drawn (or the finished one).
  const polys = [board.outer, ...board.holes];
  ctx.strokeStyle = r && r.error ? c.bad : c.ink;
  ctx.lineWidth = 2;
  polys.forEach((poly, k) => {
    if (!poly.length) return;
    ctx.beginPath();
    poly.forEach((p, i) => (i ? ctx.lineTo(...g.to(...p)) : ctx.moveTo(...g.to(...p))));
    if (board.closed || k > 0) ctx.closePath();
    else if (board.hover) ctx.lineTo(...g.to(...board.hover));
    ctx.stroke();
  });
  if (!board.closed) {
    board.outer.forEach((p, i) => {
      ctx.fillStyle = i === 0 ? c.tint : c.ink;
      ctx.beginPath();
      ctx.arc(...g.to(...p), i === 0 ? 7 : 4, 0, 2 * Math.PI);
      ctx.fill();
    });
    if (!board.outer.length) {
      ctx.fillStyle = c.soft;
      ctx.font = '500 15px "Hanken Grotesk", sans-serif';
      ctx.textAlign = "center";
      ctx.fillText("Click to place the first corner", g.width / 2, g.height / 2);
      ctx.textAlign = "start";
    }
  }
}

function drawSpark(residuals) {
  const c = theme();
  const { ctx, width, height } = fitCanvas($("cg"));
  ctx.clearRect(0, 0, width, height);
  if (!residuals || residuals.length < 2) return;
  const logs = residuals.map((v) => Math.log10(Math.max(v, 1e-14)));
  const lo = Math.min(...logs, -10), hi = Math.max(...logs, 0);
  const x = (i) => 30 + (i / (logs.length - 1)) * (width - 40);
  const y = (v) => 8 + ((hi - v) / (hi - lo)) * (height - 26);
  ctx.strokeStyle = c.rule;
  ctx.fillStyle = c.soft;
  ctx.font = '12px "Hanken Grotesk", sans-serif';
  for (let p = Math.ceil(lo / 4) * 4; p <= hi; p += 4) {
    ctx.beginPath();
    ctx.moveTo(30, y(p));
    ctx.lineTo(width - 10, y(p));
    ctx.stroke();
    ctx.fillText(`10${String(p).replace(/[-0-9]/g, (ch) => SUP[ch])}`, 0, y(p) + 4);
  }
  ctx.strokeStyle = c.tint;
  ctx.lineWidth = 2;
  ctx.beginPath();
  logs.forEach((v, i) => (i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v))));
  ctx.stroke();
  ctx.fillStyle = c.soft;
  ctx.fillText(`${board.result.cg} iterations`, width - 110, height - 4);
}

async function solveBoard() {
  if (!board.closed) return;
  if (board.busy) {
    board.pending = true;
    return;
  }
  board.busy = true;
  const tallyEl = $("draw-tally");
  try {
    const r = await runtime.call("membrane", { outer: board.outer, holes: board.holes, h: Number($("h").value), refine: Number($("ref").value) });
    board.result = r;
    if (r.error) {
      tally(tallyEl, [["Couldn't mesh it", r.error.replace(/^the /, "The "), true]]);
    } else {
      tally(tallyEl, [
        ["Nodes", int(r.nodes.length)],
        ["Triangles", int(r.elems.length)],
        ["Worst triangle", `${r.quality.toFixed(2)} <small>of 1</small>`],
        ["Mesh", `${Math.round(r.mesh_ms)} ms`],
        ["Solve", `${Math.round(r.solve_ms)} ms`],
        ["Peak sag", fmt(r.max, 4)],
      ]);
    }
    drawBoard();
    drawSpark(r.error ? null : r.residuals);
  } catch (err) {
    tally(tallyEl, [["Error", err.message, true]]);
  } finally {
    board.busy = false;
    if (board.pending) {
      board.pending = false;
      solveBoard();
    }
  }
}

function loadPreset(name) {
  if (name === "clear") {
    Object.assign(board, { outer: [], holes: [], closed: false, result: null });
    tally($("draw-tally"), []);
    drawSpark(null);
    drawBoard();
    return;
  }
  Object.assign(board, PRESETS[name](), { closed: true, result: null });
  drawBoard();
  solveBoard();
}

document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => loadPreset(b.dataset.preset)));

function boardPoint(e) {
  const rect = drawCanvas.getBoundingClientRect();
  const [x, y] = boardGeom().from(e.clientX - rect.left, e.clientY - rect.top);
  return [Math.min(0.98, Math.max(0.02, x)), Math.min(0.98, Math.max(0.02, y))];
}

drawCanvas.addEventListener("click", (e) => {
  if (board.closed) {
    Object.assign(board, { outer: [], holes: [], closed: false, result: null });
    drawSpark(null);
  }
  const p = boardPoint(e);
  const first = board.outer[0];
  if (first && board.outer.length >= 3 && Math.hypot(p[0] - first[0], p[1] - first[1]) < 0.035) {
    board.closed = true;
    board.hover = null;
    drawBoard();
    solveBoard();
    return;
  }
  board.outer.push(p);
  drawBoard();
});
drawCanvas.addEventListener("pointermove", (e) => {
  if (board.closed || !board.outer.length) return;
  board.hover = boardPoint(e);
  drawBoard();
});
drawCanvas.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !board.closed && board.outer.length >= 3) {
    board.closed = true;
    drawBoard();
    solveBoard();
  }
});

const resolveBoard = debounce(solveBoard, 150);
$("h").addEventListener("input", () => {
  $("h-out").textContent = Number($("h").value).toFixed(3);
  resolveBoard();
});
$("ref").addEventListener("input", () => {
  $("ref-out").textContent = $("ref").value;
  resolveBoard();
});
$("draw-mesh").addEventListener("change", drawBoard);
loadPreset("star");

/* ---------------------------------------------------------------------------
 * Log–log charts.
 * ------------------------------------------------------------------------- */

function logChart(canvas, { series, xlabel, ylabel, xdomain, ydomain, notes = [] }) {
  const c = theme();
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const pad = { l: 58, r: 16, t: 14, b: 44 };
  const lx = (v) => Math.log10(v);
  const [x0, x1] = xdomain.map(lx), [y0, y1] = ydomain.map(lx);
  const X = (v) => pad.l + ((lx(v) - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const Y = (v) => height - pad.b - ((lx(v) - y0) / (y1 - y0)) * (height - pad.t - pad.b);
  ctx.font = '12px "Hanken Grotesk", sans-serif';
  ctx.strokeStyle = c.rule;
  ctx.fillStyle = c.soft;
  ctx.lineWidth = 1;
  for (let p = Math.ceil(x0); p <= Math.floor(x1); p++) {
    ctx.beginPath();
    ctx.moveTo(X(10 ** p), pad.t);
    ctx.lineTo(X(10 ** p), height - pad.b);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(`10${String(p).replace(/[-0-9]/g, (ch) => SUP[ch])}`, X(10 ** p), height - pad.b + 18);
  }
  for (let p = Math.ceil(y0); p <= Math.floor(y1); p++) {
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(10 ** p));
    ctx.lineTo(width - pad.r, Y(10 ** p));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`10${String(p).replace(/[-0-9]/g, (ch) => SUP[ch])}`, pad.l - 8, Y(10 ** p) + 4);
  }
  ctx.textAlign = "center";
  ctx.fillText(xlabel, pad.l + (width - pad.l - pad.r) / 2, height - 6);
  ctx.save();
  ctx.translate(14, pad.t + (height - pad.t - pad.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(ylabel, 0, 0);
  ctx.restore();
  ctx.textAlign = "start";
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, width - pad.l - pad.r, height - pad.t - pad.b);
  ctx.clip();
  for (const s of series) {
    const col = c[s.color] || s.color;
    ctx.strokeStyle = ctx.fillStyle = col;
    ctx.lineWidth = s.width || 2;
    ctx.globalAlpha = s.alpha ?? 1;
    ctx.setLineDash(s.dash || []);
    if (s.line !== false && s.pts.length > 1) {
      ctx.beginPath();
      s.pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    if (s.dots) {
      for (const [x, y] of s.pts) {
        ctx.beginPath();
        if (s.dots === "square") ctx.rect(X(x) - 4, Y(y) - 4, 8, 8);
        else ctx.arc(X(x), Y(y), 4, 0, 2 * Math.PI);
        if (s.hollow) {
          ctx.fillStyle = c.card;
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = col;
        } else ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
  }
  ctx.restore();
  // Labels at the end of each labelled series.
  ctx.font = '600 13px "Hanken Grotesk", sans-serif';
  for (const s of series) {
    if (!s.label || !s.pts.length) continue;
    const [x, y] = s.labelAt || s.pts[s.pts.length - 1];
    ctx.fillStyle = c[s.color] || s.color;
    const w = ctx.measureText(s.label).width;
    const px = X(x) + 8 + w > width - pad.r ? X(x) - 8 - w : X(x) + 8;
    ctx.fillText(s.label, px, Y(y) + (s.labelDy || -8));
  }
  for (const n of notes) {
    ctx.fillStyle = c[n.color] || c.soft;
    ctx.font = n.font || '12px "Hanken Grotesk", sans-serif';
    ctx.fillText(n.text, X(n.x), Y(n.y));
  }
  return { X, Y };
}

/* ---------------------------------------------------------------------------
 * Convergence.
 * ------------------------------------------------------------------------- */

const conv = { rows: [], saved: null };

function slope(rows, key) {
  const pts = rows.filter((r) => r.level >= 1);
  if (pts.length < 2) return null;
  const xs = pts.map((r) => Math.log(r.h)), ys = pts.map((r) => Math.log(r[key]));
  const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
  let num = 0, den = 0;
  xs.forEach((x, i) => {
    num += (x - mx) * (ys[i] - my);
    den += (x - mx) ** 2;
  });
  return num / den;
}

function drawConv() {
  const all = [...conv.rows];
  if (conv.saved && all.length === 6) all.push({ ...conv.saved, level: 6, saved: true });
  const s2 = slope(all, "l2"), s1 = slope(all, "h1");
  const hs = all.map((r) => r.h);
  const ref = (p, key, k) => {
    if (!all.length) return [];
    const last = all[all.length - 1];
    const c0 = (last[key] / last.h ** p) * k;
    return [[0.5, c0 * 0.5 ** p], [0.004, c0 * 0.004 ** p]];
  };
  logChart($("conv"), {
    xdomain: [0.004, 0.6], ydomain: [5e-6, 2],
    xlabel: "h, the longest edge (refining goes left)",
    ylabel: "error",
    series: [
      { pts: ref(2, "l2", 0.55), color: "faint", width: 1, dash: [4, 4] },
      { pts: ref(1, "h1", 0.55), color: "faint", width: 1, dash: [4, 4] },
      { pts: all.map((r) => [r.h, r.h1]), color: "ink", dots: "circle", label: s1 ? `H¹ slope ${s1.toFixed(3)}` : "H¹", labelDy: 26, labelAt: all.length > 2 ? [all[2].h, all[2].h1] : null },
      { pts: all.map((r) => [r.h, r.l2]), color: "tint", dots: "square", label: s2 ? `L² slope ${s2.toFixed(3)}` : "L²", labelDy: 26, labelAt: all.length > 4 ? [all[4].h, all[4].l2] : null },
      { pts: all.filter((r) => r.saved).flatMap((r) => [[r.h, r.l2], [r.h, r.h1]]), color: "soft", dots: "circle", hollow: true, line: false },
    ],
    notes: hs.length ? [{ x: 0.05, y: 7e-6, text: "dashed lines: slopes 2 and 1", color: "faint" }] : [],
  });
  const body = $("conv-table").querySelector("tbody");
  body.innerHTML = all
    .map((r) => `<tr${r.saved ? ' class="saved"' : ""}><td>${r.level}${r.saved ? " (saved)" : ""}</td><td>${r.h.toFixed(4)}</td><td>${int(r.dofs)}</td><td>${sci(r.l2, 3)}</td><td>${sci(r.h1, 3)}</td><td>${r.cg}</td></tr>`)
    .join("");
  if (all.length >= 3) {
    const last = all[all.length - 1], prev = all[all.length - 2];
    $("conv-note").textContent =
      `From level ${prev.level} to ${last.level}, the L² error fell by ${(prev.l2 / last.l2).toFixed(2)}× and the H¹ error by ${(prev.h1 / last.h1).toFixed(2)}×. ` +
      `Conjugate gradients needs about twice as many steps each time h halves, because the matrix's condition number grows like h⁻².`;
  }
}

async function runConvergence() {
  const data = await saved;
  conv.saved = { ...data.poisson[6] };
  drawConv();
  for (let level = 0; level <= 5; level++) {
    const r = await pool.call("convergence", { level });
    conv.rows.push(r);
    drawConv();
  }
}

/* ---------------------------------------------------------------------------
 * Adaptive refinement on the L-shape.
 * ------------------------------------------------------------------------- */

const lstate = { cur: null, history: [], busy: false, saved: null };

function drawLMesh() {
  const c = theme();
  const { ctx, width, height } = fitCanvas($("lmesh"));
  ctx.clearRect(0, 0, width, height);
  const r = lstate.cur;
  if (!r || !r.nodes) {
    ctx.fillStyle = c.soft;
    ctx.font = '14px "Hanken Grotesk", sans-serif';
    ctx.fillText(r ? `The mesh has ${int(r.n_elems)} triangles, too many to draw here.` : "Starting…", 12, 24);
    return;
  }
  const s = Math.min(width, height) / 2.1;
  const to = (x, y) => [(x + 1.05) * s, (1.05 - y) * s];
  ctx.lineWidth = r.elems.length > 6000 ? 0.35 : 0.7;
  ctx.strokeStyle = c.ink;
  ctx.globalAlpha = r.elems.length > 6000 ? 0.55 : 0.8;
  for (let t = 0; t < r.elems.length; t++) {
    const [a, b, cc] = r.elems[t];
    ctx.beginPath();
    ctx.moveTo(...to(...r.nodes[a]));
    ctx.lineTo(...to(...r.nodes[b]));
    ctx.lineTo(...to(...r.nodes[cc]));
    ctx.closePath();
    if (r.marked[t]) {
      ctx.fillStyle = c.tintSoft;
      ctx.globalAlpha = 0.85;
      ctx.fill();
      ctx.globalAlpha = r.elems.length > 6000 ? 0.55 : 0.8;
    }
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
}

async function drawLChart() {
  const data = lstate.saved || (lstate.saved = await saved);
  const L = data.lshape;
  const live = lstate.history.map((h) => [h.dofs, h.h1]);
  logChart($("lchart"), {
    xdomain: [20, 2e5], ydomain: [2e-3, 0.5],
    xlabel: "unknowns N", ylabel: "H¹ error",
    series: [
      { pts: L.uniform.map((p) => [p.dofs, p.h1]), color: "ink", dots: "circle", label: `uniform, slope ${L.rate_uniform.toFixed(2).replace("-", "−")}`, labelDy: -12, labelAt: [L.uniform[2].dofs, L.uniform[2].h1] },
      { pts: L.adaptive.map((p) => [p.dofs, p.h1]), color: "tint", alpha: 0.35, width: 2, label: `adaptive, slope ${L.rate_adaptive.toFixed(2).replace("-", "−")}`, labelDy: 24, labelAt: [L.adaptive[6].dofs, L.adaptive[6].h1] },
      { pts: live, color: "tint", dots: "circle", width: 2.5 },
    ],
  });
  $("lchart-cap").textContent = live.length
    ? `Dots: this run, θ = ${$("theta").value}. Faint line: the saved run with θ = 0.5. Black: uniform refinement.`
    : "";
}

async function lCall(fn, args) {
  const r = await runtime.call(fn, args);
  lstate.cur = r;
  lstate.history.push(r);
  tally($("l-tally"), [
    ["Unknowns", int(r.dofs)],
    ["H¹ error", sci(r.h1, 3)],
    ["Estimate η", sci(r.eta_total, 3)],
    ["η ÷ true error", (r.eta_total / r.h1).toFixed(2)],
    ["Marked", `${int(r.marked_count)} <small>of ${int(r.n_elems)} triangles</small>`],
    ["Solve + estimate", `${Math.round(r.ms)} ms`],
  ]);
  drawLMesh();
  drawLChart();
  return r;
}

async function lBusy(fn) {
  if (lstate.busy) return;
  lstate.busy = true;
  ["l-step", "l-run", "l-reset"].forEach((id) => ($(id).disabled = true));
  try {
    await fn();
  } finally {
    lstate.busy = false;
    ["l-step", "l-run", "l-reset"].forEach((id) => ($(id).disabled = false));
  }
}

const lReset = () =>
  lBusy(async () => {
    lstate.history = [];
    await lCall("lshape_reset", { theta: Number($("theta").value) });
  });
$("l-step").addEventListener("click", () => lBusy(() => lCall("lshape_step", {})));
$("l-run").addEventListener("click", () =>
  lBusy(async () => {
    while (!lstate.cur || lstate.cur.dofs < 10000) await lCall("lshape_step", {});
  }),
);
$("l-reset").addEventListener("click", lReset);
$("theta").addEventListener("input", () => ($("theta-out").textContent = Number($("theta").value).toFixed(2)));
$("theta").addEventListener("change", lReset);

/* ---------------------------------------------------------------------------
 * The corner study (saved run).
 * ------------------------------------------------------------------------- */

async function drawCorner() {
  const data = await saved;
  const C = data.corners;
  const colours = { "0.0": "bad", "4.0": "ink", "8.0": "tint", "16.0": "good" };
  const names = { "0.0": "sharp corner", "4.0": "4 mm fillet", "8.0": "8 mm fillet", "16.0": "16 mm fillet" };
  logChart($("corner"), {
    xdomain: [600, 3e4], ydomain: [2, 80],
    xlabel: "unknowns (adaptive refinement rounds)",
    ylabel: "peak σ₁ − σ₂ near the corner, MPa (20 N load)",
    series: Object.keys(C).map((k) => ({
      pts: C[k].map((p) => [p.dofs, p.peak]), color: colours[k], dots: "circle", label: names[k],
      labelDy: k === "16.0" ? 20 : -10,
    })),
  });
}

/* ---------------------------------------------------------------------------
 * Start-up and redraws.
 * ------------------------------------------------------------------------- */

runtime.ready.then(() => lReset());
pool.forEachWorker(() => {
  if (!conv.started) {
    conv.started = true;
    runConvergence();
  }
});
drawCorner();
saved.then(drawConv);

const redrawAll = () => {
  drawBox();
  drawTri();
  drawBoard();
  if (board.result && !board.result.error) drawSpark(board.result.residuals);
  drawConv();
  drawLMesh();
  drawLChart();
  drawCorner();
};
onThemeChange(redrawAll);
let lastWidth = window.innerWidth;
window.addEventListener(
  "resize",
  debounce(() => {
    if (window.innerWidth === lastWidth) return;
    lastWidth = window.innerWidth;
    redrawAll();
  }, 120),
);
