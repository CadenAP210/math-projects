import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const own = [
  "hyper/__init__.py", "hyper/mobius.py", "hyper/tiling.py", "hyper/maze.py", "hyper/transport.py",
  "hyper/surface.py", "hyper/analysis.py", "web/__init__.py", "web/bridge.py", "data/web/metrics.json",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files: own, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. It builds every maze and checks every loop.");
const call = (fn, args) => runtime.call(fn, args);
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());

const num = (v, d = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }).replace("-", "−");
const int = (v) => Number(v).toLocaleString("en-US");
const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const sci = (v) => {
  if (v === 0) return "0";
  const [m, e] = Number(v).toExponential(1).split("e");
  return `${m} × 10${e.startsWith("-") ? "⁻" : ""}${e.replace(/[-+]/, "").split("").map((d) => SUP[d]).join("")}`;
};
const deg = (r) => (r * 180) / Math.PI;
const TAU = 2 * Math.PI;
const wrapPi = (x) => x - TAU * Math.floor((x + Math.PI) / TAU);

function colors() {
  return {
    stone: cssColor("--stone"), panel: cssColor("--panel"), marble: cssColor("--marble"), ink: cssColor("--ink"),
    soft: cssColor("--ink-soft"), rule: cssColor("--rule"), slate: cssColor("--slate"),
    porphyry: cssColor("--porphyry"), porphyrySoft: cssColor("--porphyry-soft"),
    serpentine: cssColor("--serpentine"), serpentineSoft: cssColor("--serpentine-soft"),
    giallo: cssColor("--giallo"), gialloSoft: cssColor("--giallo-soft"),
  };
}
let C = colors();
const FONT = (px, w = 400) => `${w} ${px}px "Alegreya Sans", system-ui, sans-serif`;
const DISPLAY = (px) => `400 ${px}px Marcellus, Georgia, serif`;

/* ================================================================ Möbius maps
 * A map is [ar, ai, br, bi]: z -> (a z + b) / (conj(b) z + conj(a)), |a|^2 - |b|^2 = 1. */

const mob = {
  compose([a1r, a1i, b1r, b1i], [a2r, a2i, b2r, b2i]) {
    // a = a1 a2 + b1 conj(b2), b = a1 b2 + b1 conj(a2)
    return [
      a1r * a2r - a1i * a2i + b1r * b2r + b1i * b2i,
      a1r * a2i + a1i * a2r + b1i * b2r - b1r * b2i,
      a1r * b2r - a1i * b2i + b1r * a2r + b1i * a2i,
      a1r * b2i + a1i * b2r + b1i * a2r - b1r * a2i,
    ];
  },
  inverse([ar, ai, br, bi]) {
    return [ar, -ai, -br, -bi];
  },
  rotation(t) {
    return [Math.cos(t / 2), Math.sin(t / 2), 0, 0];
  },
  translation(d) {
    return [Math.cosh(d / 2), 0, Math.sinh(d / 2), 0];
  },
};

/** Apply map m to the complex numbers in src (interleaved re, im) and write them to dst. */
function applyAll(m, src, dst) {
  const [ar, ai, br, bi] = m;
  for (let i = 0; i < src.length; i += 2) {
    const x = src[i];
    const y = src[i + 1];
    const nr = ar * x - ai * y + br;
    const ni = ar * y + ai * x + bi;
    const dr = br * x + bi * y + ar; // conj(b) z + conj(a)
    const di = br * y - bi * x - ai;
    const q = dr * dr + di * di;
    dst[i] = (nr * dr + ni * di) / q;
    dst[i + 1] = (ni * dr - nr * di) / q;
  }
}
function apply1(m, x, y) {
  const out = new Float64Array(2);
  applyAll(m, [x, y], out);
  return out;
}

/* ================================================================ game state */

const G = {
  world: "plane",
  model: "poincare",
  geom: null,
  corners: null, // disk positions of every tile's 7 corners, interleaved
  centres: null,
  doors: null,
  room: null,
  goal: -1,
  toGoal: null,
  tile: 0, // plane: which room you are in
  h: 0, // heading in sevenths of a half-turn: even = facing a door, odd = facing a corner
  needle: 0, // compass angle in the room's frame
  steps: 0,
  shortest: 0,
  visited: new Set(),
  trail: [],
  won: false,
  busy: false,
  anim: null,
  hint: null,
  here: 0,
  toGoalHere: 0,
  info: null,
};

const P7 = Math.PI / 7;
const doorAngle = (k) => (TAU * k) / 7;

function loadGeometry(geo) {
  const n = geo.n;
  const A = new Float64Array(geo.a);
  const B = new Float64Array(geo.b);
  const nbr = Int32Array.from(geo.nbr);
  const nbrEdge = Int32Array.from(geo.nbr_edge);
  const layer = Int32Array.from(geo.layer);
  const rc = Math.tanh(geo.r_out / 2);
  const corners = new Float64Array(n * 14);
  const centres = new Float64Array(n * 2);
  const base = new Float64Array(14);
  for (let k = 0; k < 7; k++) {
    base[2 * k] = rc * Math.cos(((2 * k + 1) * Math.PI) / 7);
    base[2 * k + 1] = rc * Math.sin(((2 * k + 1) * Math.PI) / 7);
  }
  const tmp = new Float64Array(14);
  for (let t = 0; t < n; t++) {
    const m = [A[2 * t], A[2 * t + 1], B[2 * t], B[2 * t + 1]];
    applyAll(m, base, tmp);
    corners.set(tmp, 14 * t);
    const c = apply1(m, 0, 0);
    centres[2 * t] = c[0];
    centres[2 * t + 1] = c[1];
  }
  G.geom = { n, A, B, nbr, nbrEdge, layer, rIn: geo.r_in, rOut: geo.r_out, layers: geo.layers };
  G.corners = corners;
  G.centres = centres;
  G.wCorners = new Float64Array(corners.length);
  G.wCentres = new Float64Array(centres.length);
}

function tileMap(t) {
  const g = G.geom;
  return [g.A[2 * t], g.A[2 * t + 1], g.B[2 * t], g.B[2 * t + 1]];
}

/** The walker's frame: which map takes the disk's centre to them, facing along the positive real axis. */
function playerFrame(extra) {
  const base = G.world === "plane" ? tileMap(G.tile) : [1, 0, 0, 0];
  let f = mob.compose(base, mob.rotation(G.h * P7));
  if (extra) f = mob.compose(f, extra);
  return f;
}

/** The camera: undo the walker's frame, then turn so that straight ahead points up the screen. */
function camera() {
  let extra = null;
  if (G.anim) {
    const s = ease(G.anim.s);
    if (G.anim.kind === "turn") extra = mob.rotation(G.anim.delta * s);
    else extra = mob.translation(2 * G.geom.rIn * s);
  }
  return mob.compose(mob.rotation(Math.PI / 2), mob.inverse(playerFrame(extra)));
}
const ease = (s) => (s < 0.5 ? 2 * s * s : 1 - 2 * (1 - s) * (1 - s));

/* ================================================================ projections */

const view = { cx: 0, cy: 0, R: 1, w: 1, h: 1, base: 0, S: 1 };

function project(x, y, out, i) {
  if (G.model === "poincare") {
    out[i] = view.cx + view.R * x;
    out[i + 1] = view.cy - view.R * y;
  } else if (G.model === "klein") {
    const f = 2 / (1 + x * x + y * y);
    out[i] = view.cx + view.R * x * f;
    out[i + 1] = view.cy - view.R * y * f;
  } else {
    // half-plane: w' = -i w sends "ahead" (i) to 1, then zeta = i (1 + w') / (1 - w') sends it to infinity
    const u = y;
    const v = -x;
    const dr = 1 - u;
    const di = -v;
    const q = dr * dr + di * di;
    // (1 + w') / (1 - w')
    const nr = 1 + u;
    const ni = v;
    const zr = (nr * dr + ni * di) / q;
    const zi = (ni * dr - nr * di) / q;
    // times i
    out[i] = view.cx + view.S * -zi;
    out[i + 1] = view.base - view.S * zr;
  }
}

function unproject(X, Y) {
  if (G.model === "poincare") return [(X - view.cx) / view.R, -(Y - view.cy) / view.R];
  if (G.model === "klein") {
    const kx = (X - view.cx) / view.R;
    const ky = -(Y - view.cy) / view.R;
    const s = 1 + Math.sqrt(Math.max(0, 1 - kx * kx - ky * ky));
    return [kx / s, ky / s];
  }
  // zeta = (X - cx)/S + i (base - Y)/S ; w' = (zeta - i)/(zeta + i) ; w = i w'
  const zr = (X - view.cx) / view.S;
  const zi = (view.base - Y) / view.S;
  const nr = zr;
  const ni = zi - 1;
  const dr = zr;
  const di = zi + 1;
  const q = dr * dr + di * di;
  const wr = (nr * dr + ni * di) / q;
  const wi = (ni * dr - nr * di) / q;
  return [-wi, wr];
}

/** Add the geodesic from screen point (x1, y1) to (x2, y2) to the current path, in the current model. */
function geodesicTo(ctx, x1, y1, x2, y2) {
  if (G.model === "klein") return ctx.lineTo(x2, y2);
  let cx;
  let cy;
  let r;
  if (G.model === "poincare") {
    // circle through both points and the inverse of the first in the boundary circle
    const ox = x1 - view.cx;
    const oy = y1 - view.cy;
    const px = x2 - view.cx;
    const py = y2 - view.cy;
    const cross = ox * py - oy * px;
    const len = Math.hypot(px - ox, py - oy);
    if (Math.abs(cross) < 1e-6 * view.R * len || len < 0.8) return ctx.lineTo(x2, y2);
    // centre c: 2 c.p = |p|^2 + R^2 for both points (orthogonal to the boundary circle)
    const R2 = view.R * view.R;
    const r1 = (ox * ox + oy * oy + R2) / 2;
    const r2 = (px * px + py * py + R2) / 2;
    const d = ox * py - oy * px;
    cx = (r1 * py - r2 * oy) / d;
    cy = (ox * r2 - px * r1) / d;
    r = Math.sqrt(Math.max(cx * cx + cy * cy - R2, 0));
    cx += view.cx;
    cy += view.cy;
  } else {
    const dx = x2 - x1;
    if (Math.abs(dx) < 0.3) return ctx.lineTo(x2, y2);
    const h1 = view.base - y1;
    const h2 = view.base - y2;
    const x0 = (x2 * x2 - x1 * x1 + h2 * h2 - h1 * h1) / (2 * dx);
    cx = x0;
    cy = view.base;
    r = Math.hypot(x1 - x0, h1);
  }
  if (r > 1e5) return ctx.lineTo(x2, y2);
  const a1 = Math.atan2(y1 - cy, x1 - cx);
  const a2 = Math.atan2(y2 - cy, x2 - cx);
  const dA = wrapPi(a2 - a1);
  ctx.arc(cx, cy, r, a1, a1 + dA, dA < 0);
}

/* ================================================================ drawing the roundel */

const roundel = $("roundel");
let scr = new Float64Array(0);
let scrC = new Float64Array(0);

function layout(width) {
  view.w = width;
  view.h = width;
  view.cx = width / 2;
  view.cy = width / 2;
  const ring = Math.max(10, width * 0.045);
  view.ring = ring;
  view.R = width / 2 - ring - 2;
  view.base = width - 6;
  view.S = width * 0.27;
}

function drawRoundel() {
  if (!G.geom) return;
  const { ctx, width } = fitCanvas(roundel);
  layout(width);
  roundel.classList.toggle("half", G.model === "half");
  const g = G.geom;
  const n = g.n;
  const cam = camera();
  applyAll(cam, G.corners, G.wCorners);
  applyAll(cam, G.centres, G.wCentres);
  if (scr.length !== G.wCorners.length) scr = new Float64Array(G.wCorners.length);
  if (scrC.length !== G.wCentres.length) scrC = new Float64Array(G.wCentres.length);
  for (let i = 0; i < G.wCorners.length; i += 2) project(G.wCorners[i], G.wCorners[i + 1], scr, i);
  for (let i = 0; i < G.wCentres.length; i += 2) project(G.wCentres[i], G.wCentres[i + 1], scrC, i);

  ctx.clearRect(0, 0, width, width);
  ctx.save();
  if (G.model === "half") {
    ctx.fillStyle = C.marble;
    ctx.fillRect(0, 0, width, width);
  } else {
    drawFrame(ctx);
    ctx.beginPath();
    ctx.arc(view.cx, view.cy, view.R, 0, TAU);
    ctx.fillStyle = G.world === "plane" ? mixColor(C.stone, C.marble, 0.35) : C.marble;
    ctx.fill();
    ctx.clip();
  }
  if (G.model === "half" && G.world === "plane") {
    ctx.fillStyle = mixColor(C.stone, C.marble, 0.35);
    ctx.fillRect(0, 0, width, width);
  }

  // ---- room fills, grouped by colour
  const route = routeSet();
  const groups = new Map();
  const big = new Uint8Array(n);
  const tiny = 0.6;
  for (let t = 0; t < n; t++) {
    let minx = Infinity;
    let maxx = -Infinity;
    let miny = Infinity;
    let maxy = -Infinity;
    const o = 14 * t;
    for (let k = 0; k < 14; k += 2) {
      const x = scr[o + k];
      const y = scr[o + k + 1];
      if (x < minx) minx = x;
      if (x > maxx) maxx = x;
      if (y < miny) miny = y;
      if (y > maxy) maxy = y;
    }
    const size = Math.max(maxx - minx, maxy - miny);
    if (!(size > tiny) || maxx < -50 || minx > width + 50 || maxy < -50 || miny > width + 50) continue;
    big[t] = size > 14 ? 2 : 1;
    const col = fillFor(t, route);
    if (!col) continue;
    if (!groups.has(col)) groups.set(col, []);
    groups.get(col).push(t);
  }
  for (const [col, ts] of groups) {
    ctx.beginPath();
    for (const t of ts) roomPath(ctx, t, big[t] === 2);
    ctx.fillStyle = col;
    ctx.fill();
  }

  // ---- lantern glow
  const goalTiles = [];
  for (let t = 0; t < n; t++) {
    if (!isGoal(t)) continue;
    const x = scrC[2 * t];
    const y = scrC[2 * t + 1];
    if (x > -20 && x < width + 20 && y > -20 && y < width + 20) goalTiles.push(t);
  }
  for (const t of goalTiles) {
    const x = scrC[2 * t];
    const y = scrC[2 * t + 1];
    const size = Math.max(tileSize(t), 7);
    const grd = ctx.createRadialGradient(x, y, 0, x, y, size * 0.9);
    grd.addColorStop(0, C.giallo);
    grd.addColorStop(0.35, C.giallo);
    grd.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grd;
    ctx.beginPath();
    ctx.arc(x, y, size * 0.9, 0, TAU);
    ctx.fill();
    ctx.fillStyle = C.porphyry;
    ctx.beginPath();
    ctx.arc(x, y, Math.max(2, size * 0.12), 0, TAU);
    ctx.fill();
  }

  // ---- walls, bucketed by width so each bucket is one stroke
  const edge0 = edgeLen(0, 0) || 1;
  const buckets = [[], [], [], [], [], []];
  const widths = [0.6, 1, 1.6, 2.4, 3.3, 4.4];
  const centreTile = G.world === "plane" ? G.tile : 0;
  for (let t = 0; t < n; t++) {
    if (!big[t]) continue;
    const mask = G.doors[t];
    for (let k = 0; k < 7; k++) {
      const u = g.nbr[7 * t + k];
      if ((mask >> k) & 1) continue;
      if (u >= 0 && u < t && big[u]) continue; // drawn from the other side
      const len = edgeLen(t, k);
      const rel = len / edge0;
      const w = Math.min(4.4, Math.max(0.6, 4.4 * rel * (width / 700)));
      let b = 0;
      while (b < widths.length - 1 && widths[b + 1] <= w) b++;
      buckets[b].push(t, k);
    }
  }
  ctx.beginPath();
  for (let t = 0; t < n; t++) {
    if (big[t] !== 2) continue;
    const mask = G.doors[t];
    for (let k = 0; k < 7; k++) {
      const u = g.nbr[7 * t + k];
      if (!((mask >> k) & 1) || (u >= 0 && u < t && big[u] === 2)) continue;
      const a = 14 * t + 2 * ((k + 6) % 7);
      const c = 14 * t + 2 * k;
      ctx.moveTo(scr[a], scr[a + 1]);
      geodesicTo(ctx, scr[a], scr[a + 1], scr[c], scr[c + 1]);
    }
  }
  ctx.strokeStyle = C.rule;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 4]);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = C.slate;
  ctx.lineCap = "round";
  buckets.forEach((list, b) => {
    if (!list.length) return;
    ctx.lineWidth = widths[b];
    ctx.beginPath();
    for (let i = 0; i < list.length; i += 2) {
      const t = list[i];
      const k = list[i + 1];
      const a = 14 * t + 2 * ((k + 6) % 7);
      const c = 14 * t + 2 * k;
      ctx.moveTo(scr[a], scr[a + 1]);
      geodesicTo(ctx, scr[a], scr[a + 1], scr[c], scr[c + 1]);
    }
    ctx.stroke();
  });

  // ---- room numbers on closed surfaces
  if (G.world !== "plane") {
    ctx.fillStyle = C.soft;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let t = 0; t < n; t++) {
      if (big[t] !== 2) continue;
      const size = tileSize(t);
      if (size < 26 || t === centreTile) continue;
      ctx.font = FONT(Math.min(15, size * 0.28), 500);
      ctx.fillText(String(G.room[t] + 1), scrC[2 * t], scrC[2 * t + 1]);
    }
  }

  // ---- line to the lantern
  if ($("show-line").checked) drawSightLine(ctx, goalTiles);

  ctx.restore();
  if (G.model !== "half") {
    // rim
    ctx.beginPath();
    ctx.arc(view.cx, view.cy, view.R, 0, TAU);
    ctx.strokeStyle = C.slate;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
  drawWalker(ctx);
  drawCompass();
}

function edgeLen(t, k) {
  const a = 14 * t + 2 * ((k + 6) % 7);
  const c = 14 * t + 2 * k;
  return Math.hypot(scr[a] - scr[c], scr[a + 1] - scr[c + 1]);
}
function tileSize(t) {
  let m = 0;
  const x = scrC[2 * t];
  const y = scrC[2 * t + 1];
  for (let k = 0; k < 14; k += 2) m = Math.max(m, Math.hypot(scr[14 * t + k] - x, scr[14 * t + k + 1] - y));
  return m;
}

function roomPath(ctx, t, curved) {
  const o = 14 * t;
  ctx.moveTo(scr[o + 12], scr[o + 13]);
  for (let k = 0; k < 7; k++) {
    const pk = 2 * ((k + 6) % 7);
    if (curved) geodesicTo(ctx, scr[o + pk], scr[o + pk + 1], scr[o + 2 * k], scr[o + 2 * k + 1]);
    else ctx.lineTo(scr[o + 2 * k], scr[o + 2 * k + 1]);
  }
  ctx.closePath();
}

const ROOM_TINTS = () => [C.marble, C.gialloSoft, C.serpentineSoft, C.porphyrySoft];
function fillFor(t, route) {
  if (route && route.has(t)) return C.serpentineSoft;
  if (G.world === "plane") return G.visited.has(t) ? C.gialloSoft : C.marble;
  const r = G.room[t];
  if (G.visited.has(r)) return C.gialloSoft;
  // the same room gets the same tint everywhere it appears, so its copies can be spotted
  const tints = ROOM_TINTS();
  const tint = tints[(r * 5 + 1) % 4];
  return tint === C.marble ? null : mixColor(tint, C.marble, 0.55);
}
function isGoal(t) {
  return G.world === "plane" ? t === G.goal : G.room[t] === G.goal;
}

function routeSet() {
  if (!$("show-way").checked || G.won) return null;
  const s = new Set();
  if (G.world === "plane") {
    let t = G.tile;
    const g = G.geom;
    while (G.toGoal[t] > 0) {
      let next = -1;
      for (let k = 0; k < 7; k++) {
        const u = g.nbr[7 * t + k];
        if (u >= 0 && (G.doors[t] >> k) & 1 && G.toGoal[u] === G.toGoal[t] - 1) {
          next = u;
          break;
        }
      }
      if (next < 0) break;
      s.add(next);
      t = next;
    }
  } else if (G.hint !== null && G.hint !== undefined) {
    s.add(G.geom.nbr[G.hint]);
  }
  return s;
}

function drawSightLine(ctx, goalTiles) {
  if (!goalTiles.length) return;
  // nearest copy of the lantern, by hyperbolic distance from the walker (who is at 0)
  let best = goalTiles[0];
  let bestR = Infinity;
  for (const t of goalTiles) {
    const r = Math.hypot(G.wCentres[2 * t], G.wCentres[2 * t + 1]);
    if (r < bestR) {
      bestR = r;
      best = t;
    }
  }
  const x = G.wCentres[2 * best];
  const y = G.wCentres[2 * best + 1];
  // the geodesic from 0 is a straight radius in the disk; sample it so every model draws it right
  const pts = new Float64Array(2);
  ctx.beginPath();
  const N = 80;
  for (let i = 0; i <= N; i++) {
    const s = i / N;
    project(x * s, y * s, pts, 0);
    if (i === 0) ctx.moveTo(pts[0], pts[1]);
    else ctx.lineTo(pts[0], pts[1]);
  }
  ctx.setLineDash([6, 5]);
  ctx.strokeStyle = C.porphyry;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.setLineDash([]);
  const d = 2 * Math.atanh(Math.min(bestR, 1 - 1e-15));
  G.sight = d;
}

function drawFrame(ctx) {
  // the roundel's border: a band of porphyry inlaid with small triangles, as in Cosmati work
  const outer = view.R + view.ring;
  ctx.beginPath();
  ctx.arc(view.cx, view.cy, outer, 0, TAU);
  ctx.fillStyle = C.porphyry;
  ctx.fill();
  const n = Math.max(36, Math.round((TAU * (view.R + view.ring / 2)) / (view.ring * 0.9)));
  const r0 = view.R + view.ring * 0.18;
  const r1 = view.R + view.ring * 0.82;
  for (let i = 0; i < n; i++) {
    const a0 = (i / n) * TAU;
    const a1 = ((i + 0.5) / n) * TAU;
    const a2 = ((i + 1) / n) * TAU;
    ctx.beginPath();
    if (i % 2 === 0) {
      ctx.moveTo(view.cx + r0 * Math.cos(a0), view.cy + r0 * Math.sin(a0));
      ctx.lineTo(view.cx + r1 * Math.cos(a1), view.cy + r1 * Math.sin(a1));
      ctx.lineTo(view.cx + r0 * Math.cos(a2), view.cy + r0 * Math.sin(a2));
      ctx.fillStyle = C.giallo;
    } else {
      ctx.moveTo(view.cx + r1 * Math.cos(a0), view.cy + r1 * Math.sin(a0));
      ctx.lineTo(view.cx + r0 * Math.cos(a1), view.cy + r0 * Math.sin(a1));
      ctx.lineTo(view.cx + r1 * Math.cos(a2), view.cy + r1 * Math.sin(a2));
      ctx.fillStyle = C.serpentine;
    }
    ctx.closePath();
    ctx.fill();
  }
}

function drawWalker(ctx) {
  const p = new Float64Array(2);
  project(0, 0, p, 0);
  const s = Math.max(7, view.w * 0.016);
  ctx.save();
  ctx.translate(p[0], p[1]);
  // a gold tessera with a point showing which way is ahead (always up the screen)
  ctx.beginPath();
  ctx.moveTo(0, -s * 1.5);
  ctx.lineTo(s, s * 0.9);
  ctx.lineTo(0, s * 0.45);
  ctx.lineTo(-s, s * 0.9);
  ctx.closePath();
  ctx.fillStyle = C.giallo;
  ctx.strokeStyle = C.slate;
  ctx.lineWidth = 1.5;
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function mixColor(a, b, t) {
  const pa = parse(a);
  const pb = parse(b);
  const m = pa.map((v, i) => Math.round(v * (1 - t) + pb[i] * t));
  return `rgb(${m[0]}, ${m[1]}, ${m[2]})`;
}
function parse(c) {
  if (c.startsWith("#")) {
    const h = c.length === 4 ? c.slice(1).split("").map((x) => x + x).join("") : c.slice(1);
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16));
  }
  return (c.match(/\d+/g) || [0, 0, 0]).slice(0, 3).map(Number);
}

/* ================================================================ compass */

function needleScreenAngle() {
  // the needle's angle in the room's frame, seen from a walker facing up the screen
  let heading = G.h * P7;
  if (G.anim && G.anim.kind === "turn") heading += G.anim.delta * ease(G.anim.s);
  return G.needle - heading + Math.PI / 2;
}

function drawCompass() {
  const cv = $("compass");
  const { ctx, width } = fitCanvas(cv);
  const r = width / 2 - 4;
  const c = width / 2;
  ctx.clearRect(0, 0, width, width);
  ctx.beginPath();
  ctx.arc(c, c, r, 0, TAU);
  ctx.fillStyle = C.marble;
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = C.slate;
  ctx.stroke();
  for (let i = 0; i < 28; i++) {
    const a = (i / 28) * TAU;
    const l = i % 7 === 0 ? 9 : 4;
    ctx.beginPath();
    ctx.moveTo(c + (r - 2) * Math.cos(a), c + (r - 2) * Math.sin(a));
    ctx.lineTo(c + (r - 2 - l) * Math.cos(a), c + (r - 2 - l) * Math.sin(a));
    ctx.strokeStyle = C.rule;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  const a = -needleScreenAngle();
  ctx.save();
  ctx.translate(c, c);
  ctx.rotate(a);
  ctx.beginPath();
  ctx.moveTo(r * 0.78, 0);
  ctx.lineTo(0, 5);
  ctx.lineTo(-r * 0.55, 0);
  ctx.lineTo(0, -5);
  ctx.closePath();
  ctx.fillStyle = C.porphyry;
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(-r * 0.55, 0);
  ctx.lineTo(0, 5);
  ctx.lineTo(0, -5);
  ctx.closePath();
  ctx.fillStyle = C.slate;
  ctx.fill();
  ctx.restore();
  ctx.beginPath();
  ctx.arc(c, c, 3.5, 0, TAU);
  ctx.fillStyle = C.giallo;
  ctx.fill();
}

/* ================================================================ moving */

const DUR = { turn: 260, step: 420 };

function animate(kind, delta) {
  return new Promise((resolve) => {
    if (prefersReducedMotion()) {
      G.anim = null;
      return resolve();
    }
    const t0 = performance.now();
    const dur = kind === "turn" ? DUR.turn * Math.min(1.6, 0.6 + Math.abs(delta) / (2 * P7)) : DUR.step;
    G.anim = { kind, delta, s: 0 };
    const tick = (now) => {
      G.anim.s = Math.min(1, (now - t0) / dur);
      drawRoundel();
      if (G.anim.s < 1) requestAnimationFrame(tick);
      else resolve();
    };
    requestAnimationFrame(tick);
  });
}

function doorsHere() {
  return G.world === "plane" ? G.doors[G.tile] : G.doors[0];
}

async function turnTo(hTarget) {
  const delta = wrapPi((hTarget - G.h) * P7);
  if (Math.abs(delta) < 1e-9) return;
  await animate("turn", delta);
  G.anim = null;
  G.h = ((hTarget % 14) + 14) % 14;
}

async function turn(dir) {
  if (G.busy || G.won) return;
  G.busy = true;
  // next door direction to the left (dir = 1) or right (dir = -1)
  let h = G.h;
  h += dir * (h % 2 === 0 ? 2 : 1);
  await turnTo(h);
  G.busy = false;
  drawRoundel();
  say(facingText());
}

async function forward() {
  if (G.busy || G.won) return;
  if (G.h % 2 !== 0) return say("You are facing a corner. Turn to face a door first.");
  const k = G.h / 2;
  if (!((doorsHere() >> k) & 1)) return say("That's a wall.");
  await step(k);
}

async function walkThrough(k) {
  if (G.busy || G.won) return;
  if (!((doorsHere() >> k) & 1)) return say("That's a wall.");
  G.busy = true;
  await turnTo(2 * k);
  G.busy = false;
  await step(k);
}

async function step(k) {
  G.busy = true;
  const g = G.geom;
  let pending = null;
  if (G.world !== "plane") pending = call("surface_move", { k });
  await animate("step", 0);
  G.anim = null;
  G.steps += 1;
  if (G.world === "plane") {
    const from = G.tile;
    const u = g.nbr[7 * from + k];
    const j = g.nbrEdge[7 * from + k];
    G.needle = mod(G.needle - doorAngle(k) + doorAngle(j) + Math.PI, TAU);
    G.h = (2 * j + 7) % 14;
    G.trail.push({ tile: from, exit: k });
    G.tile = u;
    G.visited.add(u);
    checkLoop(u);
    G.here = u;
  } else {
    G.needle = mod(G.needle - doorAngle(k) + Math.PI, TAU);
    G.h = 7;
    const v = await pending;
    applyView(v);
    G.visited.add(G.here);
  }
  G.busy = false;
  drawRoundel();
  updateHud();
  if (reached()) win();
  else say(facingText());
}
const mod = (x, m) => ((x % m) + m) % m;

function reached() {
  return G.world === "plane" ? G.tile === G.goal : G.here === G.goal;
}

function win() {
  G.won = true;
  const st = $("status");
  st.classList.add("won");
  st.textContent = `You reached the lantern in ${int(G.steps)} doors. The shortest route was ${int(G.shortest)}.`;
  drawRoundel();
}

function facingText() {
  if (G.h % 2 !== 0) return "You face a corner. A seven-sided room has a corner opposite every door, so that is what you see after walking in. Turn to face a door.";
  const k = G.h / 2;
  return (doorsHere() >> k) & 1 ? "A door is ahead." : "A wall is ahead.";
}

function say(text) {
  if (G.won) return;
  const st = $("status");
  st.classList.remove("won");
  st.textContent = text;
}

/* ---- loops: when you come back to a room on your trail, the loop you just closed is checked in Python */

async function checkLoop(u) {
  const i = G.trail.findIndex((s) => s.tile === u);
  if (i < 0) return;
  const loop = G.trail.slice(i);
  G.trail = G.trail.slice(0, i);
  if (loop.length < 3) return; // stepping out and straight back
  const r = await call("loop_report", { start: u, exits: loop.map((s) => s.exit) });
  logLoop(r);
}

function logLoop(r) {
  const li = document.createElement("li");
  const turnDeg = deg(r.turn);
  if (r.corners === 0) {
    li.className = "flat";
    li.innerHTML = `A walk of <b>${r.doors}</b> doors that enclosed nothing. The compass came back unchanged.`;
  } else {
    const dir = turnDeg < 0 ? "clockwise" : "anticlockwise";
    const corners = Math.abs(r.corners);
    li.innerHTML =
      `A loop of <b>${r.doors}</b> doors around <b>${corners}</b> corner${corners === 1 ? "" : "s"}, area ` +
      `<b>${num(Math.abs(r.area), 3)}</b> (${corners} × π/7). The compass turned <b>${num(Math.abs(turnDeg), 1)}°</b> ${dir}, ` +
      `which is ${num(Math.abs(r.turn), 3)} in radians. Python's two calculations of the turn agree to ${sci(Math.max(r.agree, 1e-16))}, and match the area to ${sci(Math.max(r.gap, 1e-16))}.`;
    if (Math.abs(r.area) > Math.PI) li.innerHTML += " A turn past half a revolution wraps around.";
  }
  const list = $("clog");
  list.prepend(li);
  while (list.children.length > 8) list.lastChild.remove();
}

/* ---- input */

roundel.addEventListener("keydown", (e) => {
  const map = { ArrowLeft: () => turn(1), ArrowRight: () => turn(-1), ArrowUp: forward, a: () => turn(1), d: () => turn(-1), w: forward };
  if (map[e.key]) {
    e.preventDefault();
    map[e.key]();
  }
});
document.addEventListener("keydown", (e) => {
  if (document.activeElement === document.body && ["ArrowLeft", "ArrowRight", "ArrowUp"].includes(e.key)) {
    roundel.focus();
    roundel.dispatchEvent(new KeyboardEvent("keydown", { key: e.key }));
    e.preventDefault();
  }
});

roundel.addEventListener("click", (e) => {
  if (!G.geom || G.busy) return;
  const rect = roundel.getBoundingClientRect();
  const [x, y] = unproject(e.clientX - rect.left, e.clientY - rect.top);
  if (!(x * x + y * y < 1)) return;
  // which neighbouring room was clicked: the one whose centre is nearest, in hyperbolic distance
  const t0 = G.world === "plane" ? G.tile : 0;
  const g = G.geom;
  let best = -1;
  let bestD = Infinity;
  for (let k = 0; k < 7; k++) {
    const u = g.nbr[7 * t0 + k];
    if (u < 0) continue;
    const d = hdist(x, y, G.wCentres[2 * u], G.wCentres[2 * u + 1]);
    if (d < bestD) {
      bestD = d;
      best = k;
    }
  }
  if (hdist(x, y, 0, 0) < g.rIn) return say("That's the room you are in. Click a neighbouring one.");
  if (best < 0 || bestD > g.rOut * 1.05) return say("Only neighbouring rooms can be reached in one step.");
  walkThrough(best);
});

function hdist(x1, y1, x2, y2) {
  const nr = x1 - x2;
  const ni = y1 - y2;
  // |1 - conj(w) z|
  const dr = 1 - (x2 * x1 + y2 * y1);
  const di = -(x2 * y1 - y2 * x1);
  return 2 * Math.atanh(Math.min(Math.hypot(nr, ni) / Math.hypot(dr, di), 1 - 1e-15));
}

/* ================================================================ new games */

function applyView(v) {
  G.room = Int32Array.from(v.room);
  G.doors = Int32Array.from(v.doors);
  G.here = v.here;
  G.toGoalHere = v.to_goal_here;
  G.hint = v.hint;
}

async function newGame() {
  if (G.busy) return;
  G.busy = true;
  $("new").disabled = true;
  say("Building the maze…");
  const args = {
    world: G.world,
    rings: Number($("rings").value),
    algorithm: $("algorithm").value,
    loops: Number($("loops").value),
  };
  let r;
  try {
    r = await call("new_game", args);
  } catch (err) {
    say(`Python failed: ${err.message}`);
    G.busy = false;
    $("new").disabled = false;
    return;
  }
  loadGeometry(r.geometry);
  G.info = r;
  G.goal = r.goal;
  G.shortest = r.shortest;
  G.steps = 0;
  G.h = 0;
  G.needle = 0;
  G.won = false;
  G.trail = [];
  G.visited = new Set();
  G.anim = null;
  $("status").classList.remove("won");
  if (G.world === "plane") {
    G.doors = Int32Array.from(r.doors);
    G.toGoal = Int32Array.from(r.to_goal);
    G.tile = 0;
    G.here = 0;
    G.visited.add(0);
    $("log-note").textContent =
      "Each time you come back to a room you have already passed through, the loop you just walked is checked here. A loop that encloses nothing leaves the compass where it was.";
  } else {
    applyView(r);
    G.tile = 0;
    G.visited.add(G.here);
    $("log-note").textContent =
      "The compass log only runs in the open plane. On a closed surface a loop can also go around one of the holes, and then the turn depends on more than the area inside.";
  }
  // face an open door to start with
  for (let k = 0; k < 7; k++) {
    if ((doorsHere() >> k) & 1) {
      G.h = 2 * k;
      break;
    }
  }
  G.needle = G.h * P7; // the needle starts pointing straight ahead
  G.busy = false;
  $("new").disabled = false;
  drawRoundel();
  updateHud();
  const where = G.world === "plane" ? `${int(r.rooms)} rooms in ${args.rings} rings.` : `${int(r.rooms)} rooms on a closed surface of genus ${r.genus}.`;
  say(`${where} The lantern is ${int(r.shortest)} doors away along the maze.`);
}

function updateHud() {
  $("h-steps").textContent = int(G.steps);
  $("h-short").textContent = int(G.shortest);
  if (G.world === "plane") {
    $("h-where-label").textContent = "Ring";
    $("h-where").textContent = `${G.geom.layer[G.tile]} of ${G.geom.layers}`;
  } else {
    $("h-where-label").textContent = "Room";
    $("h-where").textContent = `${G.here + 1} of ${int(G.info.rooms)}`;
  }
}

function segmented(id, key, after) {
  const box = $(id);
  box.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    for (const x of box.querySelectorAll("button")) x.setAttribute("aria-pressed", String(x === b));
    G[key] = b.dataset.v;
    after();
  });
}
segmented("world", "world", () => {
  $("rings-label").hidden = G.world !== "plane";
  newGame();
});
segmented("model", "model", () => drawRoundel());
$("new").addEventListener("click", newGame);
for (const id of ["show-way", "show-line"]) $(id).addEventListener("change", () => drawRoundel());
new ResizeObserver(debounce(() => drawRoundel(), 60)).observe(roundel);
onThemeChange(() => {
  C = colors();
  drawRoundel();
  drawAll();
});

/* ================================================================ charts */

function frame(ctx, w, h, pad, xr, yr, opt = {}) {
  const lx = (v) => (opt.xlog ? Math.log10(v) : v);
  const ly = (v) => (opt.ylog ? Math.log10(v) : v);
  const X = (v) => pad.l + ((lx(v) - lx(xr[0])) / (lx(xr[1]) - lx(xr[0]))) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - ((ly(v) - ly(yr[0])) / (ly(yr[1]) - ly(yr[0]))) * (h - pad.t - pad.b);
  ctx.strokeStyle = C.rule;
  ctx.fillStyle = C.soft;
  ctx.lineWidth = 1;
  ctx.font = FONT(13);
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of opt.yticks || []) {
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(w - pad.r, Y(v));
    ctx.globalAlpha = 0.5;
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillText(opt.yfmt ? opt.yfmt(v) : String(v), pad.l - 6, Y(v));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of opt.xticks || []) ctx.fillText(opt.xfmt ? opt.xfmt(v) : String(v), X(v), h - pad.b + 6);
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.strokeStyle = C.soft;
  ctx.stroke();
  if (opt.xlabel) ctx.fillText(opt.xlabel, (pad.l + w - pad.r) / 2, h - pad.b + 24);
  if (opt.ylabel) {
    ctx.save();
    ctx.translate(14, (pad.t + h - pad.b) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "middle";
    ctx.fillText(opt.ylabel, 0, 0);
    ctx.restore();
  }
  return { X, Y };
}

function line(ctx, pts, X, Y, col, width = 2.2, dash = []) {
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y))));
  ctx.strokeStyle = col;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.stroke();
  ctx.setLineDash([]);
}
function label(ctx, text, x, y, col, align = "left") {
  ctx.font = FONT(14, 700);
  ctx.fillStyle = col;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
}

let M = null;

function drawEdge() {
  const cv = $("c-edge");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 52, r: 18, t: 18, b: 48 };
  const rows = M.edge_share;
  const { X, Y } = frame(ctx, w, h, pad, [8, 30000], [0, 1], {
    xlog: true, xticks: [10, 100, 1000, 10000], xfmt: int, yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: (v) => `${v * 100}%`,
    xlabel: "rooms in the maze", ylabel: "rooms on the outer ring",
  });
  line(ctx, rows.map((r) => [r.rooms, r.hyperbolic]), X, Y, C.serpentine, 2.6);
  line(ctx, rows.map((r) => [r.rooms, r.flat]), X, Y, C.porphyry, 2.6, [6, 4]);
  for (const r of rows) {
    ctx.fillStyle = C.serpentine;
    ctx.beginPath();
    ctx.arc(X(r.rooms), Y(r.hyperbolic), 3.5, 0, TAU);
    ctx.fill();
  }
  const last = rows[rows.length - 1];
  label(ctx, "hyperbolic", X(last.rooms), Y(last.hyperbolic) - 16, C.serpentine, "right");
  label(ctx, "flat floor", X(last.rooms), Y(last.flat) - 14, C.porphyry, "right");
  ctx.setLineDash([2, 4]);
  ctx.strokeStyle = C.soft;
  ctx.beginPath();
  ctx.moveTo(X(8), Y(0.618));
  ctx.lineTo(X(30000), Y(0.618));
  ctx.stroke();
  ctx.setLineDash([]);
  $("cap-edge").innerHTML =
    `The share settles at <b>1 − 1/φ² = 0.618</b>. On a flat floor of square rooms it falls like 2/radius: ` +
    `<b>${num(last.flat * 100, 1)}%</b> at ${int(last.flat_rooms)} rooms.`;
}

function drawWalk() {
  const cv = $("c-walk");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 56, r: 18, t: 18, b: 48 };
  const door = 2 * M.tiling.r_in;
  const hyp = M.walk.speed.marks.map(([n, d]) => [n, d / door]);
  const flat = hyp.map(([n]) => [n, Math.sqrt(Math.PI * n) / 2]);
  const { X, Y } = frame(ctx, w, h, pad, [1, 4000], [0.5, 2000], {
    xlog: true, ylog: true, xticks: [1, 10, 100, 1000], xfmt: int, yticks: [1, 10, 100, 1000], yfmt: int,
    xlabel: "random steps taken", ylabel: "distance from the start, in rooms",
  });
  line(ctx, hyp, X, Y, C.serpentine, 2.6);
  line(ctx, flat, X, Y, C.porphyry, 2.6, [6, 4]);
  label(ctx, "hyperbolic: grows like n", X(300), Y(hyp.find((r) => r[0] >= 300)[1]) - 18, C.serpentine, "right");
  label(ctx, "flat: grows like √n", X(3000), Y(Math.sqrt(Math.PI * 3000) / 2) + 26, C.porphyry, "right");
  const v = M.walk.speed.speed;
  $("cap-walk").innerHTML =
    `Average over 200 walkers. The hyperbolic walker moves away at <b>${num(v, 3)}</b> per step in distance, ` +
    `<b>${num(v / door, 3)}</b> room widths per step, forever.`;
  const ret = M.walk.exact.return;
  const fr = M.walk.flat_return;
  $("lost-say").innerHTML =
    `Exactly, with every path counted: the chance of being back in the first room after 8 random steps is ` +
    `${num(ret[7] * 100, 2)}% here and ${num(fr[7] * 100, 2)}% on a flat square grid, and the gap widens with every step. ` +
    `Over 4,000 steps the hyperbolic walker ends up about ${int(Math.round(hyp[hyp.length - 1][1]))} rooms away; the flat one, about ${int(Math.round(flat[flat.length - 1][1]))}.`;
}

function drawHol() {
  const cv = $("c-hol");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 56, r: 18, t: 18, b: 48 };
  const pts = M.holonomy.sample.map(([area, turn]) => [deg(area), turn]);
  const xmax = Math.max(200, ...pts.map((p) => Math.abs(p[0])));
  const { X, Y } = frame(ctx, w, h, pad, [-xmax, xmax], [-180, 180], {
    xticks: [-360, -180, 0, 180, 360].filter((v) => Math.abs(v) <= xmax), yticks: [-180, -90, 0, 90, 180],
    xfmt: (v) => `${v}°`, yfmt: (v) => `${v}°`, xlabel: "area inside the loop, in degrees", ylabel: "compass turn",
  });
  // Gauss–Bonnet: turn = −area, wrapped into (−180°, 180°]
  ctx.strokeStyle = C.rule;
  ctx.lineWidth = 6;
  ctx.globalAlpha = 0.6;
  for (let k = -3; k <= 3; k++) {
    const a0 = -180 + 360 * k;
    ctx.beginPath();
    ctx.moveTo(X(Math.max(-xmax, a0)), Y(-Math.max(-xmax, a0) + 360 * k));
    ctx.lineTo(X(Math.min(xmax, a0 + 360)), Y(-Math.min(xmax, a0 + 360) + 360 * k));
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  for (const [x, y] of pts) {
    ctx.beginPath();
    ctx.arc(X(x), Y(y), 3.2, 0, TAU);
    ctx.fillStyle = Math.abs(x) < 1e-9 ? C.soft : C.porphyry;
    ctx.fill();
  }
  const H = M.holonomy;
  $("cap-hol").innerHTML =
    `${int(pts.length)} of ${int(H.loops)} random loops. Every one sits on the grey line, turn = −area. ` +
    `Largest gap over all ${int(H.loops)}: <b>${sci(H.needle_vs_area)}</b> radians.`;
  $("hol-say").innerHTML =
    `Python works out the turn two ways for every loop. One follows the bookkeeping the game uses at each door. ` +
    `The other composes the actual sliding Möbius maps and compares the result with the room's own map at the end. ` +
    `It counts the area separately, as the number of tiling corners the loop winds around times π/7. ` +
    `The two turns agree to ${sci(H.rule_vs_composed)} and match the area to ${sci(H.needle_vs_area)}.`;
}

function fillTables() {
  const ms = M.mazes;
  const name = { wilson: "Uniform (Wilson)", backtracker: "Long corridors (backtracker)", kruskal: "Short dead ends (Kruskal)" };
  $("t-maze").innerHTML =
    `<thead><tr><th>maze</th><th>floor</th><th class="num">dead ends</th><th class="num">junctions</th>` +
    `<th class="num">doors to the rim</th><th class="num">rings to the rim</th><th class="num">ratio</th></tr></thead><tbody>` +
    ms.map((r) => `<tr class="${r.world === "hyperbolic" ? "hyper" : ""}"><td>${name[r.algorithm]}</td><td>${r.world}, ${int(r.rooms)} rooms</td>` +
      `<td class="num">${num(r.dead_ends * 100, 0)}%</td><td class="num">${num(r.junctions * 100, 0)}%</td>` +
      `<td class="num">${num(r.to_ring_mean, 1)}</td><td class="num">${num(r.radius, 1)}</td><td class="num">${num(r.stretch, 1)}×</td></tr>`).join("") +
    `</tbody>`;
  const s = M.surfaces;
  const nm = { 7: "Klein quartic", 13: "Genus 14", 29: "Genus 146" };
  $("t-surf").innerHTML =
    `<thead><tr><th>world</th><th class="num">p</th><th class="num">rooms</th><th class="num">doors</th><th class="num">corners</th>` +
    `<th class="num">genus</th><th class="num">symmetries</th></tr></thead><tbody>` +
    s.map((r) => `<tr><td>${nm[r.p]}</td><td class="num">${r.p}</td><td class="num">${int(r.F)}</td><td class="num">${int(r.E)}</td>` +
      `<td class="num">${int(r.V)}</td><td class="num">${r.genus}</td><td class="num">${int(r.symmetries)} = 84 × ${r.genus - 1}</td></tr>`).join("") +
    `</tbody>`;
  $("cap-surf").textContent = "Rooms, doors and corners are counted from the room graph, and the genus follows from them: 2 − 2g = corners − doors + rooms.";
  const d = M.drift;
  const pick = [0, 6, 12, 18, d.length - 1].map((i) => d[Math.min(i, d.length - 1)]);
  $("t-drift").innerHTML =
    `<thead><tr><th class="num">steps</th><th class="num">|a|² − |b|² − 1</th><th class="num">error in position</th><th class="num">error in distance</th></tr></thead><tbody>` +
    pick.map((r) => `<tr><td class="num">${int(r[0])}</td><td class="num">${sci(r[1])}</td><td class="num">${sci(r[2])}</td><td class="num">${sci(r[4])}</td></tr>`).join("") +
    `</tbody>`;
  const last = d[d.length - 1];
  $("num-say").innerHTML =
    `The game never piles one step's map onto the last. After each step it reads the new room's stored map, so ` +
    `errors cannot build up. To see what that avoids, the analysis walked ${int(last[0])} random steps the other ` +
    `way, composing every step onto the camera. The table shows how far that drifts from the stored maps. ` +
    `It stays small, ${sci(last[4])} in hyperbolic distance after ${int(last[0])} steps, because matrices of this form ` +
    `are well conditioned near the walker. Nothing here comes near the limits of double precision, and the ` +
    `stored maps keep it that way however long you walk.`;
  const g = M.growth;
  const sh = M.edge_share;
  const six = sh.find((r) => r.layers === 6);
  $("edge-say").innerHTML =
    `So most rooms are always on the edge. In the 6-ring maze ${num(six.hyperbolic * 100, 0)}% of the ` +
    `${int(six.rooms)} rooms are in the outer ring. A flat disk of the same size has ${num(six.flat * 100, 0)}% on its edge. ` +
    `Python checks the counts up to ${int(g.counts[g.counts.length - 1])} rooms in ring ${g.counts.length - 1}.`;
}

/* ================================================================ the triangle explainer */

const tri = { pts: [[0.55, -0.1], [-0.35, 0.5], [-0.3, -0.55]], drag: -1 };
const triCv = $("c-tri");

function triGeom() {
  const { width: w, height: h } = triCv.getBoundingClientRect();
  const R = Math.min(w, h) / 2 - 10;
  return { cx: w / 2, cy: h / 2, R };
}

function drawTri(result) {
  const { ctx, width: w, height: h } = fitCanvas(triCv);
  const { cx, cy, R } = triGeom();
  ctx.clearRect(0, 0, w, h);
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, TAU);
  ctx.fillStyle = C.marble;
  ctx.fill();
  ctx.strokeStyle = C.slate;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  const P = tri.pts.map(([x, y]) => [cx + R * x, cy - R * y]);
  const saved = { ...view };
  Object.assign(view, { cx, cy, R });
  const model = G.model;
  G.model = "poincare";
  // the straight chords, for contrast
  ctx.beginPath();
  P.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.setLineDash([4, 5]);
  ctx.strokeStyle = C.rule;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.setLineDash([]);
  // the geodesic triangle
  ctx.beginPath();
  ctx.moveTo(P[0][0], P[0][1]);
  for (let i = 0; i < 3; i++) geodesicTo(ctx, P[i][0], P[i][1], P[(i + 1) % 3][0], P[(i + 1) % 3][1]);
  ctx.closePath();
  ctx.fillStyle = mixColor(C.serpentineSoft, C.marble, 0.2);
  ctx.fill();
  ctx.strokeStyle = C.serpentine;
  ctx.lineWidth = 2.5;
  ctx.stroke();
  G.model = model;
  Object.assign(view, saved);
  P.forEach(([x, y], i) => {
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, TAU);
    ctx.fillStyle = C.giallo;
    ctx.fill();
    ctx.strokeStyle = C.slate;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (result) {
      ctx.font = FONT(15, 700);
      ctx.fillStyle = C.ink;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const ox = x - cx;
      const oy = y - cy;
      const L = Math.hypot(ox, oy) || 1;
      ctx.fillText(`${num(deg(result.angles[i]), 1)}°`, x + (ox / L) * 30, y + (oy / L) * 26);
    }
  });
  if (result) {
    const sum = result.angles.reduce((a, b) => a + b, 0);
    $("cap-tri").innerHTML =
      `Angles add up to <b>${num(deg(sum), 1)}°</b>, short of 180° by ${num(deg(Math.PI - sum), 1)}°. ` +
      `Area from the angles: <b>${num(result.gauss_bonnet, 6)}</b>. Area by integration: <b>${num(result.integrated, 6)}</b>. ` +
      `Sides ${result.sides.map((s) => num(s, 2)).join(", ")}. The dashed lines are the straight chords, which are not the shortest paths here.`;
  }
}

const askTri = (() => {
  let busy = false;
  let again = false;
  return async function ask() {
    if (busy) {
      again = true;
      return;
    }
    busy = true;
    try {
      const r = await call("triangle", { points: tri.pts });
      tri.last = r;
      drawTri(r);
    } catch (e) {
      $("cap-tri").textContent = `Python failed: ${e.message}`;
    }
    busy = false;
    if (again) {
      again = false;
      ask();
    }
  };
})();

triCv.addEventListener("pointerdown", (e) => {
  const rect = triCv.getBoundingClientRect();
  const { cx, cy, R } = triGeom();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  let best = -1;
  let bd = 26;
  tri.pts.forEach(([px, py], i) => {
    const d = Math.hypot(cx + R * px - x, cy - R * py - y);
    if (d < bd) {
      bd = d;
      best = i;
    }
  });
  if (best >= 0) {
    tri.drag = best;
    triCv.setPointerCapture(e.pointerId);
  }
});
triCv.addEventListener("pointermove", (e) => {
  if (tri.drag < 0) return;
  const rect = triCv.getBoundingClientRect();
  const { cx, cy, R } = triGeom();
  let x = (e.clientX - rect.left - cx) / R;
  let y = -(e.clientY - rect.top - cy) / R;
  const r = Math.hypot(x, y);
  if (r > 0.985) {
    x *= 0.985 / r;
    y *= 0.985 / r;
  }
  tri.pts[tri.drag] = [x, y];
  drawTri(null);
  askTri();
});
triCv.addEventListener("pointerup", () => (tri.drag = -1));

/* ================================================================ start */

function drawAll() {
  if (!M) return;
  drawEdge();
  drawWalk();
  drawHol();
  drawTri(tri.last || null);
}

async function start() {
  M = await metricsP;
  fillTables();
  drawAll();
  new ResizeObserver(debounce(drawAll, 80)).observe(document.querySelector("main"));
  await runtime.ready;
  $("new").disabled = false;
  await newGame();
  askTri();
}
start();
