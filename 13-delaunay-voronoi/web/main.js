import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, hexToRgb, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = [
  "geom/__init__.py", "geom/predicates.py", "geom/hull.py", "geom/delaunay.py", "geom/voronoi.py",
  "geom/sampling.py", "geom/flips.py", "geom/terrain.py", "web/__init__.py", "web/bridge.py", "data/terrain.npz",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every shape on the page is computed in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const reducedMotion = prefersReducedMotion();
const thousands = (n) => Math.round(n).toLocaleString("en-US");
const minus = (s) => String(s).replace(/-/g, "−");

const theme = () => ({
  stone: cssColor("--stone"), surface: cssColor("--surface"), ink: cssColor("--ink"), soft: cssColor("--ink-soft"),
  faint: cssColor("--ink-faint"), rule: cssColor("--rule"), lead: cssColor("--lead"), came: cssColor("--came"),
  gold: cssColor("--gold"), cobalt: cssColor("--cobalt"), ruby: cssColor("--ruby"), amber: cssColor("--amber"),
  emerald: cssColor("--emerald"), violet: cssColor("--violet"), rose: cssColor("--rose"), pale: cssColor("--pale"),
  light: parseFloat(cssColor("--glass-light")) || 0.25,
});
let T = theme();
const palette = () => [T.cobalt, T.ruby, T.amber, T.emerald, T.violet, T.rose, T.pale];
const MONO = (size = 11) => `${size}px "Red Hat Mono", ui-monospace, Menlo, monospace`;
const rgba = (hex, a) => {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
};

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

function bytes(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

function niceTicks(lo, hi, count = 5) {
  const span = hi - lo || 1;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

/** Axes on a chart canvas; returns the context and scale functions. */
function frame(canvas, { x, y, pad = {}, xLabel = "", yLabel = "", xFmt = String, yFmt = String, logY = false }) {
  const { ctx, width, height } = fitCanvas(canvas);
  const P = { l: 46, r: 14, t: 12, b: 34, ...pad };
  ctx.clearRect(0, 0, width, height);
  const ly = (v) => (logY ? Math.log10(v) : v);
  const X = (v) => P.l + ((v - x[0]) / (x[1] - x[0] || 1)) * (width - P.l - P.r);
  const Y = (v) => height - P.b - ((ly(v) - ly(y[0])) / (ly(y[1]) - ly(y[0]) || 1)) * (height - P.t - P.b);
  ctx.font = MONO(10);
  ctx.strokeStyle = T.rule;
  ctx.fillStyle = T.faint;
  ctx.lineWidth = 1;
  const yt = logY ? niceLog(y[0], y[1]) : niceTicks(y[0], y[1], 4);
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
  return { ctx, X, Y, width, height, P };
}

function niceLog(a, b) {
  const out = [];
  for (let e = Math.ceil(Math.log10(a)); e <= Math.floor(Math.log10(b)); e++) out.push(10 ** e);
  return out;
}

function line(ctx, xs, ys, X, Y, color, width = 1.6, dash = []) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(ys[i])) : ctx.moveTo(X(x), Y(ys[i]))));
  ctx.stroke();
  ctx.restore();
}

function legend(ctx, items, x, y) {
  ctx.save();
  ctx.font = MONO(10);
  const w = Math.max(...items.map(([t]) => ctx.measureText(t).width)) + 34;
  ctx.fillStyle = rgba(T.surface, 0.9);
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

/** Fill a polygon (flat [x0, y0, x1, y1, ...] in page units) as a piece of glass. */
function glass(ctx, pts, color, map, light = T.light) {
  if (pts.length < 6) return;
  ctx.beginPath();
  for (let i = 0; i < pts.length; i += 2) {
    const [x, y] = map(pts[i], pts[i + 1]);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  // Light through the glass: brighter towards one corner of the piece, as if lit from the upper left.
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < pts.length; i += 2) {
    const [x, y] = map(pts[i], pts[i + 1]);
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  const g = ctx.createLinearGradient(x0, y0, x1, y1);
  g.addColorStop(0, `rgba(255,255,255,${light})`);
  g.addColorStop(0.55, "rgba(255,255,255,0)");
  g.addColorStop(1, `rgba(0,0,0,${light * 0.6})`);
  ctx.fillStyle = g;
  ctx.fill();
}

function leadPath(ctx, width) {
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.strokeStyle = T.lead;
  ctx.lineWidth = width;
  ctx.stroke();
  ctx.strokeStyle = T.came;
  ctx.lineWidth = Math.max(1, width * 0.28);
  ctx.stroke();
}

// ---------------------------------------------------------------------------------------------- the window

const ASPECT = 1.23;
const SPRING = Math.sqrt(3) / 2;
const W = { pts: [], colours: null, result: null, hover: null, drag: -1, relaxing: false, token: 0 };

function windowGeometry() {
  const c = $("window");
  const { width, height } = c.getBoundingClientRect();
  const m = 14;
  const s = Math.min((width - 2 * m) / 1, (height - 2 * m) / ASPECT);
  const ox = (width - s) / 2;
  const oy = (height - s * ASPECT) / 2;
  return { s, ox, oy, map: (x, y) => [ox + x * s, oy + y * s], inv: (px, py) => [(px - ox) / s, (py - oy) / s] };
}

function archPath(ctx, g) {
  const [ax, ay] = g.map(0, ASPECT);
  ctx.beginPath();
  ctx.moveTo(ax, ay);
  const [lx, ly] = g.map(0, SPRING);
  ctx.lineTo(lx, ly);
  const [cR, cy] = g.map(1, SPRING);
  ctx.arc(cR, cy, g.s, Math.PI, (4 * Math.PI) / 3);
  const [cL] = g.map(0, SPRING);
  ctx.arc(cL, cy, g.s, (5 * Math.PI) / 3, 2 * Math.PI);
  const [bx, by] = g.map(1, ASPECT);
  ctx.lineTo(bx, by);
  ctx.closePath();
}

function insideArch(x, y) {
  if (x < 0 || x > 1 || y > ASPECT) return false;
  if (y >= SPRING) return true;
  return Math.hypot(x - 1, y - SPRING) <= 1 && Math.hypot(x, y - SPRING) <= 1;
}

function drawWindow() {
  const c = $("window");
  const { ctx, width, height } = fitCanvas(c);
  const g = windowGeometry();
  ctx.clearRect(0, 0, width, height);
  // Stone surround.
  ctx.save();
  archPath(ctx, g);
  ctx.lineWidth = 22;
  ctx.strokeStyle = T.rule;
  ctx.stroke();
  ctx.restore();
  ctx.save();
  archPath(ctx, g);
  ctx.fillStyle = T.lead;
  ctx.fill();
  ctx.clip();
  const r = W.result;
  const cols = palette();
  if (r) {
    r.cells.forEach((poly, i) => glass(ctx, poly, cols[r.colours[i] % cols.length], g.map));
    ctx.beginPath();
    r.cells.forEach((poly) => {
      for (let i = 0; i < poly.length; i += 2) {
        const [x, y] = g.map(poly[i], poly[i + 1]);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      if (poly.length) ctx.closePath();
    });
    leadPath(ctx, Math.max(3, g.s / 90));
    if ($("w-tri").checked && r.triangles.length) {
      ctx.beginPath();
      for (let k = 0; k < r.triangles.length; k += 3) {
        const [a, b, cc] = [r.triangles[k], r.triangles[k + 1], r.triangles[k + 2]];
        const pa = g.map(...W.pts[a]), pb = g.map(...W.pts[b]), pc = g.map(...W.pts[cc]);
        ctx.moveTo(...pa);
        ctx.lineTo(...pb);
        ctx.lineTo(...pc);
        ctx.closePath();
      }
      ctx.strokeStyle = rgba(T.gold, 0.85);
      ctx.lineWidth = 1.1;
      ctx.stroke();
    }
    const h = W.hover;
    if (h != null && $("w-circles").checked && r.centres) {
      const [cx, cy] = g.map(r.centres[2 * h], r.centres[2 * h + 1]);
      ctx.beginPath();
      ctx.arc(cx, cy, r.radii[h] * g.s, 0, 2 * Math.PI);
      ctx.fillStyle = rgba(T.pale, 0.18);
      ctx.fill();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = T.gold;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.setLineDash([]);
      const k = 3 * h;
      ctx.beginPath();
      [r.triangles[k], r.triangles[k + 1], r.triangles[k + 2]].forEach((v, i) => {
        const p = g.map(...W.pts[v]);
        i ? ctx.lineTo(...p) : ctx.moveTo(...p);
      });
      ctx.closePath();
      ctx.strokeStyle = T.gold;
      ctx.lineWidth = 2.4;
      ctx.stroke();
    }
  }
  ctx.fillStyle = T.lead;
  for (const [x, y] of W.pts) {
    const [px, py] = g.map(x, y);
    ctx.beginPath();
    ctx.arc(px, py, 3.2, 0, 2 * Math.PI);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(px, py, 1.6, 0, 2 * Math.PI);
    ctx.fillStyle = T.gold;
    ctx.fill();
    ctx.fillStyle = T.lead;
  }
  ctx.restore();
  ctx.save();
  archPath(ctx, g);
  ctx.lineWidth = Math.max(6, g.s / 45);
  ctx.strokeStyle = T.lead;
  ctx.stroke();
  ctx.restore();
}

const computeWindow = latest(
  "window",
  (r) => {
    W.result = r;
    W.colours = r.colours;
    $("w-sites").textContent = thousands(W.pts.length);
    $("w-tris").textContent = thousands(r.triangles.length / 3);
    $("w-euler").textContent = W.pts.length >= 3 ? `${r.V} − ${r.E} + ${r.F} = ${r.V - r.E + r.F}` : "–";
    $("w-ms").textContent = `${formatNumber(r.ms, 3)} ms`;
    drawWindow();
  },
);

function updateWindow() {
  computeWindow({ points: W.pts, previous: W.colours, circles: $("w-circles").checked, aspect: ASPECT });
}

function scatterWindow(n = 60) {
  const pts = [];
  while (pts.length < n) {
    const x = 0.02 + Math.random() * 0.96;
    const y = 0.02 + Math.random() * (ASPECT - 0.04);
    if (insideArch(x, y)) pts.push([x, y]);
  }
  W.pts = pts;
  W.colours = null;
  updateWindow();
}

async function relaxWindow() {
  const token = ++W.token;
  const btn = $("w-relax");
  btn.disabled = true;
  for (let it = 0; it < 60 && token === W.token; it++) {
    const r = await runtime.call("relax", { points: W.pts, iterations: 1, aspect: ASPECT });
    if (token !== W.token) break;
    W.pts = [];
    for (let i = 0; i < r.points.length; i += 2) W.pts.push([r.points[i], r.points[i + 1]]);
    updateWindow();
    $("w-note").textContent = `Step ${it + 1}: the sites moved at most ${formatNumber(r.moved * 1000, 2)} thousandths of the window's width.`;
    if (r.moved < 1.5e-3) break;
    if (!reducedMotion) await new Promise((res) => setTimeout(res, 30));
  }
  btn.disabled = false;
}

function pickSite(px, py) {
  const g = windowGeometry();
  let best = -1, bestD = 12;
  W.pts.forEach(([x, y], i) => {
    const [qx, qy] = g.map(x, y);
    const d = Math.hypot(qx - px, qy - py);
    if (d < bestD) {
      bestD = d;
      best = i;
    }
  });
  return best;
}

function hoverTriangle(x, y) {
  const r = W.result;
  if (!r) return null;
  const t = r.triangles;
  for (let k = 0; k < t.length; k += 3) {
    const [a, b, c] = [W.pts[t[k]], W.pts[t[k + 1]], W.pts[t[k + 2]]];
    const s1 = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    const s2 = (c[0] - b[0]) * (y - b[1]) - (c[1] - b[1]) * (x - b[0]);
    const s3 = (a[0] - c[0]) * (y - c[1]) - (a[1] - c[1]) * (x - c[0]);
    if ((s1 >= 0 && s2 >= 0 && s3 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0)) return k / 3;
  }
  return null;
}

function setupWindow() {
  const c = $("window");
  const local = (e) => {
    const b = c.getBoundingClientRect();
    return [e.clientX - b.left, e.clientY - b.top];
  };
  c.addEventListener("pointerdown", (e) => {
    if (e.button === 2) return;
    W.token++;
    const [px, py] = local(e);
    let i = pickSite(px, py);
    if (i < 0) {
      const [x, y] = windowGeometry().inv(px, py);
      if (!insideArch(x, y)) return;
      W.pts.push([x, y]);
      i = W.pts.length - 1;
      updateWindow();
    }
    W.drag = i;
    c.setPointerCapture(e.pointerId);
  });
  c.addEventListener("pointermove", (e) => {
    const [px, py] = local(e);
    const [x, y] = windowGeometry().inv(px, py);
    if (W.drag >= 0) {
      if (insideArch(x, y)) {
        W.pts[W.drag] = [x, y];
        updateWindow();
      }
      return;
    }
    const h = hoverTriangle(x, y);
    if (h !== W.hover) {
      W.hover = h;
      if ($("w-circles").checked) drawWindow();
    }
  });
  const end = () => (W.drag = -1);
  c.addEventListener("pointerup", end);
  c.addEventListener("pointercancel", end);
  c.addEventListener("pointerleave", () => {
    W.hover = null;
    drawWindow();
  });
  c.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    const [px, py] = local(e);
    const i = pickSite(px, py);
    if (i >= 0) {
      W.pts.splice(i, 1);
      if (W.colours) W.colours.splice(i, 1);
      updateWindow();
    }
  });
  $("w-scatter").addEventListener("click", () => {
    W.token++;
    scatterWindow(60);
  });
  $("w-relax").addEventListener("click", relaxWindow);
  $("w-clear").addEventListener("click", () => {
    W.token++;
    W.pts = [];
    W.colours = null;
    updateWindow();
  });
  $("w-tri").addEventListener("change", drawWindow);
  $("w-circles").addEventListener("change", updateWindow);
}

// ---------------------------------------------------------------------------------------------- predicates

let kettnerData = null;
const computeKettner = latest("kettner", (r) => {
  kettnerData = r;
  drawKettner();
  $("k-reading").textContent =
    r.wrong === 0
      ? `Exact: all ${thousands(r.size * r.size)} signs right, collinear exactly on the diagonal.`
      : `Floating point: ${thousands(r.wrong)} of ${thousands(r.size * r.size)} signs wrong, ${thousands(r.opposite)} of them pointing the opposite way.`;
});

function drawKettner() {
  const r = kettnerData;
  const c = $("kettner");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  if (!r) return;
  const n = r.size;
  const g = bytes(r.grid);
  const img = new ImageData(n, n);
  const cols = [hexToRgb(T.cobalt), hexToRgb(T.pale), hexToRgb(T.amber)];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const v = g[j * n + i];
      const [rr, gg, bb] = cols[v];
      const k = 4 * ((n - 1 - j) * n + i); // j grows upward
      img.data[k] = rr;
      img.data[k + 1] = gg;
      img.data[k + 2] = bb;
      img.data[k + 3] = 255;
    }
  }
  const off = new OffscreenCanvas(n, n);
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(off, 0, 0, width, height);
}

async function fillTrials() {
  const m = await metricsP;
  const body = $("trials-table").querySelector("tbody");
  body.innerHTML = "";
  const names = { line: "Within a few ulps of a line", circle: "Rounded onto a circle", grid: "Grid nudged by one ulp" };
  for (const kind of ["line", "circle", "grid"]) {
    for (const arith of ["float", "exact"]) {
      const r = m.failures[kind][arith];
      const tr = document.createElement("tr");
      tr.className = arith;
      tr.dataset.kind = kind;
      tr.dataset.arith = arith;
      const cells = [arith === "float" ? names[kind] : "", arith === "float" ? "floating point" : "exact",
        r.crashed, r.overlapping, r.not_delaunay, r.correct];
      cells.forEach((v, i) => {
        const td = document.createElement("td");
        td.textContent = typeof v === "number" ? thousands(v) : v;
        if (i >= 2) td.className = "num" + (i < 5 && v > 0 ? " bad" : "");
        tr.appendChild(td);
      });
      body.appendChild(tr);
    }
  }
}

async function runTrials() {
  const btn = $("trials-run");
  btn.disabled = true;
  const seed = 1000 + Math.floor(Math.random() * 1e6);
  const rows = [...$("trials-table").querySelectorAll("tbody tr")];
  for (const tr of rows) {
    $("trials-status").textContent = "Working…";
    const r = await runtime.call("trials", { kind: tr.dataset.kind, exact: tr.dataset.arith === "exact", count: 50, seed });
    const tds = tr.querySelectorAll("td");
    [r.crashed, r.overlapping, r.not_delaunay, r.correct].forEach((v, i) => {
      tds[i + 2].textContent = thousands(v);
      tds[i + 2].className = "num" + (i < 3 && v > 0 ? " bad" : "");
    });
  }
  $("trials-status").textContent = "The table now shows 50 fresh inputs per row.";
  btn.disabled = false;
}

// ---------------------------------------------------------------------------------------------- flips

const F = { pts: [], states: null, k: 0, playing: false, data: null, token: 0 };

function flipStates(data) {
  // Apply the flips one at a time; keep the triangle list and the last flipped edge.
  const tris = [];
  for (let i = 0; i < data.sweep.length; i += 3) tris.push([data.sweep[i], data.sweep[i + 1], data.sweep[i + 2]]);
  const key = (t) => [...t].sort((a, b) => a - b).join(",");
  const index = new Map(tris.map((t, i) => [key(t), i]));
  const ops = [];
  for (let i = 0; i < data.flips.length; i += 4) {
    const [a, b, c, d] = data.flips.slice(i, i + 4);
    const t = index.get(key([a, b, c]));
    const s = index.get(key([a, b, d]));
    ops.push({ t, s, before: [tris[t], tris[s]], after: [[a, d, c], [d, b, c]], edge: [c, d] });
    index.delete(key([a, b, c]));
    index.delete(key([a, b, d]));
    tris[t] = [a, d, c];
    tris[s] = [d, b, c];
    index.set(key(tris[t]), t);
    index.set(key(tris[s]), s);
  }
  const start = [];
  for (let i = 0; i < data.sweep.length; i += 3) start.push([data.sweep[i], data.sweep[i + 1], data.sweep[i + 2]]);
  return { start, ops };
}

function trianglesAt(k) {
  const tris = F.states.start.map((t) => t.slice());
  for (let i = 0; i < k; i++) {
    const op = F.states.ops[i];
    tris[op.t] = op.after[0];
    tris[op.s] = op.after[1];
  }
  return tris;
}

function angleOf(a, b, c) {
  const ux = b[0] - a[0], uy = b[1] - a[1], vx = c[0] - a[0], vy = c[1] - a[1];
  return (Math.atan2(Math.abs(ux * vy - uy * vx), ux * vx + uy * vy) * 180) / Math.PI;
}

function drawFlips() {
  const c = $("flips");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  if (!F.states) return;
  const m = 10;
  const s = Math.min(width, height) - 2 * m;
  const map = ([x, y]) => [m + x * s, m + y * s];
  const tris = trianglesAt(F.k);
  for (const t of tris) {
    const [a, b, cc] = t.map((i) => F.pts[i]);
    const q = Math.min(angleOf(a, b, cc), angleOf(b, cc, a), angleOf(cc, a, b));
    const col = q < 10 ? T.ruby : q < 25 ? T.amber : q < 40 ? T.emerald : T.cobalt;
    glass(ctx, [...a, ...b, ...cc], col, (x, y) => [m + x * s, m + y * s]);
  }
  ctx.beginPath();
  for (const t of tris) {
    const [pa, pb, pc] = t.map((i) => map(F.pts[i]));
    ctx.moveTo(...pa);
    ctx.lineTo(...pb);
    ctx.lineTo(...pc);
    ctx.closePath();
  }
  leadPath(ctx, 2.6);
  if (F.k > 0) {
    const op = F.states.ops[F.k - 1];
    ctx.beginPath();
    ctx.moveTo(...map(F.pts[op.edge[0]]));
    ctx.lineTo(...map(F.pts[op.edge[1]]));
    ctx.strokeStyle = T.gold;
    ctx.lineWidth = 3;
    ctx.stroke();
  }
  const total = F.states.ops.length;
  const ang = F.data.min_angle[F.k];
  $("flip-caption").textContent = `Flip ${thousands(F.k)} of ${thousands(total)}. Smallest angle ${formatNumber(ang, 3)}°. ` +
    `Ruby triangles have an angle under 10°, amber under 25°, green under 40°.`;
  drawFlipChart();
}

function drawFlipChart() {
  const d = F.data;
  const n = d.min_angle.length - 1;
  const top = Math.max(30, Math.ceil(d.delaunay_min_angle / 10) * 10 + 5);
  const { ctx, X, Y } = frame($("f-chart"), {
    x: [0, Math.max(1, n)], y: [0, top], xLabel: "flips", yLabel: "smallest angle (°)", xFmt: thousands,
  });
  const xs = d.min_angle.map((_, i) => i);
  line(ctx, [0, n], [d.delaunay_min_angle, d.delaunay_min_angle], X, Y, T.cobalt, 1.2, [5, 4]);
  line(ctx, xs.slice(0, F.k + 1), d.min_angle.slice(0, F.k + 1), X, Y, T.ruby, 1.8);
  ctx.fillStyle = T.ruby;
  ctx.beginPath();
  ctx.arc(X(F.k), Y(d.min_angle[F.k]), 3.5, 0, 2 * Math.PI);
  ctx.fill();
  legend(ctx, [["after each flip", T.ruby], ["Delaunay (Bowyer–Watson)", T.cobalt, [5, 4]]], X(0) + 10, 14);
}

async function newFlips() {
  F.token++;
  F.playing = false;
  $("f-play").textContent = "Play";
  const sc = await runtime.call("scatter", { kind: "disk", n: 75, seed: Math.floor(Math.random() * 1e6) });
  F.pts = [];
  for (let i = 0; i < sc.points.length; i += 2) F.pts.push([sc.points[i], sc.points[i + 1]]);
  F.data = await runtime.call("flips", { points: F.pts });
  F.states = flipStates(F.data);
  F.k = 0;
  drawFlips();
}

async function playFlips() {
  if (!F.states) return;
  if (F.playing) {
    F.playing = false;
    $("f-play").textContent = "Play";
    return;
  }
  if (F.k >= F.states.ops.length) F.k = 0;
  F.playing = true;
  $("f-play").textContent = "Pause";
  const token = ++F.token;
  const per = Math.max(1, Math.round(F.states.ops.length / 240));
  while (F.playing && token === F.token && F.k < F.states.ops.length) {
    F.k = Math.min(F.states.ops.length, F.k + per);
    drawFlips();
    await new Promise((res) => setTimeout(res, reducedMotion ? 0 : 33));
  }
  F.playing = false;
  $("f-play").textContent = "Play";
}

// ---------------------------------------------------------------------------------------------- terrain

const TR = { mesh: null, shade: null, yaw: -0.5, tilt: 0.62, drag: null };

const sliderToCount = (v) => Math.round(20 * Math.pow(3000 / 20, v / 1000));

const computeTerrain = latest("terrain_mesh", (r) => {
  TR.mesh = r;
  $("t-rms").textContent = `${formatNumber(r.rms, 3)} m`;
  $("t-max").textContent = `${formatNumber(r.max, 3)} m`;
  $("t-grid").textContent = `${formatNumber(r.grid_rms, 3)} m RMS`;
  drawTerrain();
  drawTerrainMap();
});

function elevationColour(t) {
  // Low slopes in green glass, mid in amber, the summit pale.
  const stops = [[0, T.emerald], [0.55, T.amber], [1, T.pale]];
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const f = (t - stops[i - 1][0]) / (stops[i][0] - stops[i - 1][0]);
      const a = hexToRgb(stops[i - 1][1]), b = hexToRgb(stops[i][1]);
      return a.map((v, k) => v + (b[k] - v) * f);
    }
  }
  return hexToRgb(stops[stops.length - 1][1]);
}

function drawTerrain() {
  const r = TR.mesh;
  const c = $("t3d");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  if (!r || !TR.shade) return;
  const mpp = TR.shade.metres;
  const [zlo, zhi] = TR.shade.elevation;
  const ex = 1.4;
  const n = r.x.length;
  const cy = Math.cos(TR.yaw), sy = Math.sin(TR.yaw);
  const ct = Math.cos(TR.tilt), st = Math.sin(TR.tilt);
  const P = new Float64Array(3 * n);
  const scr = new Float64Array(2 * n);
  const half = 128 * mpp;
  const scale = Math.min(width / (2.9 * half), height / (2.2 * half));
  for (let i = 0; i < n; i++) {
    const X = r.x[i] * mpp - half, Y = r.y[i] * mpp - half, Z = (r.z[i] - zlo) * ex;
    const xr = cy * X - sy * Y, yr = sy * X + cy * Y;
    P[3 * i] = X; P[3 * i + 1] = Y; P[3 * i + 2] = Z;
    scr[2 * i] = width / 2 + xr * scale;
    scr[2 * i + 1] = height * 0.56 + (yr * st - (Z - 700) * ct) * scale;
  }
  const t = r.triangles;
  const m = t.length / 3;
  const order = new Array(m);
  const depth = new Float64Array(m);
  for (let k = 0; k < m; k++) {
    let d = 0;
    for (let j = 0; j < 3; j++) {
      const v = t[3 * k + j];
      const X = P[3 * v], Y = P[3 * v + 1], Z = P[3 * v + 2];
      d += (sy * X + cy * Y) * ct + Z * st;
    }
    depth[k] = d;
    order[k] = k;
  }
  order.sort((a, b) => depth[a] - depth[b]);
  const L = [-0.55, -0.55, 0.63];
  const edges = m < 2600;
  for (const k of order) {
    const a = t[3 * k], b = t[3 * k + 1], cc = t[3 * k + 2];
    const ux = P[3 * b] - P[3 * a], uy = P[3 * b + 1] - P[3 * a + 1], uz = P[3 * b + 2] - P[3 * a + 2];
    const vx = P[3 * cc] - P[3 * a], vy = P[3 * cc + 1] - P[3 * a + 1], vz = P[3 * cc + 2] - P[3 * a + 2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
    const len = Math.hypot(nx, ny, nz) || 1;
    // Scene axes: x east, y south (rows grow southward), z up. L points towards a north-west sun.
    const lit = Math.max(0, (nx * L[0] + ny * L[1] + nz * L[2]) / len);
    const zt = ((P[3 * a + 2] + P[3 * b + 2] + P[3 * cc + 2]) / 3 / ex) / (zhi - zlo);
    const base = elevationColour(Math.min(1, Math.max(0, zt)));
    const f = 0.35 + 0.75 * lit;
    const col = `rgb(${base.map((v) => Math.min(255, Math.round(v * f))).join(",")})`;
    ctx.beginPath();
    ctx.moveTo(scr[2 * a], scr[2 * a + 1]);
    ctx.lineTo(scr[2 * b], scr[2 * b + 1]);
    ctx.lineTo(scr[2 * cc], scr[2 * cc + 1]);
    ctx.closePath();
    ctx.fillStyle = col;
    ctx.fill();
    ctx.strokeStyle = edges ? rgba(T.lead, 0.55) : col;
    ctx.lineWidth = edges ? 0.6 : 0.5;
    ctx.stroke();
  }
  ctx.font = MONO(10);
  ctx.fillStyle = T.faint;
  ctx.textAlign = "left";
  ctx.fillText(`Relief ×${ex}. North is ${Math.cos(TR.yaw) > 0 ? "away from you" : "towards you"}.`, 10, height - 12);
}

function drawTerrainMap() {
  const c = $("t2d");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  if (!TR.shade || !TR.mesh) return;
  const n = TR.shade.size;
  const img = new ImageData(n, n);
  const showErr = $("t-err").checked;
  const sh = TR.shadeBytes;
  const er = showErr ? bytes(TR.mesh.error) : null;
  const red = hexToRgb(T.ruby), blue = hexToRgb(T.cobalt), mid = hexToRgb(T.surface);
  for (let i = 0; i < n * n; i++) {
    let rgb;
    if (showErr) {
      const v = (er[i] - 128) / 127;
      const tgt = v > 0 ? red : blue;
      const a = Math.min(1, Math.abs(v));
      rgb = mid.map((m0, k) => m0 + (tgt[k] - m0) * a);
    } else {
      const v = sh[i];
      rgb = [v, v, v];
    }
    img.data[4 * i] = rgb[0];
    img.data[4 * i + 1] = rgb[1];
    img.data[4 * i + 2] = rgb[2];
    img.data[4 * i + 3] = 255;
  }
  const off = new OffscreenCanvas(n, n);
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.drawImage(off, 0, 0, width, height);
  const r = TR.mesh;
  const s = width / (n - 1);
  ctx.beginPath();
  for (let k = 0; k < r.triangles.length; k += 3) {
    const [a, b, cc] = [r.triangles[k], r.triangles[k + 1], r.triangles[k + 2]];
    ctx.moveTo(r.x[a] * s, r.y[a] * s);
    ctx.lineTo(r.x[b] * s, r.y[b] * s);
    ctx.lineTo(r.x[cc] * s, r.y[cc] * s);
    ctx.closePath();
  }
  ctx.strokeStyle = showErr ? rgba(T.ink, 0.35) : rgba(T.gold, 0.9);
  ctx.lineWidth = 0.6;
  ctx.stroke();
}

function setupTerrain() {
  const slider = $("t-slider");
  const go = () => {
    const n = sliderToCount(+slider.value);
    $("t-count").textContent = thousands(n);
    computeTerrain({ vertices: n });
  };
  slider.addEventListener("input", go);
  $("t-err").addEventListener("change", drawTerrainMap);
  const c = $("t3d");
  c.addEventListener("pointerdown", (e) => {
    TR.drag = [e.clientX, e.clientY, TR.yaw, TR.tilt];
    c.setPointerCapture(e.pointerId);
  });
  c.addEventListener("pointermove", (e) => {
    if (!TR.drag) return;
    const [x0, y0, yaw, tilt] = TR.drag;
    TR.yaw = yaw + (e.clientX - x0) / 180;
    TR.tilt = Math.min(1.35, Math.max(0.2, tilt + (e.clientY - y0) / 260));
    drawTerrain();
  });
  const end = () => (TR.drag = null);
  c.addEventListener("pointerup", end);
  c.addEventListener("pointercancel", end);
  return go;
}

// ---------------------------------------------------------------------------------------------- blue noise

const N = { live: null, metrics: null };
const computeNoise = latest("blue_noise", (r, args) => {
  N.live = { ...r, kind: args.kind };
  drawNoise();
  const names = { white: "Random", jittered: "Jittered grid", poisson: "Dart throwing", lloyd: "Lloyd" };
  $("n-reading").textContent = `${names[args.kind]}: ${thousands(r.count)} points, closest pair ${formatNumber(r.nmd, 2)} of the hexagonal spacing. Computed in ${formatNumber(r.ms / 1000, 2)} s.`;
});

function drawNoise() {
  const r = N.live;
  const c = $("noise");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  if (!r) return;
  ctx.fillStyle = T.ink;
  const rad = Math.max(1.2, width / 260);
  for (let i = 0; i < r.points.length; i += 2) {
    ctx.beginPath();
    ctx.arc(r.points[i] * width, r.points[i + 1] * height, rad, 0, 2 * Math.PI);
    ctx.fill();
  }
  drawSpectra();
}

function drawSpectra() {
  const m = N.metrics;
  if (!m) return;
  const sets = m.sampling.sets;
  const map = { white: "white", jittered: "jittered", poisson: "poisson_disk", lloyd: "lloyd" };
  const colours = { white: T.faint, jittered: T.violet, poisson: T.amber, lloyd: T.cobalt };
  const { ctx, X, Y } = frame($("n-chart"), { x: [1, 48], y: [0, 2], xLabel: "frequency", yLabel: "power", yFmt: (v) => formatNumber(v, 2) });
  const xs = Array.from({ length: 48 }, (_, i) => i + 1);
  const sel = N.live ? N.live.kind : "lloyd";
  const items = [];
  for (const k of ["white", "jittered", "poisson", "lloyd"]) {
    const ys = k === sel && N.live ? N.live.spectrum : sets[map[k]].spectrum;
    line(ctx, xs, ys.map((v) => Math.min(2, v)), X, Y, colours[k], k === sel ? 2.4 : 1, k === sel ? [] : [3, 3]);
    items.push([{ white: "random", jittered: "jittered", poisson: "dart throwing", lloyd: "Lloyd" }[k], colours[k], k === sel ? [] : [3, 3]]);
  }
  legend(ctx, items, X(4), 14);
}

const S = { pts: null, k: 0, busy: false, shade: null };

function drawStipple() {
  const c = $("stipple");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  if (!S.pts) return;
  ctx.fillStyle = T.ink;
  const rad = Math.max(1, width / 330);
  for (let i = 0; i < S.pts.length; i += 2) {
    ctx.beginPath();
    ctx.arc(S.pts[i] * width, S.pts[i + 1] * height, rad, 0, 2 * Math.PI);
    ctx.fill();
  }
  $("s-caption").textContent = `${thousands(S.pts.length / 2)} dots after ${S.k} Lloyd step${S.k === 1 ? "" : "s"}, weighted by the shadows of the relief.`;
}

async function stippleStart() {
  const r = await runtime.call("stipple_start", { n: 1400, seed: Math.floor(Math.random() * 1e6) });
  S.pts = r.points;
  S.k = 0;
  drawStipple();
}

async function stippleRun() {
  if (S.busy || !S.pts) return;
  S.busy = true;
  $("s-run").disabled = true;
  for (let i = 0; i < 20; i++) {
    const r = await runtime.call("stipple_step", { iterations: 1 });
    S.pts = r.points;
    S.k = r.k;
    drawStipple();
  }
  $("s-run").disabled = false;
  S.busy = false;
}

// ---------------------------------------------------------------------------------------------- constrained

const C = { data: null, drawing: [], mode: "star", error: null };

const computeCdt = latest(
  "cdt",
  (r) => {
    C.data = r;
    C.error = null;
    drawCdt();
  },
  (err) => {
    C.error = /cross/.test(err.message) ? "Those edges cross each other. A shape's outline can't." : "That shape couldn't be triangulated.";
    C.data = null;
    drawCdt();
  },
);

function triangleColours(tris, inside) {
  // Greedy colouring of the triangles' adjacency graph (each has at most 3 neighbours, so 4 colours do).
  const m = tris.length / 3;
  const owner = new Map();
  const nb = Array.from({ length: m }, () => []);
  for (let k = 0; k < m; k++) {
    for (let j = 0; j < 3; j++) {
      const a = tris[3 * k + j], b = tris[3 * k + ((j + 1) % 3)];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      if (owner.has(key)) {
        nb[k].push(owner.get(key));
        nb[owner.get(key)].push(k);
      } else owner.set(key, k);
    }
  }
  const col = new Array(m).fill(-1);
  for (let k = 0; k < m; k++) {
    if (!inside[k]) continue;
    const used = new Set(nb[k].map((j) => col[j]));
    const free = [0, 1, 2, 3, 4, 5].filter((c) => !used.has(c));
    col[k] = free[(k * 5) % free.length];
  }
  return col;
}

function drawCdt() {
  const c = $("cdt");
  const { ctx, width, height } = fitCanvas(c);
  ctx.clearRect(0, 0, width, height);
  const m = 12;
  const s = Math.min(width, height) - 2 * m;
  const map = (x, y) => [m + x * s, m + y * s];
  const r = C.data;
  const reading = $("c-reading");
  if (C.mode === "draw" && C.drawing.length && !r) {
    ctx.beginPath();
    C.drawing.forEach(([x, y], i) => (i ? ctx.lineTo(...map(x, y)) : ctx.moveTo(...map(x, y))));
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 2;
    ctx.stroke();
    C.drawing.forEach(([x, y], i) => {
      ctx.beginPath();
      ctx.arc(...map(x, y), i === 0 ? 6 : 3.5, 0, 2 * Math.PI);
      ctx.fillStyle = i === 0 ? T.gold : T.ink;
      ctx.fill();
    });
  }
  if (C.error) reading.textContent = C.error;
  if (!r) {
    if (!C.error) reading.textContent = C.mode === "draw" ? `${C.drawing.length} corners so far.` : "–";
    return;
  }
  const pts = r.points;
  const P = (i) => map(pts[2 * i], pts[2 * i + 1]);
  const plain = document.querySelector('input[name="cmode"]:checked').value === "plain";
  const tris = plain ? r.plain : r.triangles;
  const inside = plain ? new Array(tris.length / 3).fill(true) : r.inside.map(Boolean);
  const cols = palette();
  const tc = triangleColours(tris, inside);
  for (let k = 0; k < tris.length / 3; k++) {
    const [a, b, cc] = [tris[3 * k], tris[3 * k + 1], tris[3 * k + 2]];
    if (plain || inside[k]) {
      glass(ctx, [pts[2 * a], pts[2 * a + 1], pts[2 * b], pts[2 * b + 1], pts[2 * cc], pts[2 * cc + 1]],
        plain ? rgba(T.pale, 0.5) : cols[tc[k] % cols.length], map, plain ? 0 : T.light);
    }
  }
  ctx.beginPath();
  for (let k = 0; k < tris.length / 3; k++) {
    if (!plain && !inside[k]) continue;
    const [a, b, cc] = [tris[3 * k], tris[3 * k + 1], tris[3 * k + 2]];
    ctx.moveTo(...P(a));
    ctx.lineTo(...P(b));
    ctx.lineTo(...P(cc));
    ctx.closePath();
  }
  if (plain) {
    ctx.strokeStyle = rgba(T.ink, 0.55);
    ctx.lineWidth = 0.9;
    ctx.stroke();
  } else leadPath(ctx, 1.8);
  // The outline: lead where it is an edge, ruby dashes where plain Delaunay lost it.
  const edgeSet = new Set();
  for (let k = 0; k < tris.length; k += 3) {
    for (let j = 0; j < 3; j++) {
      const a = tris[k + j], b = tris[k + ((j + 1) % 3)];
      edgeSet.add(a < b ? `${a},${b}` : `${b},${a}`);
    }
  }
  for (let i = 0; i < r.segments.length; i += 2) {
    const a = r.segments[i], b = r.segments[i + 1];
    const ok = edgeSet.has(a < b ? `${a},${b}` : `${b},${a}`);
    ctx.beginPath();
    ctx.moveTo(...P(a));
    ctx.lineTo(...P(b));
    if (ok) leadPath(ctx, 4.5);
    else {
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = T.ruby;
      ctx.lineWidth = 2.6;
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  const nIn = r.inside.filter(Boolean).length;
  reading.textContent = plain
    ? `Plain Delaunay leaves out ${r.missing_in_plain} of the outline's ${r.segments_total} edges (dashed).`
    : `All ${r.segments_total} outline edges kept. ${thousands(nIn)} triangles inside, smallest angle ${r.min_angle}°. ` +
      `Plain Delaunay would lose ${r.missing_in_plain}.`;
}

function setupCdt() {
  const go = () => {
    C.mode = document.querySelector('input[name="shape"]:checked').value;
    $("c-help").hidden = C.mode !== "draw";
    if (C.mode === "draw") {
      C.drawing = [];
      C.data = null;
      C.error = null;
      drawCdt();
      return;
    }
    computeCdt({ shape: C.mode, fill: 80, seed: 1 });
  };
  document.querySelectorAll('input[name="shape"]').forEach((el) => el.addEventListener("change", go));
  document.querySelectorAll('input[name="cmode"]').forEach((el) => el.addEventListener("change", drawCdt));
  const c = $("cdt");
  c.addEventListener("click", (e) => {
    if (C.mode !== "draw") return;
    const b = c.getBoundingClientRect();
    const m = 12;
    const s = Math.min(b.width, b.height) - 2 * m;
    const x = (e.clientX - b.left - m) / s, y = (e.clientY - b.top - m) / s;
    if (x < 0 || x > 1 || y < 0 || y > 1) return;
    if (C.data) {
      C.drawing = [];
      C.data = null;
    }
    C.error = null;
    if (C.drawing.length >= 3) {
      const [fx, fy] = C.drawing[0];
      if (Math.hypot((fx - x) * s, (fy - y) * s) < 14) {
        computeCdt({ outer: C.drawing, holes: [], fill: 80, seed: 1 });
        return;
      }
    }
    C.drawing.push([x, y]);
    drawCdt();
  });
  return go;
}

// ---------------------------------------------------------------------------------------------- checks

async function fillChecks() {
  const m = await metricsP;
  const body = $("speed-table").querySelector("tbody");
  body.innerHTML = "";
  for (const r of m.scipy.random) {
    const tr = document.createElement("tr");
    const ms = (s) => (s >= 1 ? `${formatNumber(s, 3)} s` : `${formatNumber(s * 1000, 3)} ms`);
    [thousands(r.n), ms(r.ours_s), ms(r.scipy_s), `${formatNumber(r.ours_s / r.scipy_s, 2)}×`, r.same_triangles ? "yes" : "no",
      ms(r.hull_s), ms(r.hull_scipy_s)].forEach((v, i) => {
      const td = document.createElement("td");
      td.textContent = v;
      if (i !== 4) td.className = "num";
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
  const g = m.scipy.grid;
  $("checks-text").textContent =
    `On uniformly random points the triangulation is identical to SciPy's (Qhull) at every size, and so is the hull. ` +
    `Pure Python is slower, by a factor that shrinks as the input grows. The filtered predicates never needed exact ` +
    `arithmetic on random points. On a ${thousands(Math.sqrt(g.n))} × ${thousands(Math.sqrt(g.n))} integer grid, where every ` +
    `little square has four points on one circle, ${formatNumber((100 * g.exact_fallbacks) / g.predicate_calls, 2)}% of predicate calls ` +
    `fell back to exact integers and the ${thousands(g.n)} points still took ${formatNumber(g.seconds, 2)} s.`;
}

// ---------------------------------------------------------------------------------------------- start

function redrawAll() {
  T = theme();
  drawWindow();
  drawKettner();
  if (F.states) drawFlips();
  drawTerrain();
  drawTerrainMap();
  drawNoise();
  drawStipple();
  drawCdt();
}

async function main() {
  setupWindow();
  fillTrials();
  fillChecks();
  metricsP.then((m) => {
    N.metrics = m;
    drawSpectra();
  });
  document.querySelectorAll('input[name="arith"]').forEach((el) =>
    el.addEventListener("change", () => computeKettner({ size: 256, exact: el.value === "exact" && el.checked })),
  );
  document.querySelectorAll('input[name="noise"]').forEach((el) =>
    el.addEventListener("change", () => computeNoise({ kind: el.value, n: 1024, seed: 3, iterations: 30 })),
  );
  $("trials-run").addEventListener("click", runTrials);
  $("f-play").addEventListener("click", playFlips);
  $("f-new").addEventListener("click", newFlips);
  $("f-end").addEventListener("click", () => {
    F.playing = false;
    F.token++;
    if (F.states) {
      F.k = F.states.ops.length;
      drawFlips();
    }
  });
  $("s-run").addEventListener("click", stippleRun);
  $("s-reset").addEventListener("click", stippleStart);
  const terrainGo = setupTerrain();
  const cdtGo = setupCdt();
  try {
    await ready;
  } catch {
    return;
  }
  scatterWindow(60);
  computeKettner({ size: 256, exact: false });
  await newFlips();
  const shade = await runtime.call("terrain_shade");
  TR.shade = shade;
  TR.shadeBytes = bytes(shade.shade);
  terrainGo();
  cdtGo();
  await stippleStart();
  computeNoise({ kind: "lloyd", n: 1024, seed: 3, iterations: 30 });
}

main();
onThemeChange(redrawAll);
new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
window.addEventListener("resize", debounce(redrawAll, 150));
