import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = ["topo/__init__.py", "topo/complex.py", "topo/homology.py", "topo/reference.py", "topo/bottleneck.py",
  "topo/data.py", "topo/mapper.py", "web/__init__.py", "web/bridge.py"].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every barcode on this page is computed in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});

const reducedMotion = prefersReducedMotion();
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const minus = (s) => String(s).replace(/-/g, "−");
const fmt = (x, d = 2) => minus(Number(x).toFixed(d));
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

const theme = () => ({
  paper: cssColor("--paper"), surface: cssColor("--surface"), ink: cssColor("--ink"), soft: cssColor("--ink-soft"),
  faint: cssColor("--ink-faint"), rule: cssColor("--rule"), blot: cssColor("--blot"), loop: cssColor("--loop"),
  loopSoft: cssColor("--loop-soft"), seal: cssColor("--seal"),
});
let T = theme();
const FONT = () => `500 12px ${getComputedStyle(document.body).fontFamily}`;

/** Run a Python endpoint so that only the latest request matters: calls made while one is in flight collapse. */
function latest(fn, onResult, onError = () => {}) {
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

// ---------------------------------------------------------------------------------------------- chart axes

function niceTicks(a, b, n = 5) {
  const step0 = (b - a) / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
  const out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(+v.toPrecision(10));
  return out;
}

/** Axes inside a canvas. Returns maps from data to pixels. */
function axes(ctx, w, h, o) {
  const pad = { l: o.padL ?? 52, r: o.padR ?? 14, t: o.padT ?? 12, b: o.padB ?? 40 };
  const tx = (v) => (o.xlog ? Math.log10(v) : v);
  const ty = (v) => (o.ylog ? Math.log10(v) : v);
  const [x0, x1] = o.x.map(tx);
  const [y0, y1] = o.y.map(ty);
  const X = (v) => pad.l + ((tx(v) - x0) / (x1 - x0)) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - ((ty(v) - y0) / (y1 - y0)) * (h - pad.t - pad.b);
  ctx.font = FONT();
  ctx.lineWidth = 1;
  ctx.strokeStyle = T.rule;
  ctx.fillStyle = T.soft;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of o.xticks) {
    ctx.beginPath();
    ctx.moveTo(X(v), h - pad.b);
    ctx.lineTo(X(v), h - pad.b + 4);
    ctx.stroke();
    ctx.fillText(o.fx ? o.fx(v) : String(v), X(v), h - pad.b + 7);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of o.yticks) {
    ctx.beginPath();
    ctx.globalAlpha = 0.6;
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(w - pad.r, Y(v));
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillText(o.fy ? o.fy(v) : String(v), pad.l - 7, Y(v));
  }
  ctx.beginPath();
  ctx.moveTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();
  if (o.xlabel) {
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(o.xlabel, (pad.l + w - pad.r) / 2, h - 2);
  }
  if (o.ylabel) {
    ctx.save();
    ctx.translate(12, (pad.t + h - pad.b) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(o.ylabel, 0, 0);
    ctx.restore();
  }
  return { X, Y, pad };
}

// ---------------------------------------------------------------------------------------------- the ink sheet

const VIEW = { circle: 1.8, eight: 2.8, two: 2.5, blob: 1.75, own: 2.4 };
const hero = { res: null, r: 0, rmax: 2, shape: "circle", own: [], hover: -1, playing: false };
const off = [document.createElement("canvas"), document.createElement("canvas")];

function ownStart() {
  const pts = [];
  for (let i = 0; i < 14; i++) {
    const t = (i / 14) * 2 * Math.PI;
    const wob = 1 + 0.12 * Math.sin(3 * t + 1);
    pts.push([1.4 * wob * Math.cos(t) - 0.3, 1.1 * wob * Math.sin(t)]);
  }
  return pts.map(([x, y]) => [+x.toFixed(3), +y.toFixed(3)]);
}

function paperMap(w, h) {
  const half = VIEW[hero.shape];
  const s = Math.min(w, h) / (2 * half);
  return { s, X: (x) => w / 2 + x * s, Y: (y) => h / 2 - y * s, inv: (px, py) => [(px - w / 2) / s, (h / 2 - py) / s] };
}

function alive(bar, r) {
  return bar.birth <= r && (bar.death === null || r < bar.death);
}

function drawPaper() {
  const canvas = $("paper");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  ctx.fillStyle = T.surface;
  ctx.fillRect(0, 0, w, h);
  const res = hero.res;
  if (!res) return;
  const M = paperMap(w, h);
  const P = res.points;
  const R = (hero.r / 2) * M.s;

  // ink: the union of the drops, with a darker wet edge where the ink stops
  if (R > 0.3 && P.length) {
    const ratio = window.devicePixelRatio || 1;
    for (const c of off) {
      c.width = canvas.width;
      c.height = canvas.height;
    }
    const [a, b] = off.map((c) => {
      const g = c.getContext("2d");
      g.setTransform(ratio, 0, 0, ratio, 0, 0);
      g.fillStyle = T.blot;
      return g;
    });
    const edge = Math.min(2.2, R * 0.35);
    for (const [x, y] of P) {
      a.beginPath();
      a.arc(M.X(x), M.Y(y), R, 0, 2 * Math.PI);
      a.fill();
      b.beginPath();
      b.arc(M.X(x), M.Y(y), Math.max(0, R - edge), 0, 2 * Math.PI);
      b.fill();
    }
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalAlpha = 0.17;
    ctx.drawImage(off[0], 0, 0);
    a.globalCompositeOperation = "destination-out";
    a.setTransform(1, 0, 0, 1, 0, 0);
    a.drawImage(off[1], 0, 0);
    ctx.globalAlpha = 0.32;
    ctx.drawImage(off[0], 0, 0);
    ctx.restore();
  }

  if ($("show-complex").checked) {
    const E = res.edges.filter((e) => e[2] <= hero.r);
    const n = P.length;
    if (n <= 160) {
      const adj = Array.from({ length: n }, () => new Set());
      for (const [i, j] of E) {
        adj[i].add(j);
        adj[j].add(i);
      }
      ctx.fillStyle = T.blot;
      ctx.globalAlpha = 0.07;
      for (const [i, j] of E) {
        for (const k of adj[i]) {
          if (k > j && adj[j].has(k)) {
            ctx.beginPath();
            ctx.moveTo(M.X(P[i][0]), M.Y(P[i][1]));
            ctx.lineTo(M.X(P[j][0]), M.Y(P[j][1]));
            ctx.lineTo(M.X(P[k][0]), M.Y(P[k][1]));
            ctx.fill();
          }
        }
      }
      ctx.globalAlpha = 1;
    }
    ctx.strokeStyle = T.faint;
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    for (const [i, j] of E) {
      ctx.moveTo(M.X(P[i][0]), M.Y(P[i][1]));
      ctx.lineTo(M.X(P[j][0]), M.Y(P[j][1]));
    }
    ctx.stroke();
  }

  // loops that are open at this scale, outlined by a representative cycle
  res.h1.forEach((bar, idx) => {
    const show = idx === hero.hover || (hero.hover < 0 && alive(bar, hero.r));
    if (!show || !bar.cycle) return;
    ctx.strokeStyle = T.loop;
    ctx.lineWidth = idx === hero.hover ? 4 : 2.6;
    ctx.lineCap = "round";
    ctx.beginPath();
    for (const [i, j] of bar.cycle) {
      ctx.moveTo(M.X(P[i][0]), M.Y(P[i][1]));
      ctx.lineTo(M.X(P[j][0]), M.Y(P[j][1]));
    }
    ctx.stroke();
  });

  ctx.fillStyle = T.ink;
  for (const [x, y] of P) {
    ctx.beginPath();
    ctx.arc(M.X(x), M.Y(y), 2.6, 0, 2 * Math.PI);
    ctx.fill();
  }
}

const BAR = { top: 22, h1: 9, gap: 4, h0Max: 3 };

function barLayout(h) {
  const res = hero.res;
  const h1 = res.h1.slice(0, 14);
  const h0 = res.h0;
  const h1Height = h1.length * (BAR.h1 + BAR.gap);
  const avail = Math.max(30, h - BAR.top - h1Height - 22 - 34);
  const step0 = Math.min(BAR.h0Max + 1.5, avail / Math.max(1, h0.length));
  return { h1, h0, h1Height, step0 };
}

function drawBarcode() {
  const canvas = $("barcode");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const res = hero.res;
  if (!res) return;
  const L = barLayout(h);
  const padL = 8;
  const padR = 18;
  const X = (v) => padL + (Math.min(v, hero.rmax) / hero.rmax) * (w - padL - padR);
  ctx.font = FONT();
  ctx.textBaseline = "alphabetic";
  ctx.textAlign = "left";
  ctx.fillStyle = T.soft;
  ctx.fillText(L.h1.length ? "Loops" : "No loops at any scale", padL, 14);
  let y = BAR.top;
  L.h1.forEach((bar, idx) => {
    const end = bar.death === null ? hero.rmax : bar.death;
    ctx.fillStyle = idx === hero.hover ? T.seal : T.loop;
    ctx.globalAlpha = hero.hover >= 0 && idx !== hero.hover ? 0.45 : 1;
    ctx.fillRect(X(bar.birth), y, Math.max(1.5, X(end) - X(bar.birth)), BAR.h1);
    if (bar.death === null) {
      ctx.beginPath();
      ctx.moveTo(X(end), y - 2);
      ctx.lineTo(X(end) + 7, y + BAR.h1 / 2);
      ctx.lineTo(X(end), y + BAR.h1 + 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    y += BAR.h1 + BAR.gap;
  });
  y += 18;
  ctx.fillStyle = T.soft;
  ctx.fillText("Separate pieces", padL, y - 6);
  ctx.fillStyle = T.blot;
  for (const bar of L.h0) {
    const end = bar.death === null ? hero.rmax : bar.death;
    ctx.globalAlpha = 0.75;
    ctx.fillRect(X(bar.birth), y, Math.max(1, X(end) - X(bar.birth)), Math.max(1, L.step0 - 1));
    y += L.step0;
  }
  ctx.globalAlpha = 1;
  // scale axis
  const yAxis = h - 22;
  ctx.strokeStyle = T.rule;
  ctx.beginPath();
  ctx.moveTo(padL, yAxis);
  ctx.lineTo(w - padR, yAxis);
  ctx.stroke();
  ctx.fillStyle = T.soft;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of niceTicks(0, hero.rmax, 5)) ctx.fillText(fmt(v, v < 1 && v > 0 ? 1 : v % 1 ? 1 : 0), X(v), yAxis + 5);
  // the current scale
  ctx.strokeStyle = T.seal;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(X(hero.r), 4);
  ctx.lineTo(X(hero.r), yAxis);
  ctx.stroke();
  ctx.lineWidth = 1;
}

function updateCount() {
  const res = hero.res;
  if (!res) return;
  const pieces = res.h0.filter((b) => alive(b, hero.r)).length;
  const loops = res.h1.filter((b) => alive(b, hero.r)).length;
  $("live-count").innerHTML = `At <var>r</var> = ${fmt(hero.r)}: <strong>${plural(pieces, "piece", "pieces")}</strong>, <strong>${plural(loops, "loop", "loops")}</strong>.`;
}

function setR(r, fromSlider = false) {
  hero.r = Math.max(0, Math.min(hero.rmax, r));
  $("r-out").textContent = fmt(hero.r);
  if (!fromSlider) $("r").value = Math.round((hero.r / hero.rmax) * 1000);
  drawPaper();
  drawBarcode();
  updateCount();
}

function scaleFor(res) {
  const deaths = [...res.h0, ...res.h1].map((b) => b.death).filter((d) => d !== null);
  return Math.max(0.5, Math.min(3, (deaths.length ? Math.max(...deaths) : 1) * 1.2));
}

const requestSheet = latest("analyse", (res) => {
  const keep = hero.res !== null;
  const frac = keep ? hero.r / hero.rmax : null;
  hero.res = res;
  hero.rmax = hero.shape === "own" ? 3 : scaleFor(res);
  hero.hover = -1;
  if (frac !== null) setR(frac * hero.rmax);
  else {
    // a new data set opens in the middle of its longest loop's life, so the hole is visible straight away
    const big = res.h1.find((b) => b.death !== null);
    setR(big ? (big.birth + big.death) / 2 : 0.25 * hero.rmax);
  }
});

function loadSheet() {
  const sigma = Number($("noise").value) / 100;
  if (hero.shape === "own") requestSheet({ points: hero.own, max_radius: 3 });
  else requestSheet({ shape: hero.shape, n: hero.shape === "blob" ? 90 : hero.shape === "two" ? 90 : 70, sigma, seed: 4 });
}

$("r").addEventListener("input", (e) => setR((Number(e.target.value) / 1000) * hero.rmax, true));
$("show-complex").addEventListener("change", drawPaper);
$("noise").addEventListener("input", (e) => {
  $("noise-out").textContent = fmt(Number(e.target.value) / 100);
  loadSheet();
});
for (const input of document.querySelectorAll('input[name="shape"]')) {
  input.addEventListener("change", () => {
    hero.shape = input.value;
    const own = hero.shape === "own";
    if (own && !hero.own.length) hero.own = ownStart();
    $("paper").classList.toggle("own", own);
    $("paper-hint").hidden = !own;
    $("noise-row").hidden = own;
    hero.res = null;
    loadSheet();
  });
}

$("paper").addEventListener("click", (e) => {
  if (hero.shape !== "own") return;
  const rect = e.currentTarget.getBoundingClientRect();
  const M = paperMap(rect.width, rect.height);
  const [x, y] = M.inv(e.clientX - rect.left, e.clientY - rect.top);
  if (e.shiftKey) {
    if (!hero.own.length) return;
    let best = 0;
    hero.own.forEach((p, i) => {
      if (Math.hypot(p[0] - x, p[1] - y) < Math.hypot(hero.own[best][0] - x, hero.own[best][1] - y)) best = i;
    });
    hero.own.splice(best, 1);
  } else {
    if (hero.own.length >= 150) return;
    hero.own.push([+x.toFixed(3), +y.toFixed(3)]);
  }
  loadSheet();
});

function barcodeHit(e) {
  const rect = $("barcode").getBoundingClientRect();
  const y = e.clientY - rect.top;
  const x = e.clientX - rect.left;
  const idx = Math.floor((y - BAR.top) / (BAR.h1 + BAR.gap));
  const n = hero.res ? Math.min(14, hero.res.h1.length) : 0;
  const inBar = y >= BAR.top && idx >= 0 && idx < n;
  const r = ((x - 8) / (rect.width - 26)) * hero.rmax;
  return { idx: inBar ? idx : -1, r };
}

$("barcode").addEventListener("mousemove", (e) => {
  const { idx } = barcodeHit(e);
  if (idx !== hero.hover) {
    hero.hover = idx;
    drawPaper();
    drawBarcode();
  }
});
$("barcode").addEventListener("mouseleave", () => {
  hero.hover = -1;
  drawPaper();
  drawBarcode();
});
$("barcode").addEventListener("click", (e) => setR(barcodeHit(e).r));

$("play").addEventListener("click", () => {
  if (!hero.res) return;
  if (reducedMotion) {
    setR(hero.rmax * 0.5);
    return;
  }
  if (hero.playing) {
    hero.playing = false;
    return;
  }
  hero.playing = true;
  $("play").textContent = "Stop";
  const start = performance.now();
  const from = hero.r >= hero.rmax * 0.98 ? 0 : hero.r;
  const dur = 6000 * (1 - from / hero.rmax);
  const step = (now) => {
    if (!hero.playing) {
      $("play").textContent = "Spread the ink";
      return;
    }
    const t = Math.min(1, (now - start) / dur);
    setR(from + (hero.rmax - from) * t);
    if (t < 1) requestAnimationFrame(step);
    else {
      hero.playing = false;
      $("play").textContent = "Spread the ink";
    }
  };
  requestAnimationFrame(step);
});

// ---------------------------------------------------------------------------------------------- counting holes

const NOTES = {
  circle: "Seven edges in a ring: one piece, one loop. The Euler characteristic 7 − 7 = 0 matches 1 − 1.",
  sphere:
    "The octahedron's surface: no loops, since every ring of edges bounds a patch of triangles, and one enclosed cavity.",
  torus: "Two independent loops, around and through, and one cavity: the whole surface is a 2-cycle.",
  klein:
    "Over ℤ/2 the Klein bottle has the same Betti numbers as the torus. With integer coefficients it has no 2-cycle, because it can't be oriented. Arithmetic mod 2 can't see orientation.",
  rp2: "Over ℤ/2 the projective plane has a loop and a 2-cycle. Over the rationals both vanish: going twice round the loop bounds a disc.",
};

function arrow(ctx, x0, y0, x1, y1, heads, color) {
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  const ang = Math.atan2(y1 - y0, x1 - x0);
  for (let k = 0; k < heads; k++) {
    const cx = (x0 + x1) / 2 + Math.cos(ang) * (k * 9 - (heads - 1) * 4.5);
    const cy = (y0 + y1) / 2 + Math.sin(ang) * (k * 9 - (heads - 1) * 4.5);
    ctx.beginPath();
    ctx.moveTo(cx + Math.cos(ang) * 6, cy + Math.sin(ang) * 6);
    ctx.lineTo(cx + Math.cos(ang + 2.5) * 7, cy + Math.sin(ang + 2.5) * 7);
    ctx.lineTo(cx + Math.cos(ang - 2.5) * 7, cy + Math.sin(ang - 2.5) * 7);
    ctx.fill();
  }
}

function drawNet(name) {
  const { ctx, width: w, height: h } = fitCanvas($("net"));
  ctx.clearRect(0, 0, w, h);
  const m = 28;
  if (name === "circle") {
    const pts = Array.from({ length: 7 }, (_, i) => {
      const t = (i / 7) * 2 * Math.PI - Math.PI / 2;
      return [w / 2 + (w / 2 - m) * Math.cos(t), h / 2 + (h / 2 - m) * Math.sin(t)];
    });
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.stroke();
    ctx.fillStyle = T.ink;
    for (const [x, y] of pts) {
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, 2 * Math.PI);
      ctx.fill();
    }
    return;
  }
  const [L, R, Tp, B] = [m, w - m, m, h - m];
  ctx.fillStyle = T.loopSoft;
  ctx.globalAlpha = 0.45;
  ctx.fillRect(L, Tp, R - L, B - Tp);
  ctx.globalAlpha = 1;
  // edges as [from, to] in the direction of their arrow; a = ink, b = green
  const TL = [L, Tp], TR = [R, Tp], BL = [L, B], BR = [R, B];
  const glue = {
    torus: [[TL, TR, 1, T.ink], [BL, BR, 1, T.ink], [BL, TL, 2, T.loop], [BR, TR, 2, T.loop]],
    klein: [[TL, TR, 1, T.ink], [BL, BR, 1, T.ink], [BL, TL, 2, T.loop], [TR, BR, 2, T.loop]],
    rp2: [[TL, TR, 1, T.ink], [BR, BL, 1, T.ink], [BL, TL, 2, T.loop], [TR, BR, 2, T.loop]],
    sphere: [[TL, TR, 1, T.ink], [TL, BL, 1, T.ink], [BR, TR, 2, T.loop], [BR, BL, 2, T.loop]],
  }[name];
  for (const [a, b, heads, col] of glue) arrow(ctx, a[0], a[1], b[0], b[1], heads, col);
}

const showSpace = latest("space", (r, args) => {
  $("calc-cap").textContent = r.label;
  const rows = r.counts.map((n, k) => {
    const rk = k === 0 ? 0 : r.ranks[k - 1];
    const rk1 = k < r.ranks.length ? r.ranks[k] : 0;
    return `<tr><td>${k}</td><td>${n}</td><td>${rk}</td><td>${rk1}</td><td>${r.betti[k]}</td></tr>`;
  });
  $("calc").querySelector("tbody").innerHTML = rows.join("");
  $("space-note").textContent = `${NOTES[args.name]} Euler characteristic χ = ${minus(r.euler)}.`;
  drawNet(args.name);
});
const currentSpace = () => document.querySelector('input[name="space"]:checked').value;
for (const input of document.querySelectorAll('input[name="space"]')) {
  input.addEventListener("change", () => showSpace({ name: input.value }));
}

// ---------------------------------------------------------------------------------------------- noise and stability

let shakeRes = null;

function drawShake() {
  const r = shakeRes;
  if (!r) return;
  {
    const { ctx, width: w, height: h } = fitCanvas($("shake-points"));
    ctx.clearRect(0, 0, w, h);
    const s = Math.min(w, h) / 5.6;
    const X = (x) => w / 2 + x * s;
    const Y = (y) => h / 2 - y * s;
    ctx.strokeStyle = T.faint;
    ctx.lineWidth = 1;
    for (const [x, y] of r.clean.points) {
      ctx.beginPath();
      ctx.arc(X(x), Y(y), 2.6, 0, 2 * Math.PI);
      ctx.stroke();
    }
    const P = r.noisy.points;
    const long = r.noisy.h1.filter((b) => b.death !== null && b.death - b.birth > 0.3).slice(0, 2);
    ctx.strokeStyle = T.loop;
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (const bar of long) {
      for (const [i, j] of bar.cycle) {
        ctx.moveTo(X(P[i][0]), Y(P[i][1]));
        ctx.lineTo(X(P[j][0]), Y(P[j][1]));
      }
    }
    ctx.stroke();
    ctx.fillStyle = T.ink;
    for (const [x, y] of P) {
      ctx.beginPath();
      ctx.arc(X(x), Y(y), 2.2, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  {
    const { ctx, width: w, height: h } = fitCanvas($("diagram"));
    ctx.clearRect(0, 0, w, h);
    const top = 2.2;
    const A = axes(ctx, w, h, { x: [0, top], y: [0, top], xticks: [0, 1, 2], yticks: [0, 1, 2],
      xlabel: "appears at r", ylabel: "fills at r", padL: 40, padB: 36 });
    ctx.strokeStyle = T.faint;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(A.X(0), A.Y(0));
    ctx.lineTo(A.X(top), A.Y(top));
    ctx.stroke();
    ctx.setLineDash([]);
    for (const b of r.clean.h1) {
      ctx.strokeStyle = T.loop;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(A.X(b.birth), A.Y(Math.min(top, b.death ?? top)), 6, 0, 2 * Math.PI);
      ctx.stroke();
    }
    ctx.fillStyle = T.ink;
    for (const b of r.noisy.h1) {
      ctx.beginPath();
      ctx.arc(A.X(b.birth), A.Y(Math.min(top, b.death ?? top)), 3, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  $("db").textContent = fmt(r.bottleneck, 3);
  $("dbound").textContent = fmt(r.bound, 3);
}

const requestShake = latest("compare", (r) => {
  shakeRes = r;
  drawShake();
});
$("shake").addEventListener("input", (e) => {
  const s = Number(e.target.value) / 100;
  $("shake-out").textContent = fmt(s);
  requestShake({ shape: "eight", n: 80, sigma: s, seed: 2 });
});

function drawNoiseChart(M) {
  const { ctx, width: w, height: h } = fitCanvas($("noise-chart"));
  ctx.clearRect(0, 0, w, h);
  const rows = M.noise.circle;
  const smax = rows[rows.length - 1].sigma;
  const A = axes(ctx, w, h, { x: [0, smax], y: [0, 1], xticks: niceTicks(0, smax, 5), yticks: [0, 0.25, 0.5, 0.75, 1],
    fy: (v) => `${Math.round(v * 100)}%`, fx: (v) => fmt(v), xlabel: "noise σ (the shapes have radius 1)", ylabel: "loops found" });
  const series = [["circle", T.ink, "Circle"], ["figure eight", T.loop, "Figure eight"]];
  for (const [key, col, label] of series) {
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    M.noise[key].forEach((r, i) => (i ? ctx.lineTo(A.X(r.sigma), A.Y(r.detected)) : ctx.moveTo(A.X(r.sigma), A.Y(r.detected))));
    ctx.stroke();
    for (const r of M.noise[key]) {
      ctx.beginPath();
      ctx.arc(A.X(r.sigma), A.Y(r.detected), 3, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.font = FONT();
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  series.forEach(([, col, label], i) => {
    const y = A.Y(0.25) - i * 18;
    ctx.fillStyle = col;
    ctx.fillRect(A.X(0.02), y - 1.5, 18, 3);
    ctx.fillStyle = T.ink;
    ctx.fillText(label, A.X(0.02) + 24, y);
  });
  const fifty = (key) => {
    const r = M.noise[key];
    for (let i = 1; i < r.length; i++) {
      if (r[i].detected < 0.5) {
        const a = r[i - 1], b = r[i];
        return a.sigma + ((a.detected - 0.5) / (a.detected - b.detected)) * (b.sigma - a.sigma);
      }
    }
    return null;
  };
  const c = fifty("circle"), e = fifty("figure eight");
  const ok = M.noise.circle.every((r) => r.bottleneck_le_bound) && M.noise["figure eight"].every((r) => r.bottleneck_le_bound);
  $("noise-cap").textContent = `${M.noise.circle.length} noise levels, 20 samples at each. A loop counts as found when the right number of bars are at least twice as long as the next one. Half the samples still show the right loops at σ ≈ ${fmt(c)} for the circle and σ ≈ ${fmt(e)} for the figure eight, whose loops are closer together. ${ok ? "In every sample the bottleneck distance stayed under the stability bound." : ""}`;
}

// ---------------------------------------------------------------------------------------------- digits

let digitShown = 0;
const digitJobs = { token: 0 };

function drawDigit(canvas, pixels, loops) {
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const s = w / 28;
  ctx.fillStyle = T.blot;
  ctx.globalAlpha = 0.85;
  for (const [r, c] of pixels) ctx.fillRect(c * s, r * s, s + 0.4, s + 0.4);
  ctx.globalAlpha = 1;
  if (!loops) return;
  ctx.strokeStyle = T.loop;
  ctx.lineWidth = 2.4;
  ctx.lineCap = "round";
  ctx.beginPath();
  for (const bar of loops) {
    for (const [i, j] of bar.cycle) {
      ctx.moveTo((pixels[i][1] + 0.5) * s, (pixels[i][0] + 0.5) * s);
      ctx.lineTo((pixels[j][1] + 0.5) * s, (pixels[j][0] + 0.5) * s);
    }
  }
  ctx.stroke();
}

async function showDigits(M, d) {
  digitShown = d;
  const token = ++digitJobs.token;
  const grid = $("digit-grid");
  grid.innerHTML = "";
  const samples = M.mnist.samples[d].slice(0, 8);
  const cells = samples.map((s) => {
    const fig = document.createElement("figure");
    fig.className = "digit";
    const c = document.createElement("canvas");
    c.setAttribute("role", "img");
    c.setAttribute("aria-label", `A handwritten ${d}`);
    const cap = document.createElement("figcaption");
    cap.textContent = "…";
    fig.append(c, cap);
    grid.append(fig);
    return { c, cap, s };
  });
  cells.forEach(({ c, s }) => drawDigit(c, s.pixels, null));
  await ready;
  for (const cell of cells) {
    if (token !== digitJobs.token) return;
    const r = await runtime.call("digit", { pixels: cell.s.pixels });
    if (token !== digitJobs.token) return;
    const loops = r.h1.filter((b) => b.death === null || b.death - b.birth >= 1);
    cell.loops = loops;
    drawDigit(cell.c, cell.s.pixels, loops);
    cell.cap.textContent = r.loops === 0 ? "no loops" : plural(r.loops, "loop", "loops");
    cell.c.setAttribute("aria-label", `A handwritten ${d} with ${cell.cap.textContent}`);
  }
}

function fillLoopTable(M) {
  const body = $("loop-table").querySelector("tbody");
  body.innerHTML = M.mnist.table
    .map((row, d) => {
      const total = row.reduce((a, b) => a + b, 0);
      const mode = row.indexOf(Math.max(...row));
      const cells = row.map((v, k) => {
        const pct = Math.round((100 * v) / total);
        return `<td class="${k === mode ? "hit" : ""}" style="background: color-mix(in srgb, var(--loop-soft) ${Math.round(pct * 0.9)}%, transparent)">${v}</td>`;
      });
      return `<tr><th scope="row">${d}</th>${cells.join("")}</tr>`;
    })
    .join("");
  document.querySelector("#loop-table caption").textContent = `Loops found in ${M.mnist.per_digit} test images of each digit`;
}

// ---------------------------------------------------------------------------------------------- Lorenz

const lor = { res: null, yaw: 0, pitch: 0.12, embed: true, drag: null };

function drawLorenz() {
  const r = lor.res;
  if (!r) return;
  const { ctx, width: w, height: h } = fitCanvas($("lorenz"));
  ctx.clearRect(0, 0, w, h);
  // The reconstruction hugs the diagonal x(t) ≈ x(t+τ) ≈ x(t+2τ), with one wing at each end of it. Lay the diagonal
  // across the picture and stand the anti-diagonal up, so each wing's loop shows as its own ellipse.
  const diag = (p) => [(p[0] + p[1] + p[2]) / Math.sqrt(3), (p[0] + p[1] - 2 * p[2]) / Math.sqrt(6), (p[0] - p[2]) / Math.SQRT2];
  const all = lor.embed ? r.trail.map(diag) : r.trail;
  const marks = lor.embed ? r.landmarks.map(diag) : r.landmarks;
  const mean = [0, 1, 2].map((k) => all.reduce((a, p) => a + p[k], 0) / all.length);
  const ext = Math.max(...all.map((p) => Math.hypot(p[0] - mean[0], p[1] - mean[1], p[2] - mean[2])));
  const s = (Math.min(w, h) / 2 - 8) / ext;
  const [cy, sy, cp, sp] = [Math.cos(lor.yaw), Math.sin(lor.yaw), Math.cos(lor.pitch), Math.sin(lor.pitch)];
  // the third coordinate points up; the second is depth
  const proj = (p) => {
    const x = p[0] - mean[0], y = p[1] - mean[1], z = p[2] - mean[2];
    const X1 = cy * x - sy * y;
    const Y1 = sy * x + cy * y;
    return [w / 2 + X1 * s, h / 2 - (cp * z - sp * Y1) * s];
  };
  ctx.strokeStyle = T.faint;
  ctx.globalAlpha = 0.55;
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  all.forEach((p, i) => {
    const [x, y] = proj(p);
    if (i) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
  });
  ctx.stroke();
  ctx.globalAlpha = 1;
  ctx.fillStyle = T.ink;
  for (const p of marks) {
    const [x, y] = proj(p);
    ctx.beginPath();
    ctx.arc(x, y, 1.9, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function drawLorenzBars() {
  const r = lor.res;
  if (!r) return;
  const { ctx, width: w, height: h } = fitCanvas($("lorenz-bars"));
  ctx.clearRect(0, 0, w, h);
  const L = r.h1.filter((b) => b.death !== null).map((b) => (b.death - b.birth) / r.diameter).slice(0, 8);
  const top = Math.max(0.12, (L[0] ?? 0) * 1.1);
  const A = axes(ctx, w, h, { x: [0, top], y: [0, 1], xticks: niceTicks(0, top, 3), yticks: [],
    fx: (v) => fmt(v), xlabel: "bar length ÷ cloud width", padL: 12, padB: 36 });
  const rowH = (h - 12 - 36) / 8;
  L.forEach((v, i) => {
    ctx.fillStyle = i < 2 ? T.loop : T.faint;
    ctx.fillRect(A.X(0), 12 + i * rowH + 2, A.X(v) - A.X(0), rowH - 5);
  });
}

const requestLorenz = latest("lorenz", (r) => {
  lor.res = r;
  drawLorenz();
  drawLorenzBars();
  const L = r.h1.filter((b) => b.death !== null).map((b) => (b.death - b.birth) / r.diameter);
  const ratio = L[1] / L[2];
  $("lorenz-note").textContent = `The two longest loop bars are ${fmt(L[0], 3)} and ${fmt(L[1], 3)} of the cloud's width. The third is ${fmt(L[2], 3)}, ${fmt(ratio, 1)} times shorter than the second. ${ratio >= 2 ? "Two loops stand out." : "At this delay the loops no longer stand out clearly."} (${r.landmarks.length} landmark points, ${Math.round(r.ms)} ms.)`;
});

function loadLorenz() {
  requestLorenz({ tau: Number($("tau").value), embed: lor.embed, landmarks: 160 });
}

$("tau").addEventListener("input", (e) => {
  $("tau-out").textContent = fmt(Number(e.target.value) * 0.04);
  loadLorenz();
});
for (const input of document.querySelectorAll('input[name="lorenz-mode"]')) {
  input.addEventListener("change", () => {
    lor.embed = input.value === "embed";
    $("tau-row").hidden = !lor.embed;
    loadLorenz();
  });
}
$("lorenz").addEventListener("pointerdown", (e) => {
  lor.drag = [e.clientX, e.clientY, lor.yaw, lor.pitch];
  e.currentTarget.setPointerCapture(e.pointerId);
});
$("lorenz").addEventListener("pointermove", (e) => {
  if (!lor.drag) return;
  lor.yaw = lor.drag[2] + (e.clientX - lor.drag[0]) * 0.01;
  lor.pitch = Math.max(-1.4, Math.min(1.4, lor.drag[3] + (e.clientY - lor.drag[1]) * 0.01));
  drawLorenz();
});
$("lorenz").addEventListener("pointerup", () => (lor.drag = null));

// ---------------------------------------------------------------------------------------------- Mapper

let mapRes = null;

function lensColor(t) {
  // from the paper's ink-faint at the bottom of the lens to verdigris at the top
  const a = hexRgb(T.faint);
  const b = hexRgb(T.loop);
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")})`;
}

function hexRgb(hex) {
  const n = parseInt(hex.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function drawMapper() {
  const r = mapRes;
  if (!r) return;
  const { ctx, width: w, height: h } = fitCanvas($("mapper"));
  ctx.clearRect(0, 0, w, h);
  const xs = r.points.map((p) => p[0]);
  const ys = r.points.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const s = Math.min((w - 40) / (x1 - x0), (h - 40) / (y1 - y0));
  const X = (x) => w / 2 + (x - (x0 + x1) / 2) * s;
  const Y = (y) => h / 2 - (y - (y0 + y1) / 2) * s;
  ctx.fillStyle = T.faint;
  ctx.globalAlpha = 0.35;
  for (const [x, y] of r.points) ctx.fillRect(X(x) - 1, Y(y) - 1, 2, 2);
  ctx.globalAlpha = 1;
  ctx.strokeStyle = T.ink;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const [i, j] of r.edges) {
    ctx.moveTo(X(r.nodes[i].x), Y(r.nodes[i].y));
    ctx.lineTo(X(r.nodes[j].x), Y(r.nodes[j].y));
  }
  ctx.stroke();
  const lens = r.nodes.map((n) => n.lens);
  const [l0, l1] = [Math.min(...lens), Math.max(...lens)];
  for (const n of r.nodes) {
    ctx.fillStyle = lensColor((n.lens - l0) / (l1 - l0 || 1));
    ctx.strokeStyle = T.surface;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(X(n.x), Y(n.y), 3 + Math.sqrt(n.size) * 0.9, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}

const requestMapper = latest("mapper", (r, args) => {
  mapRes = r;
  drawMapper();
  const want = { lorenz: 2, eight: 2, circle: 1 }[args.shape];
  $("mapper-note").textContent = `${plural(r.nodes.length, "node", "nodes")}, ${plural(r.edges.length, "edge", "edges")}: ${plural(r.cycles, "loop", "loops")} in the graph${r.components > 1 ? ` across ${r.components} separate pieces` : ""}. The data has ${want}. Node colour is the height used to cut the bands.`;
});

function loadMapper() {
  requestMapper({ shape: document.querySelector('input[name="mapper-data"]:checked').value,
    intervals: Number($("bands").value), overlap: Number($("overlap").value) / 100 });
}
$("bands").addEventListener("input", (e) => {
  $("bands-out").textContent = e.target.value;
  loadMapper();
});
$("overlap").addEventListener("input", (e) => {
  $("overlap-out").textContent = `${e.target.value}%`;
  loadMapper();
});
for (const input of document.querySelectorAll('input[name="mapper-data"]')) input.addEventListener("change", loadMapper);

// ---------------------------------------------------------------------------------------------- speed

function drawSpeed(M) {
  const { ctx, width: w, height: h } = fitCanvas($("speed-chart"));
  ctx.clearRect(0, 0, w, h);
  const rows = M.runtime;
  const xs = rows.map((r) => r.simplices);
  const ys = rows.flatMap((r) => [r.plain, r.clearing, r.cohomology]).filter((v) => v);
  const xr = [10 ** Math.floor(Math.log10(Math.min(...xs))), 10 ** Math.ceil(Math.log10(Math.max(...xs)))];
  const yr = [10 ** Math.floor(Math.log10(Math.min(...ys))), 10 ** Math.ceil(Math.log10(Math.max(...ys)))];
  const decades = (a, b) => {
    const out = [];
    for (let e = Math.log10(a); e <= Math.log10(b) + 1e-9; e++) out.push(10 ** e);
    return out;
  };
  const sup = (e) => String(e).replace(/-/g, "⁻").replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c]);
  const A = axes(ctx, w, h, { x: xr, y: yr, xlog: true, ylog: true, xticks: decades(...xr), yticks: decades(...yr),
    fx: (v) => `10${sup(Math.round(Math.log10(v)))}`, fy: (v) => (v >= 1 ? `${v} s` : `10${sup(Math.round(Math.log10(v)))} s`),
    xlabel: "simplices in the filtration", ylabel: "seconds" });
  const series = [["plain", T.faint, "Homology"], ["clearing", T.ink, "Homology with clearing"], ["cohomology", T.loop, "Cohomology with clearing"]];
  for (const [key, col] of series) {
    const pts = rows.filter((r) => r[key]).map((r) => [A.X(r.simplices), A.Y(r[key])]);
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
    for (const [x, y] of pts) {
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.font = FONT();
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  series.forEach(([, col, label], i) => {
    const y = A.pad.t + 10 + i * 18;
    ctx.fillStyle = col;
    ctx.fillRect(A.pad.l + 10, y - 1.5, 18, 3);
    ctx.fillStyle = T.ink;
    ctx.fillText(label, A.pad.l + 34, y);
  });
  const big = rows[rows.length - 1];
  const both = [...rows].reverse().find((r) => r.plain);
  const n = (v) => Math.round(v).toLocaleString("en-US");
  $("speed-cap").textContent = `Samples of a circle with up to ${big.n} points, every simplex up to length 0.8, in CPython. At ${n(both.simplices)} simplices, plain homology makes ${n(both.plain_additions)} column additions, clearing ${n(both.clearing_additions)}, and cohomology ${n(both.cohomology_additions)}. At ${n(big.simplices)} simplices cohomology takes ${fmt(big.cohomology, 1)} s against ${fmt(big.clearing, 1)} s. What remains is mostly building the complex.`;
}

// ---------------------------------------------------------------------------------------------- start

function redrawAll() {
  T = theme();
  drawPaper();
  drawBarcode();
  drawShake();
  drawLorenz();
  drawLorenzBars();
  drawMapper();
  drawNet(currentSpace());
  metricsP.then((M) => {
    drawNoiseChart(M);
    drawSpeed(M);
  });
}

onThemeChange(redrawAll);
new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
window.addEventListener("resize", debounce(redrawAll, 120));

metricsP.then((M) => {
  drawNoiseChart(M);
  drawSpeed(M);
  fillLoopTable(M);
  const pick = $("digit-pick");
  for (let d = 0; d < 10; d++) {
    const label = document.createElement("label");
    label.innerHTML = `<input type="radio" name="digit" value="${d}" ${d === 0 ? "checked" : ""} /> ${d}`;
    label.querySelector("input").addEventListener("change", () => showDigits(M, d));
    pick.append(label);
  }
  showDigits(M, 8);
  pick.querySelector('input[value="8"]').checked = true;
});

ready.then(() => {
  loadSheet();
  showSpace({ name: currentSpace() });
  requestShake({ shape: "eight", n: 80, sigma: 0.1, seed: 2 });
  loadLorenz();
  loadMapper();
});
