import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, fitCanvas, formatNumber, hexToRgb, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = ["spectral/__init__.py", "spectral/fft.py", "spectral/diff.py", "spectral/ks.py", "spectral/ns.py",
  "spectral/audio.py", "web/__init__.py", "web/bridge.py"].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Everything that moves below is computed by the code in this project.");
// Navier–Stokes gets a worker of its own, so the flame front and the audio never wait behind it.
let nsRuntime = null;
const nsWorker = () => (nsRuntime ??= new PyRuntime({ files, entry: "web.bridge" }));

const reduced = prefersReducedMotion();
const saved = fetch("../data/results.json").then((r) => r.json());
const SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻" };
const pow10 = (e) => `10${String(e).replace(/[-0-9]/g, (c) => SUP[c])}`;
const sci = (x, d = 2) => {
  if (!Number.isFinite(x)) return "—";
  if (x === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)));
  if (e >= -2 && e <= 3) return formatNumber(x, d + 1);
  return `${(x / 10 ** e).toFixed(d - 1)} × ${pow10(e)}`;
};
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const tally = (el, rows) => {
  el.innerHTML = rows.map(([k, v, cls]) => `<div><dt>${k}</dt><dd${cls ? ` class="${cls}"` : ""}>${v}</dd></div>`).join("");
};
const frame = () => new Promise((r) => requestAnimationFrame(r));
const theme = () => ({
  paper: cssColor("--paper"), card: cssColor("--card"), ink: cssColor("--ink"), soft: cssColor("--ink-soft"),
  faint: cssColor("--ink-faint"), rule: cssColor("--rule"), strong: cssColor("--rule-strong"), pink: cssColor("--pink"),
  blue: cssColor("--blue"), yellow: cssColor("--yellow"), pinkSoft: cssColor("--pink-soft"), blueSoft: cssColor("--blue-soft"),
});
let T = theme();

/** Watch whether an element is on screen, so animations only run while someone can see them. */
function visibility(el) {
  const state = { on: false };
  new IntersectionObserver(([e]) => (state.on = e.isIntersecting), { rootMargin: "100px" }).observe(el);
  return state;
}

/* ---------------------------------------------------------------------------
 * The title: each letter's weight is a partial sum of a square wave's Fourier series. Terms are added one
 * at a time, so the weights sharpen into blocks, with the Gibbs overshoot at every jump.
 * ------------------------------------------------------------------------- */

(function title() {
  const h1 = $("title");
  const words = h1.textContent.split(" ");
  h1.setAttribute("aria-label", h1.textContent);
  h1.innerHTML = words
    .map((w) => `<span class="word" aria-hidden="true">${[...w].map((c) => `<span class="letter">${c}</span>`).join("")}</span>`)
    .join(" ");
  const letters = [...h1.querySelectorAll(".letter")];
  const weight = (i, terms) => {
    const x = (2 * Math.PI * 2 * (i + 0.5)) / letters.length; // two periods across the title
    let s = 0;
    for (let j = 1; j <= terms; j += 2) s += Math.sin(j * x) / j;
    return Math.max(200, Math.min(800, 520 + 300 * (4 / Math.PI) * s));
  };
  const set = (terms) => letters.forEach((el, i) => (el.style.fontWeight = Math.round(weight(i, terms))));
  if (reduced) return set(15);
  set(0);
  let terms = -1;
  const timer = setInterval(() => {
    terms += 2;
    set(terms);
    if (terms >= 15) clearInterval(timer);
  }, 170);
})();

/* ---------------------------------------------------------------------------
 * A small chart kit: linear or log axes, lines, dots, labels.
 * ------------------------------------------------------------------------- */

function niceTicks(lo, hi, count = 5) {
  const step0 = (hi - lo) / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) ?? 10 * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * step; v += step) out.push(+v.toPrecision(12));
  return out;
}

function chart(canvas, { x, y, series = [], labels = [], margin = {} }) {
  const { ctx, width, height } = fitCanvas(canvas);
  const m = { l: 56, r: 14, t: 14, b: 40, ...margin };
  ctx.fillStyle = T.card;
  ctx.fillRect(0, 0, width, height);
  const scale = (ax, a, b) => {
    const f = ax.log ? Math.log10 : (v) => v;
    const lo = f(ax.min), hi = f(ax.max);
    return (v) => a + ((f(v) - lo) / (hi - lo)) * (b - a);
  };
  const X = scale(x, m.l, width - m.r);
  const Y = scale(y, height - m.b, m.t);
  ctx.font = `500 11.5px ${cssColor("--display")}`;
  ctx.lineWidth = 1;
  const ticks = (ax) => {
    if (ax.ticks) return ax.ticks;
    if (!ax.log) return niceTicks(ax.min, ax.max, ax.count ?? 5);
    const a = Math.ceil(Math.log10(ax.min) - 1e-9), b = Math.floor(Math.log10(ax.max) + 1e-9);
    const every = Math.max(1, Math.ceil((b - a + 1) / (ax.count ?? 7)));
    const out = [];
    for (let e = a; e <= b; e++) if ((e - a) % every === 0) out.push(10 ** e);
    return out;
  };
  const label = (ax, v) => (ax.fmt ? ax.fmt(v) : ax.log ? pow10(Math.round(Math.log10(v))) : formatNumber(v, 4));
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of ticks(x)) {
    ctx.strokeStyle = T.rule;
    ctx.beginPath();
    ctx.moveTo(X(v), m.t);
    ctx.lineTo(X(v), height - m.b);
    ctx.stroke();
    ctx.fillStyle = T.faint;
    ctx.fillText(label(x, v), X(v), height - m.b + 6);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of ticks(y)) {
    ctx.strokeStyle = T.rule;
    ctx.beginPath();
    ctx.moveTo(m.l, Y(v));
    ctx.lineTo(width - m.r, Y(v));
    ctx.stroke();
    ctx.fillStyle = T.faint;
    ctx.fillText(label(y, v), m.l - 6, Y(v));
  }
  ctx.fillStyle = T.soft;
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  if (x.label) ctx.fillText(x.label, width - m.r, height - 4);
  ctx.save();
  ctx.translate(12, m.t);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  if (y.label) ctx.fillText(y.label, 0, 0);
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.rect(m.l, m.t, width - m.l - m.r, height - m.t - m.b);
  ctx.clip();
  const ok = (p) => Number.isFinite(p[1]) && (!y.log || p[1] > 0) && (!x.log || p[0] > 0);
  for (const s of series) {
    ctx.strokeStyle = s.color;
    ctx.fillStyle = s.color;
    ctx.lineWidth = s.width ?? 2;
    ctx.setLineDash(s.dash ?? []);
    if (s.line !== false) {
      ctx.beginPath();
      let pen = false;
      for (const p of s.pts) {
        if (!ok(p)) {
          pen = false;
          continue;
        }
        const px = X(p[0]), py = Math.max(-1e4, Math.min(1e4, Y(p[1])));
        pen ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
        pen = true;
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    if (s.dots) {
      for (const p of s.pts) {
        if (!ok(p)) continue;
        ctx.beginPath();
        if (s.square) ctx.rect(X(p[0]) - 3.5, Y(p[1]) - 3.5, 7, 7);
        else ctx.arc(X(p[0]), Y(p[1]), s.r ?? 3.5, 0, 2 * Math.PI);
        s.hollow ? ctx.stroke() : ctx.fill();
      }
    }
  }
  ctx.restore();
  ctx.font = `600 12px ${cssColor("--display")}`;
  for (const l of labels) {
    ctx.fillStyle = l.color ?? T.ink;
    ctx.textAlign = l.align ?? "left";
    ctx.textBaseline = l.base ?? "middle";
    ctx.fillText(l.text, l.px ?? X(l.x), l.py ?? Y(l.y));
  }
  return { X, Y, ctx, width, height, m };
}

/** 256-entry diverging colour table: blue ink below zero, paper at zero, pink ink above. */
function divergingLUT() {
  const paper = hexToRgb(T.card), pink = hexToRgb(T.pink), blue = hexToRgb(T.blue);
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const v = (i - 127.5) / 127.5;
    const a = Math.min(1, Math.abs(v) ** 0.85);
    const ink = v > 0 ? pink : blue;
    for (let c = 0; c < 3; c++) lut[3 * i + c] = paper[c] + (ink[c] - paper[c]) * a;
  }
  return lut;
}
let LUT = divergingLUT();

/* ---------------------------------------------------------------------------
 * Hero: the Kuramoto–Sivashinsky waterfall, with a twin one part in a million away.
 * ------------------------------------------------------------------------- */

const ks = (() => {
  const canvas = $("ks");
  const seen = visibility(canvas);
  const H = 420; // rows kept on screen
  let n = 128, length = 100, rowsU = [], rowsD = [], queue = [], gen = 0, paused = false, t = 0;
  let sepPts = [], lastMs = 0, busy = false;
  const buf = document.createElement("canvas");
  let bctx, img;

  const colour = (view, v) => {
    if (view === "u") return Math.round(127.5 + 127.5 * Math.max(-1, Math.min(1, v / 3.2)));
    const a = Math.max(0, Math.min(1, (Math.log10(Math.abs(v) + 1e-12) + 6.5) / 6));
    return Math.round(127.5 + 127.5 * Math.sign(v) * a);
  };
  const paintRow = (row, y, view) => {
    for (let i = 0; i < n; i++) {
      const c = colour(view, row[i]) * 3;
      img.data[4 * i] = LUT[c];
      img.data[4 * i + 1] = LUT[c + 1];
      img.data[4 * i + 2] = LUT[c + 2];
      img.data[4 * i + 3] = 255;
    }
    bctx.putImageData(img, 0, y);
  };
  const repaint = () => {
    const view = radio("ks-view");
    const rows = view === "u" ? rowsU : rowsD;
    bctx.fillStyle = T.card;
    bctx.fillRect(0, 0, n, H);
    rows.forEach((r, i) => paintRow(r, H - rows.length + i, view));
    blit();
  };
  const blit = () => {
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(buf, 0, 0, width, height);
  };
  const push = (u, d) => {
    rowsU.push(u);
    rowsD.push(d);
    if (rowsU.length > H) {
      rowsU.shift();
      rowsD.shift();
    }
    bctx.drawImage(buf, 0, -1);
    paintRow(radio("ks-view") === "u" ? u : d, H - 1, radio("ks-view"));
  };

  async function start() {
    gen++;
    const g = gen;
    length = +$("L").value;
    n = length > 110 ? 256 : length < 30 ? 64 : 128;
    buf.width = n;
    buf.height = H;
    bctx = buf.getContext("2d");
    img = bctx.createImageData(n, 1);
    rowsU = [];
    rowsD = [];
    queue = [];
    sepPts = [];
    t = 0;
    const r = await runtime.call("ks_start", { length, n, seed: length === 100 ? 0 : 7 });
    if (g !== gen) return;
    rowsU.push(r.u);
    rowsD.push(r.u.map(() => 1e-6));
    repaint();
    pump(g);
  }

  async function pump(g) {
    while (g === gen) {
      if (!seen.on || paused || queue.length > 8 || busy) {
        await frame();
        continue;
      }
      busy = true;
      const r = await runtime.call("ks_advance", { rows: 4, every: 2 }).finally(() => (busy = false));
      if (g !== gen) return;
      lastMs = r.ms / 8;
      r.u.forEach((u, i) => queue.push([u, r.d[i]]));
      sepPts.push(...r.sep);
      t = r.t;
    }
  }

  function lyapunov() {
    const pts = sepPts.filter((p) => p[0] > 25);
    if (pts.length < 20) return null;
    const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length, my = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    let sxy = 0, sxx = 0;
    for (const [x, y] of pts) {
      sxy += (x - mx) * (y - my);
      sxx += (x - mx) ** 2;
    }
    return { slope: (sxy / sxx) * Math.LN10, mx, my };
  }

  function drawSep() {
    const tmax = Math.max(50, t);
    const ymax = Math.max(2, ...sepPts.map((p) => p[1]));
    const fit = lyapunov();
    const series = [{ pts: sepPts, color: T.pink, width: 2 }];
    if (fit) {
      const s = fit.slope / Math.LN10;
      series.push({ pts: [[25, fit.my + s * (25 - fit.mx)], [tmax, fit.my + s * (tmax - fit.mx)]], color: T.ink, width: 1, dash: [4, 4] });
    }
    chart($("sep"), {
      x: { min: 0, max: tmax, label: "t", count: 4 },
      y: { min: 0, max: ymax * 1.08, label: "growth (powers of 10)", count: 3 },
      series,
      margin: { b: 30, l: 40 },
    });
    tally($("ks-tally"), [
      ["Time", formatNumber(t, 4)],
      ["Modes", `${n}, ⅔ kept`],
      ["Per time step", `${lastMs.toFixed(2)} ms`],
      ["Lyapunov exponent", fit ? fit.slope.toFixed(3) : "measuring", "pink"],
    ]);
  }

  let last = 0;
  (function loop(now) {
    if (queue.length && (!reduced || now - last > 250)) {
      const take = queue.length > 6 ? 2 : 1;
      for (let i = 0; i < take; i++) push(...queue.shift());
      blit();
      last = now;
      if (Math.round(now / 100) % 3 === 0) drawSep();
    }
    requestAnimationFrame(loop);
  })(0);

  $("L").addEventListener("input", () => {
    const L = +$("L").value;
    $("L-out").textContent = `${L} (${(L / Math.PI).toFixed(1)}π)`;
  });
  $("L").addEventListener("change", start);
  $("ks-restart").addEventListener("click", start);
  $("ks-pause").addEventListener("click", () => {
    paused = !paused;
    $("ks-pause").textContent = paused ? "Resume" : "Pause";
  });
  document.querySelectorAll('input[name="ks-view"]').forEach((el) => el.addEventListener("change", repaint));
  canvas.addEventListener("click", (e) => {
    const r = canvas.getBoundingClientRect();
    runtime.call("ks_nudge", { x: ((e.clientX - r.left) / r.width) * length });
  });
  $("L").dispatchEvent(new Event("input"));
  if (reduced) paused = false;
  return { start, repaint: () => bctx && repaint(), drawSep };
})();

/* ---------------------------------------------------------------------------
 * Butterflies.
 * ------------------------------------------------------------------------- */

const butterfly = (() => {
  let data = null, hover = null;
  const canvas = $("fly");
  function draw() {
    if (!data) return;
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.fillStyle = T.card;
    ctx.fillRect(0, 0, width, height);
    const n = data.order.length, stages = data.stages.length;
    const left = width < 520 ? 54 : 86, right = 78, top = 20, bottom = 18;
    const colW = (width - left - right) / (stages - 1);
    const rowH = (height - top - bottom) / (n - 1);
    const X = (s) => left + s * colW, Y = (i) => top + i * rowH;
    ctx.font = `500 11px ${cssColor("--display")}`;
    // Which earlier nodes feed the hovered one.
    const lit = new Set();
    if (hover) {
      const walk = (s, i) => {
        lit.add(`${s},${i}`);
        if (s === 0) return;
        const m = 2 ** (s - 1), base = Math.floor(i / (2 * m)) * 2 * m, j = (i - base) % m;
        walk(s - 1, base + j);
        walk(s - 1, base + j + m);
      };
      walk(hover[0], hover[1]);
    }
    for (let s = 1; s < stages; s++) {
      const m = 2 ** (s - 1);
      for (let i = 0; i < n; i++) {
        const base = Math.floor(i / (2 * m)) * 2 * m, j = (i - base) % m;
        for (const src of [base + j, base + j + m]) {
          const on = lit.has(`${s},${i}`) && lit.has(`${s - 1},${src}`);
          ctx.strokeStyle = on ? T.ink : T.strong;
          ctx.lineWidth = on ? 1.6 : 0.7;
          ctx.globalAlpha = hover && !on ? 0.35 : 1;
          ctx.beginPath();
          ctx.moveTo(X(s - 1) + 4, Y(src));
          ctx.lineTo(X(s) - 4, Y(i));
          ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;
    data.stages.forEach(([re, im], s) => {
      const peak = Math.max(1e-9, ...re.map(Math.abs), ...im.map(Math.abs));
      const barMax = Math.min(colW * 0.42, 34);
      for (let i = 0; i < n; i++) {
        const x = X(s), y = Y(i);
        ctx.fillStyle = lit.has(`${s},${i}`) ? T.ink : T.faint;
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, 2 * Math.PI);
        ctx.fill();
        {
          const a = (re[i] / peak) * barMax, b = (im[i] / peak) * barMax;
          ctx.fillStyle = T.pink;
          ctx.fillRect(x + 5, y - 3, Math.abs(a), 2.6);
          ctx.fillStyle = T.blue;
          ctx.fillRect(x + 5, y + 0.6, Math.abs(b), 2.6);
          if (a < 0 || b < 0) {
            // A hollow tick marks negative values.
            ctx.fillStyle = T.card;
            if (a < 0) ctx.fillRect(x + 5 + Math.abs(a) - 1.5, y - 2.4, 1.2, 1.4);
            if (b < 0) ctx.fillRect(x + 5 + Math.abs(b) - 1.5, y + 1.2, 1.2, 1.4);
          }
        }
      }
    });
    ctx.fillStyle = T.soft;
    ctx.textBaseline = "middle";
    const bits = Math.log2(n);
    for (let i = 0; i < n; i++) {
      ctx.textAlign = "right";
      const k = data.order[i];
      ctx.fillText(width < 520 ? `x${k}` : `x${k}  ${k.toString(2).padStart(bits, "0")}`, X(0) - 8, Y(i));
      ctx.textAlign = "left";
      ctx.fillText(`X${i}`, X(stages - 1) + 46, Y(i));
    }
    canvas._geom = { X, Y, n, stages, colW, rowH };
  }
  async function load() {
    data = await runtime.call("transform", { n: 16, kind: radio("sig") });
    draw();
  }
  canvas.addEventListener("pointermove", (e) => {
    const g = canvas._geom;
    if (!g) return;
    const r = canvas.getBoundingClientRect();
    const s = Math.round((e.clientX - r.left - g.X(0)) / g.colW), i = Math.round((e.clientY - r.top - g.Y(0)) / g.rowH);
    const next = s >= 0 && s < g.stages && i >= 0 && i < g.n ? [s, i] : null;
    if (String(next) !== String(hover)) {
      hover = next;
      draw();
    }
  });
  canvas.addEventListener("pointerleave", () => {
    hover = null;
    draw();
  });
  document.querySelectorAll('input[name="sig"]').forEach((el) => el.addEventListener("change", load));
  return { load, draw };
})();

/* ---------------------------------------------------------------------------
 * Benchmark.
 * ------------------------------------------------------------------------- */

const COLOURS = () => ({ "naive DFT": T.faint, recursive: T.blue, iterative: T.pink, "numpy.fft": T.ink });
let browserBench = null;
async function drawBench() {
  const d = await saved;
  const series = [];
  const labels = [];
  const C = COLOURS();
  for (const [name, rows] of Object.entries(d.benchmark)) {
    series.push({ pts: rows.map(([n, t]) => [n, t * 1e3]), color: C[name], width: name === "iterative" ? 2.6 : 1.6, dots: true, r: 2.2 });
    const [n, t] = rows[rows.length - 1];
    labels.push({ x: n, y: t * 1e3, text: name, color: C[name], align: "right", base: "bottom" });
  }
  if (browserBench) {
    for (const [name, rows] of Object.entries(browserBench)) {
      series.push({ pts: rows.map(([n, t]) => [n, t * 1e3]), color: C[name], width: 1.4, dash: [5, 4] });
    }
  }
  chart($("bench"), {
    x: { min: 8, max: 2 ** 20, log: true, label: "N", fmt: (v) => (v >= 1024 ? `${v / 1024}k`.replace("1024k", "1M") : String(v)), ticks: [8, 64, 512, 4096, 32768, 262144], },
    y: { min: 1e-3, max: 1e3, log: true, label: "milliseconds" },
    series,
    labels: labels.map((l) => ({ ...l, py: undefined })),
  });
}
$("bench-run").addEventListener("click", async () => {
  const b = $("bench-run");
  b.disabled = true;
  b.textContent = "Timing…";
  browserBench = await runtime.call("bench", { max_pow: 13 });
  await drawBench();
  const it = browserBench.iterative.at(-1), nv = browserBench["naive DFT"].at(-1);
  $("bench-caption").textContent = `Dashed lines: this browser, through Pyodide. Here a ${it[0].toLocaleString()}-point FFT takes ${(it[1] * 1e3).toFixed(2)} ms, and the naive DFT needs ${(nv[1] * 1e3).toFixed(1)} ms for only ${nv[0].toLocaleString()} points. Solid lines: CPython on a laptop.`;
  b.textContent = "Time it again";
  b.disabled = false;
});

/* ---------------------------------------------------------------------------
 * Differentiation.
 * ------------------------------------------------------------------------- */

let diffResult = null;
async function updateDiff() {
  const fn = radio("fn"), n = +$("N").value, keep = $("nyq").checked;
  $("N-out").textContent = n;
  diffResult = await runtime.call("derivative", { fn, n, keep_nyquist: keep, fd: 4 });
  drawDiff();
}
async function drawDiff() {
  const r = diffResult;
  if (!r) return;
  const fn = radio("fn"), n = +$("N").value;
  const lo = Math.min(...r.fine_df), hi = Math.max(...r.fine_df), pad = 0.15 * (hi - lo || 1);
  chart($("dplot"), {
    x: { min: 0, max: 2 * Math.PI, label: "x", ticks: [0, Math.PI / 2, Math.PI, 1.5 * Math.PI, 2 * Math.PI], fmt: (v) => ["0", "π/2", "π", "3π/2", "2π"][Math.round(v / (Math.PI / 2))] },
    y: { min: lo - pad, max: hi + pad, label: "f′(x)" },
    series: [
      { pts: r.fine_x.map((x, i) => [x, r.fine_df[i]]), color: T.ink, width: 1.4 },
      { pts: r.x.map((x, i) => [x, r.fd[i]]), color: T.blue, line: false, dots: true, square: true },
      { pts: r.x.map((x, i) => [x, r.spectral[i]]), color: T.pink, line: false, dots: true, r: 4 },
    ],
    labels: [
      { px: 64, py: 22, text: "● spectral", color: T.pink },
      { px: 150, py: 22, text: "■ 4th-order difference", color: T.blue },
    ],
  });
  const d = await saved;
  const rows = d.convergence[fn];
  const series = [
    { pts: rows.map((q) => [q.n, Math.max(q.spectral, 1e-16)]), color: T.pink, width: 2.6, dots: true, r: 2.5 },
    ...[2, 4, 6].map((p, i) => ({ pts: rows.map((q) => [q.n, q[`fd${p}`]]), color: T.blue, width: 1 + i * 0.6, dash: i === 0 ? [3, 3] : i === 1 ? [] : [8, 3] })),
    { pts: [[n, 1e-17], [n, 1e3]], color: T.strong, width: 1, dash: [2, 3] },
    { pts: [[n, Math.max(r.err_spectral, 1e-16)]], color: T.pink, line: false, dots: true, r: 5.5, hollow: true },
    { pts: [[n, r.err_fd]], color: T.blue, line: false, dots: true, r: 5.5, hollow: true },
  ];
  const fd = rows.at(-1);
  chart($("conv"), {
    x: { min: 0, max: 128, label: "N", ticks: [0, 32, 64, 96, 128] },
    y: { min: 1e-16, max: 10, log: true, label: "max error", count: 6 },
    series,
    labels: [
      { x: 70, y: 3e-15, text: "spectral", color: T.pink, base: "bottom" },
      { x: 100, y: rows.find((q) => q.n === 96).fd2 * 3, text: "order 2", color: T.blue, base: "bottom" },
      { x: 100, y: rows.find((q) => q.n === 96).fd6 / 4, text: "order 6", color: T.blue, base: "top" },
    ],
  });
  void fd;
  tally($("d-tally"), [
    ["Spectral error", sci(r.err_spectral), "pink"],
    ["4th-order error", sci(r.err_fd), "blue"],
    ["Imaginary part", r.imag < 1e-13 ? "none" : sci(r.imag)],
  ]);
  $("nyq-imag").textContent = $("nyq").checked
    ? `with N = ${n}, its imaginary part reaches ${sci(r.imag)}`
    : "tick the box above to see by how much";
}
$("N").addEventListener("input", updateDiff);
$("nyq").addEventListener("change", updateDiff);
document.querySelectorAll('input[name="fn"]').forEach((el) => el.addEventListener("change", updateDiff));

/* ---------------------------------------------------------------------------
 * Aliasing.
 * ------------------------------------------------------------------------- */

let aliasResult = null;
async function updateAlias() {
  const k1 = +$("k1").value, k2 = +$("k2").value, pad = $("pad").checked;
  $("k1-out").textContent = k1;
  $("k2-out").textContent = k2;
  aliasResult = await runtime.call("aliasing", { k1, k2, n: 32, pad });
  drawAlias();
}
function drawAlias() {
  const r = aliasResult;
  if (!r) return;
  const k1 = +$("k1").value, k2 = +$("k2").value, pad = $("pad").checked;
  const sum = k1 + k2, folds = sum > 16, ghost = 32 - sum;
  const c = chart($("alias"), {
    x: { min: -0.8, max: 20.8, label: "frequency k", ticks: [0, 4, 8, 12, 16, 20] },
    y: { min: 0, max: 1.15, label: "amplitude", ticks: [0, 0.25, 0.5, 0.75, 1] },
  });
  const { ctx, X, Y } = c;
  // The grid can only hold k ≤ N/2 = 16.
  ctx.fillStyle = T.rule;
  ctx.globalAlpha = 0.5;
  ctx.fillRect(X(16.5), Y(1.15), X(20.8) - X(16.5), Y(0) - Y(1.15));
  ctx.globalAlpha = 1;
  ctx.fillStyle = T.faint;
  ctx.font = `500 11.5px ${cssColor("--display")}`;
  ctx.textAlign = "left";
  ctx.fillText("beyond N/2", X(16.8), Y(1.08));
  const w = (X(1) - X(0)) * 0.62;
  for (const [k, v] of r.true) {
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([3, 3]);
    ctx.strokeRect(X(k) - w / 2, Y(v), w, Y(0) - Y(v));
    ctx.setLineDash([]);
  }
  r.amp.forEach((a, k) => {
    if (a < 1e-9) return;
    const wrong = folds && !pad && k === ghost && !r.true.some(([kk]) => kk === k);
    ctx.fillStyle = wrong ? T.yellow : T.pink;
    ctx.fillRect(X(k) - w / 2 + 2, Y(a), w - 4, Y(0) - Y(a));
  });
  if (folds && !pad) {
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    const y = Y(0.62);
    ctx.moveTo(X(sum), Y(0.52));
    ctx.quadraticCurveTo(X(16), Y(0.95), X(ghost), y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(X(ghost), y);
    ctx.lineTo(X(ghost) + 7, y - 6);
    ctx.moveTo(X(ghost), y);
    ctx.lineTo(X(ghost) + 8, y + 3);
    ctx.stroke();
  }
  const cap = $("alias-caption");
  if (!folds) cap.textContent = `cos(${k1}x) · cos(${k2}x) = ½cos(${sum}x) + ½cos(${Math.abs(k1 - k2)}x). Both fit under N/2 = 16, so the grid gets it right: pink bars sit in the dashed outlines.`;
  else if (pad) cap.textContent = `On a 48-point grid, k = ${sum} is representable, so it doesn't fold. Truncating back to 32 points drops it cleanly instead of moving it: nothing appears at k = ${ghost}.`;
  else cap.innerHTML = `k₁ + k₂ = ${sum} is above N/2 = 16. On 32 points the grid can't tell e<sup>i${sum}x</sup> from e<sup>−i${ghost}x</sup>, so that energy lands at k = ${ghost} (yellow), a frequency the true product doesn't have.`;
}
["k1", "k2"].forEach((id) => $(id).addEventListener("input", updateAlias));
$("pad").addEventListener("change", updateAlias);

async function drawAliasNS() {
  const d = (await saved).aliasing;
  const k = d.initial.map((_, i) => i + 1);
  chart($("alias-ns"), {
    x: { min: 1, max: 32, log: true, label: "k", ticks: [1, 2, 4, 8, 16, 32], fmt: String },
    y: { min: 1e-14, max: 1, log: true, label: "E(k)", count: 5 },
    series: [
      { pts: [[64 / 3, 1e-20], [64 / 3, 10]], color: T.strong, width: 1, dash: [2, 3] },
      { pts: k.map((kk, i) => [kk, d.initial[i]]), color: T.faint, width: 1.4 },
      { pts: k.map((kk, i) => [kk, d.dealiased.spectra["0.5"][i]]), color: T.blue, width: 2.4 },
      { pts: k.map((kk, i) => [kk, d.aliased.spectra["0.5"][i]]), color: T.yellow, width: 2.4 },
    ],
    labels: [
      { x: 2.3, y: 3e-12, text: "start", color: T.faint },
      { x: 2.3, y: 3e-13, text: "aliased, t = 0.5", color: T.yellow },
      { x: 2.3, y: 3e-14, text: "2/3 rule, t = 0.5", color: T.blue },
      { x: 64 / 3, y: 0.3, text: "N/3", color: T.faint, align: "right" },
    ],
  });
}

/* ---------------------------------------------------------------------------
 * Navier–Stokes.
 * ------------------------------------------------------------------------- */

const ns = (() => {
  const canvas = $("ns");
  const seen = visibility(canvas);
  let gen = 0, paused = false, last = null, specMax = 1;
  const buf = document.createElement("canvas");
  function drawField(f) {
    const n = f.n;
    if (buf.width !== n) {
      buf.width = n;
      buf.height = n;
    }
    const bytes = Uint8Array.from(atob(f.field), (c) => c.charCodeAt(0));
    const bctx = buf.getContext("2d");
    const img = bctx.createImageData(n, n);
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const c = bytes[(n - 1 - y) * n + x] * 3, o = 4 * (y * n + x);
        img.data[o] = LUT[c];
        img.data[o + 1] = LUT[c + 1];
        img.data[o + 2] = LUT[c + 2];
        img.data[o + 3] = 255;
      }
    }
    bctx.putImageData(img, 0, 0);
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(buf, 0, 0, width, height);
  }
  function drawSpectrum(f) {
    const pts = f.k.map((k, i) => [k, f.E[i]]).filter((p) => p[1] > 0);
    specMax = Math.max(...pts.map((p) => p[1]));
    const anchor = pts.find((p) => p[0] >= 8) ?? pts[0];
    const ref = [[anchor[0] / 1.5, anchor[1] * 2 * 1.5 ** 3], [anchor[0] * 4, (anchor[1] * 2) / 64]];
    chart($("nsspec"), {
      x: { min: 1, max: f.n / 2, log: true, label: "k", ticks: [1, 2, 4, 8, 16, 32, 64].filter((v) => v <= f.n / 2), fmt: String },
      y: { min: specMax * 1e-12, max: specMax * 3, log: true, label: "E(k)", count: 5 },
      series: [
        { pts: [[f.n / 3, 1e-30], [f.n / 3, 1e3]], color: T.strong, width: 1, dash: [2, 3] },
        { pts: ref, color: T.ink, width: 1, dash: [5, 4] },
        { pts, color: T.pink, width: 2.4 },
      ],
      labels: [{ x: ref[1][0], y: ref[1][1], text: "k⁻³", color: T.soft, base: "top" }],
    });
  }
  function show(f) {
    if (f.blown) {
      tally($("ns-tally"), [["Time", formatNumber(f.t, 3)], ["Energy", f.energy ? `× ${sci(f.energy)}` : "overflow", "pink"]]);
      $("ns-caption").textContent = `Without dealiasing the flow blew up at t = ${formatNumber(f.t, 3)}: aliased products kept adding energy that inviscid flow is supposed to conserve. Restart to try again, or turn dealiasing back on.`;
      paused = true;
      $("ns-pause").textContent = "Resume";
      return;
    }
    last = f;
    drawField(f);
    drawSpectrum(f);
    const rows = [
      ["Time", formatNumber(f.t, 3)],
      ["Energy", `${(100 * f.energy).toFixed(f.energy > 0.999 ? 3 : 1)}%`],
      ["Enstrophy", `${(100 * f.enstrophy).toFixed(1)}%`],
      ["Per frame", `${Math.round(f.ms)} ms`],
    ];
    if (f.tg_error !== undefined) rows.push(["Error vs exact", sci(f.tg_error), "pink"]);
    tally($("ns-tally"), rows);
  }
  async function start() {
    gen++;
    const g = gen;
    paused = false;
    $("ns-pause").textContent = "Pause";
    const off = $("ns-alias").checked;
    const preset = radio("flow");
    const n = +radio("grid");
    const nu = off ? 0 : preset === "taylor-green" ? 0.01 : n === 128 ? 2e-4 : 5e-4;
    const f = await nsWorker().call("ns_start", { preset, n, nu, dealias: !off });
    if (g !== gen) return;
    show(f);
    if (!off) $("ns-caption").innerHTML = captionDefault;
    loop(g);
  }
  async function loop(g) {
    while (g === gen) {
      if (!seen.on || paused) {
        await frame();
        continue;
      }
      const f = await nsWorker().call("ns_advance", { span: last?.n === 128 ? 0.05 : 0.1, max_steps: 12 });
      if (g !== gen) return;
      show(f);
      if (reduced) await new Promise((r) => setTimeout(r, 400));
    }
  }
  const captionDefault = $("ns-caption").innerHTML;
  document.querySelectorAll('input[name="flow"], input[name="grid"]').forEach((el) => el.addEventListener("change", start));
  $("ns-alias").addEventListener("change", start);
  $("ns-restart").addEventListener("click", start);
  $("ns-pause").addEventListener("click", () => {
    paused = !paused;
    $("ns-pause").textContent = paused ? "Resume" : "Pause";
  });
  return { start, redraw: () => last && show(last) };
})();

/* ---------------------------------------------------------------------------
 * Listen: spectrogram and pitch.
 * ------------------------------------------------------------------------- */

const audio = (() => {
  const ROWS = 192, COLS = 420, FMIN = 55, FMAX = 5000;
  const canvas = $("spec");
  const buf = document.createElement("canvas");
  buf.width = COLS;
  buf.height = ROWS;
  const bctx = buf.getContext("2d");
  let pitches = new Array(COLS).fill(null);
  let ctxA = null, analyser = null, stream = null, running = false, busy = false, samples = null, stopTimer = null;

  const inkLUT = () => {
    const paper = hexToRgb(T.card), blue = hexToRgb(T.blue), ink = hexToRgb(T.ink);
    return (a) => (a < 0.75 ? paper.map((p, c) => p + (blue[c] - p) * (a / 0.75)) : blue.map((b, c) => b + (ink[c] - b) * ((a - 0.75) / 0.25)));
  };
  let shade = inkLUT();
  function clear() {
    bctx.fillStyle = T.card;
    bctx.fillRect(0, 0, COLS, ROWS);
    pitches = new Array(COLS).fill(null);
    draw();
  }
  function column(db) {
    bctx.drawImage(buf, -1, 0);
    const img = bctx.createImageData(1, ROWS);
    for (let r = 0; r < ROWS; r++) {
      const a = Math.max(0, Math.min(1, (db[r] + 80) / 62));
      const [R, G, B] = shade(a);
      const o = 4 * (ROWS - 1 - r);
      img.data[o] = R;
      img.data[o + 1] = G;
      img.data[o + 2] = B;
      img.data[o + 3] = 255;
    }
    bctx.putImageData(img, COLS - 1, 0);
  }
  function draw() {
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(buf, 0, 0, width, height);
    const Y = (f) => height - (Math.log(f / FMIN) / Math.log(FMAX / FMIN)) * height;
    ctx.font = `500 11px ${cssColor("--display")}`;
    ctx.fillStyle = T.faint;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (const f of [110, 220, 440, 880, 1760, 3520]) {
      ctx.fillRect(0, Y(f), 6, 1);
      ctx.fillText(`${f} Hz`, 9, Y(f));
    }
    ctx.strokeStyle = T.pink;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    let pen = false;
    pitches.forEach((p, i) => {
      if (!p) return (pen = false);
      const x = ((i + 0.5) / COLS) * width;
      pen ? ctx.lineTo(x, Y(p)) : ctx.moveTo(x, Y(p));
      pen = true;
    });
    ctx.stroke();
  }
  function readout(r) {
    if (!r.f0) {
      $("note").textContent = "";
      $("cents").textContent = "";
      $("hz").textContent = r.level < -55 ? "quiet" : "no clear pitch";
      return;
    }
    $("note").textContent = r.note;
    const c = Math.round(r.cents);
    $("cents").textContent = c === 0 ? "in tune" : `${c > 0 ? "+" : "−"}${Math.abs(c)} cents`;
    $("cents").className = `cents ${c > 3 ? "sharp" : c < -3 ? "flat" : ""}`;
    $("hz").textContent = `${r.f0.toFixed(1)} Hz`;
  }
  async function tick() {
    if (!running) return;
    if (!busy) {
      analyser.getFloatTimeDomainData(samples);
      busy = true;
      runtime
        .call("audio_frame", { samples: Array.from(samples, (v) => Math.round(v * 1e5) / 1e5), rate: ctxA.sampleRate, rows: ROWS })
        .then((r) => {
          column(r.db);
          pitches.shift();
          pitches.push(r.f0);
          draw();
          readout(r);
        })
        .finally(() => (busy = false));
    }
    requestAnimationFrame(tick);
  }
  function begin(source) {
    analyser = ctxA.createAnalyser();
    analyser.fftSize = 2048;
    samples = new Float32Array(analyser.fftSize);
    source.connect(analyser);
    running = true;
    $("stop").hidden = false;
    $("mic").disabled = $("tune").disabled = true;
    tick();
  }
  function stop() {
    running = false;
    clearTimeout(stopTimer);
    stream?.getTracks().forEach((t) => t.stop());
    stream = null;
    ctxA?.close();
    ctxA = null;
    $("stop").hidden = true;
    $("mic").disabled = $("tune").disabled = false;
  }
  $("mic").addEventListener("click", async () => {
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    } catch (e) {
      $("audio-caption").textContent = `The microphone isn't available (${e.message}). Allow it in the address bar and try again, or play the test tune instead.`;
      return;
    }
    ctxA = new AudioContext();
    begin(ctxA.createMediaStreamSource(stream));
  });
  $("tune").addEventListener("click", async () => {
    const { notes, durations } = await runtime.call("melody", {});
    ctxA = new AudioContext();
    const mix = ctxA.createGain();
    const out = ctxA.createGain();
    out.gain.value = 0.25;
    mix.connect(out).connect(ctxA.destination);
    // A reedy tone: the fundamental plus decaying overtones.
    const wave = ctxA.createPeriodicWave(new Float32Array(8), Float32Array.from([0, 1, 0.55, 0.4, 0.3, 0.18, 0.12, 0.08]));
    let at = ctxA.currentTime + 0.1;
    notes.forEach((f, i) => {
      const o = ctxA.createOscillator(), g = ctxA.createGain();
      o.setPeriodicWave(wave);
      o.frequency.value = f;
      g.gain.setValueAtTime(0, at);
      g.gain.linearRampToValueAtTime(0.8, at + 0.02);
      g.gain.setValueAtTime(0.8, at + durations[i] - 0.05);
      g.gain.linearRampToValueAtTime(0, at + durations[i] - 0.01);
      o.connect(g).connect(mix);
      o.start(at);
      o.stop(at + durations[i]);
      at += durations[i];
    });
    begin(mix);
    stopTimer = setTimeout(stop, (at - ctxA.currentTime + 0.6) * 1000);
  });
  $("stop").addEventListener("click", stop);
  return { clear, retheme: () => (shade = inkLUT()) };
})();

/* ---------------------------------------------------------------------------
 * Start-up and theme changes.
 * ------------------------------------------------------------------------- */

saved.then((d) => {
  const s = d.turbulence?.slopes;
  if (s) $("turb-slope").textContent = formatNumber(s["2"], 2);
});

function redrawAll() {
  T = theme();
  LUT = divergingLUT();
  audio.retheme();
  ks.repaint();
  ks.drawSep();
  butterfly.draw();
  drawBench();
  drawDiff();
  drawAlias();
  drawAliasNS();
  ns.redraw();
}
onThemeChange(redrawAll);
new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
let resizeTimer;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(redrawAll, 150);
});

audio.clear();
drawBench();
drawAliasNS();
runtime.ready.then(async () => {
  ks.start();
  butterfly.load();
  updateDiff();
  updateAlias();
  ns.start();
});
