import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, hexToRgb, mix, onThemeChange } from "../../shared/ui.js";

const own = [
  "folio/__init__.py", "folio/data.py", "folio/dist.py", "folio/stats.py", "folio/covariance.py", "folio/qp.py",
  "folio/frontier.py", "folio/risk.py", "folio/sharpe.py", "folio/backtest.py", "folio/riskparity.py",
  "folio/blacklitterman.py", "folio/cvar.py", "web/__init__.py", "web/bridge.py",
  "data/prices.csv", "data/dtb3.csv", "data/tickers.json",
].map((path) => ({ url: `../${path}`, path }));
// project 15's interior-point solver, mounted where folio/cvar.py imports it from
const lp = ["__init__.py", "ipm.py", "certify.py", "linalg.py"].map((f) => ({ url: `../../15-lp-solver/lp/${f}`, path: `lp/${f}` }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files: [...own, ...lp], entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every chart below is computed in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const backtestP = fetch("../data/web/backtest.json").then((r) => r.json());

// ---------------------------------------------------------------- formatting
const minus = (s) => String(s).replace(/-/g, "−");
const pct = (x, d = 1) => (x === null || x === undefined || Number.isNaN(x) ? "–" : minus(`${(x * 100).toFixed(d)}%`));
const num = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x) ? "–" : minus(x.toFixed(d)));
const pshort = (p) => (p === null || p === undefined ? "–" : p < 0.001 ? "< 0.001" : p.toFixed(3));
const thousands = (n) => n.toLocaleString("en-US");
const longDate = (iso) => {
  const d = new Date(`${iso}T12:00:00Z`);
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
};
const monthYear = (iso) => new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-GB", { month: "short", year: "numeric", timeZone: "UTC" });

function colors() {
  return {
    ink: cssColor("--ink"), soft: cssColor("--ink-soft"), faint: cssColor("--ink-faint"), rule: cssColor("--rule"),
    sheet: cssColor("--sheet"), surface: cssColor("--surface"), intaglio: cssColor("--intaglio"), intaglioSoft: cssColor("--intaglio-soft"),
    serial: cssColor("--serial"), steel: cssColor("--steel"), bronze: cssColor("--bronze"),
    green: cssColor("--green-zone"), yellow: cssColor("--yellow-zone"), red: cssColor("--red-zone"),
  };
}
/** Blend two hex colours, t = 0 gives a and t = 1 gives b. */
function blend(a, b, t) {
  const [r, g, bl] = mix(hexToRgb(a), hexToRgb(b), t);
  return `rgb(${r}, ${g}, ${bl})`;
}
const MONO = (px) => `${px}px "DM Mono", ui-monospace, monospace`;
const SERIF = (px) => `${px}px "Libre Caslon Text", Georgia, serif`;

/** Run calls one at a time and drop any request superseded while waiting. */
function latest(fn) {
  let running = false;
  let queued = null;
  return async function call(...args) {
    if (running) {
      queued = args;
      return;
    }
    running = true;
    try {
      await fn(...args);
    } finally {
      running = false;
      if (queued) {
        const a = queued;
        queued = null;
        call(...a);
      }
    }
  };
}

function niceTicks(a, b, n = 5) {
  const span = b - a;
  if (!(span > 0)) return [a];
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= step0) || mag * 10;
  const out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

/** A plotting frame: scales, gridlines and tick labels. */
function frame(canvas, { x0, x1, y0, y1, xlog = false, ylog = false, pad = {}, xfmt = (v) => num(v, 1), yfmt = (v) => num(v, 1), xticks, yticks, grid = true }) {
  const { ctx, width, height } = fitCanvas(canvas);
  const c = colors();
  const p = { l: 46, r: 12, t: 12, b: 26, ...pad };
  ctx.clearRect(0, 0, width, height);
  const fx = xlog ? Math.log10 : (v) => v;
  const fy = ylog ? Math.log10 : (v) => v;
  const X = (v) => p.l + ((fx(v) - fx(x0)) / (fx(x1) - fx(x0))) * (width - p.l - p.r);
  const Y = (v) => height - p.b - ((fy(v) - fy(y0)) / (fy(y1) - fy(y0))) * (height - p.t - p.b);
  const invX = (px) => {
    const t = (px - p.l) / (width - p.l - p.r);
    return xlog ? 10 ** (Math.log10(x0) + t * (Math.log10(x1) - Math.log10(x0))) : x0 + t * (x1 - x0);
  };
  const invY = (py) => {
    const t = (height - p.b - py) / (height - p.t - p.b);
    return ylog ? 10 ** (Math.log10(y0) + t * (Math.log10(y1) - Math.log10(y0))) : y0 + t * (y1 - y0);
  };
  const xt = xticks || (xlog ? logTicks(x0, x1) : niceTicks(x0, x1, Math.max(3, Math.floor((width - p.l - p.r) / 90))));
  const yt = yticks || (ylog ? logTicks(y0, y1) : niceTicks(y0, y1, Math.max(3, Math.floor((height - p.t - p.b) / 50))));
  ctx.font = MONO(10);
  ctx.textBaseline = "middle";
  ctx.lineWidth = 1;
  for (const v of yt) {
    const y = Math.round(Y(v)) + 0.5;
    if (grid) {
      ctx.strokeStyle = c.rule;
      ctx.setLineDash([1, 3]);
      ctx.beginPath();
      ctx.moveTo(p.l, y);
      ctx.lineTo(width - p.r, y);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = c.faint;
    ctx.textAlign = "right";
    ctx.fillText(minus(yfmt(v)), p.l - 6, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of xt) {
    const x = Math.round(X(v)) + 0.5;
    if (grid) {
      ctx.strokeStyle = c.rule;
      ctx.setLineDash([1, 3]);
      ctx.beginPath();
      ctx.moveTo(x, p.t);
      ctx.lineTo(x, height - p.b);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = c.faint;
    ctx.fillText(minus(xfmt(v)), x, height - p.b + 6);
  }
  ctx.strokeStyle = c.soft;
  ctx.beginPath();
  ctx.moveTo(p.l + 0.5, p.t);
  ctx.lineTo(p.l + 0.5, height - p.b + 0.5);
  ctx.lineTo(width - p.r, height - p.b + 0.5);
  ctx.stroke();
  return { ctx, c, X, Y, invX, invY, width, height, p };
}

function logTicks(a, b) {
  const out = [];
  for (let e = Math.floor(Math.log10(a)); e <= Math.ceil(Math.log10(b)); e++) {
    for (const k of [1, 2, 5]) {
      const v = k * 10 ** e;
      if (v >= a * 0.999 && v <= b * 1.001) out.push(v);
    }
  }
  return out.length >= 2 ? out : [a, b];
}

function line(ctx, pts, color, width = 1.5, dash = []) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  let pen = false;
  for (const [x, y] of pts) {
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      pen = false;
      continue;
    }
    if (pen) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
    pen = true;
  }
  ctx.stroke();
  ctx.setLineDash([]);
}

function dot(ctx, x, y, r, fill, stroke = null, lw = 1.5) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lw;
    ctx.stroke();
  }
}

function dl(rows) {
  return `<dl>${rows.map(([k, v, cls]) => `<dt>${k}</dt><dd${cls ? ` class="${cls}"` : ""}>${v}</dd>`).join("")}</dl>`;
}

// ---------------------------------------------------------------- state
let info = null;
let M = null;
let BT = null;
const state = { frontierEnd: null, rosetteW: null, rosetteLabel: "" };
const redraws = [];
const onRedraw = (fn) => redraws.push(fn);
const redrawAll = () => redraws.forEach((f) => f());
onThemeChange(() => requestAnimationFrame(redrawAll));
window.addEventListener("resize", debounce(redrawAll, 120));
new MutationObserver(() => requestAnimationFrame(redrawAll)).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

// ---------------------------------------------------------------- hero: guilloché border and rosette
function drawBorder() {
  const canvas = $("border");
  const { ctx, width, height } = fitCanvas(canvas);
  const c = colors();
  ctx.clearRect(0, 0, width, height);
  const bands = [
    { inset: 8, amp: 3.2, wave: 17, lines: 7, color: c.intaglio, alpha: 0.75 },
    { inset: 20, amp: 2.2, wave: 9, lines: 5, color: c.intaglio, alpha: 0.45 },
  ];
  for (const b of bands) {
    ctx.globalAlpha = b.alpha;
    ctx.strokeStyle = b.color;
    ctx.lineWidth = 0.6;
    const w = width - 2 * b.inset;
    const h = height - 2 * b.inset;
    const per = 2 * (w + h);
    for (let k = 0; k < b.lines; k++) {
      const phase = (k / b.lines) * Math.PI * 2;
      ctx.beginPath();
      for (let s = 0; s <= per; s += 1.5) {
        const off = b.amp * Math.sin((s / b.wave) * Math.PI * 2 + phase);
        let x;
        let y;
        if (s < w) [x, y] = [b.inset + s, b.inset + off];
        else if (s < w + h) [x, y] = [width - b.inset - off, b.inset + (s - w)];
        else if (s < 2 * w + h) [x, y] = [width - b.inset - (s - w - h), height - b.inset - off];
        else [x, y] = [b.inset + off, height - b.inset - (s - 2 * w - h)];
        if (s === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  ctx.strokeStyle = c.intaglio;
  ctx.lineWidth = 1;
  ctx.strokeRect(30.5, 30.5, width - 61, height - 61);
}

/** Guilloché rosette. The number of lobes is the number of holdings and their depth grows with concentration
 *  (the Herfindahl index Σw²), so a diversified portfolio engraves as fine lace and a concentrated one as a few
 *  bold petals. The inner ring's lobes follow the weights themselves, largest holding at the top. */
function drawRosette() {
  const canvas = $("rosette");
  const { ctx, width, height } = fitCanvas(canvas);
  const c = colors();
  ctx.clearRect(0, 0, width, height);
  const w = (state.rosetteW || Array(31).fill(1 / 31)).map((v) => Math.max(0, v));
  const total = w.reduce((a, b) => a + b, 0) || 1;
  const wn = w.map((v) => v / total);
  const holdings = wn.filter((v) => v > 0.005).length || 1;
  const hhi = wn.reduce((a, b) => a + b * b, 0);
  const cx = width / 2;
  const cy = height / 2;
  const R = Math.min(width, height) / 2 - 4;
  const lobes = Math.max(3, holdings);
  const depth = 0.05 + 0.32 * Math.sqrt(hhi);
  const J = 44;
  ctx.lineWidth = 0.55;
  ctx.strokeStyle = c.intaglio;
  // outer family
  for (let j = 0; j < J; j++) {
    const ph = (j / J) * ((Math.PI * 2) / lobes);
    ctx.beginPath();
    for (let i = 0; i <= 720; i++) {
      const t = (i / 720) * Math.PI * 2;
      const r = R * (0.78 + depth * 0.5 * Math.cos(lobes * t + ph * lobes) + 0.04 * Math.cos(3 * lobes * t - ph));
      const x = cx + r * Math.cos(t);
      const y = cy + r * Math.sin(t);
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    }
    ctx.globalAlpha = 0.35 + 0.4 * (j % 2);
    ctx.stroke();
  }
  // inner ring: one bump per asset, its height the asset's weight
  const order = wn.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const maxw = order[0][0] || 1;
  ctx.strokeStyle = c.serial;
  for (let j = 0; j < 14; j++) {
    ctx.beginPath();
    for (let i = 0; i <= 900; i++) {
      const t = (i / 900) * Math.PI * 2;
      // a smooth periodic interpolation of the weights round the circle
      let bump = 0;
      for (let k = 0; k < wn.length; k++) {
        const a = -Math.PI / 2 + (k / wn.length) * Math.PI * 2;
        const d = Math.atan2(Math.sin(t - a), Math.cos(t - a));
        bump += (order[k][0] / maxw) * Math.exp(-(d * d) / 0.012);
      }
      const r = R * (0.34 + 0.012 * j + 0.17 * bump + 0.01 * Math.sin(40 * t + j));
      const x = cx + r * Math.cos(t);
      const y = cy + r * Math.sin(t);
      if (i) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
    }
    ctx.globalAlpha = 0.5;
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = c.sheet;
  ctx.beginPath();
  ctx.arc(cx, cy, R * 0.27, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = c.intaglio;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = c.intaglio;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = `${Math.round(R * 0.13)}px Gloock, Georgia, serif`;
  ctx.fillText(String(holdings), cx, cy - R * 0.05);
  ctx.font = MONO(Math.max(9, Math.round(R * 0.045)));
  ctx.fillStyle = c.soft;
  ctx.fillText(holdings === 1 ? "HOLDING" : "HOLDINGS", cx, cy + R * 0.09);
  // top holding names round the medallion
  ctx.font = MONO(Math.max(9, Math.round(R * 0.05)));
  ctx.fillStyle = c.ink;
  order.slice(0, Math.min(8, holdings)).forEach(([v, i]) => {
    const k = order.findIndex((o) => o[1] === i);
    const a = -Math.PI / 2 + (k / wn.length) * Math.PI * 2;
    const rr = R * (0.53 + 0.17 * (v / maxw));
    if (info) ctx.fillText(info.tickers[i], cx + rr * Math.cos(a), cy + rr * Math.sin(a));
  });
}
onRedraw(drawBorder);
onRedraw(drawRosette);

function setRosette(w, label) {
  state.rosetteW = w;
  $("rosette-cap").textContent = label;
  drawRosette();
}

// ---------------------------------------------------------------- Coupon I: fat tails
let tailsData = null;
const loadTails = latest(async () => {
  await ready;
  tailsData = await runtime.call("tails", { ticker: $("t-ticker").value });
  drawTails();
});

function drawTails() {
  const d = tailsData;
  if (!d) return;
  const logy = $("t-log").checked;
  const ymax = Math.max(...d.counts, ...d.normal) * 1.4;
  const f = frame($("t-hist"), {
    x0: -8, x1: 8, y0: logy ? 0.3 : 0, y1: ymax, ylog: logy,
    xfmt: (v) => `${v}σ`, yfmt: (v) => (v >= 1 ? String(Math.round(v)) : num(v, 1)),
    xticks: [-8, -6, -4, -2, 0, 2, 4, 6, 8],
  });
  const { ctx, c, X, Y } = f;
  const bw = d.mid[1] - d.mid[0];
  ctx.fillStyle = c.intaglioSoft;
  ctx.strokeStyle = c.intaglio;
  ctx.lineWidth = 0.8;
  d.counts.forEach((n, i) => {
    if (n <= 0) return;
    const x0 = X(d.mid[i] - bw / 2);
    const x1 = X(d.mid[i] + bw / 2);
    const y = Y(Math.max(n, logy ? 0.3 : 0));
    const yb = Y(logy ? 0.3 : 0);
    ctx.fillRect(x0, y, x1 - x0, yb - y);
    ctx.strokeRect(x0 + 0.5, y + 0.5, x1 - x0 - 1, yb - y);
  });
  const clipY = (v) => (logy && v < 0.3 ? NaN : Y(v));
  line(ctx, d.mid.map((m, i) => [X(m), clipY(d.normal[i])]), c.bronze, 1.6, [5, 3]);
  line(ctx, d.mid.map((m, i) => [X(m), clipY(d.t[i])]), c.steel, 1.6);
  ctx.font = MONO(10);
  ctx.fillStyle = c.serial;
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  const wz = Math.max(-7.8, d.worst.z);
  ctx.fillText(`${longDate(d.worst.date)}  ${pct(d.worst.ret)}`, X(wz) + 4, Y(logy ? 1 : 1) - 6);
  $("t-meta").textContent = `${thousands(d.T)} days · ν = ${num(d.fit.nu, 2)}`;

  // QQ
  const q = d.qq;
  const lim = Math.ceil(Math.max(...q.sample.map(Math.abs), 4));
  const g = frame($("t-qq"), { x0: -lim, x1: lim, y0: -lim, y1: lim, xfmt: (v) => String(v), yfmt: (v) => String(v) });
  line(g.ctx, [[g.X(-lim), g.Y(-lim)], [g.X(lim), g.Y(lim)]], g.c.faint, 1, [3, 3]);
  q.sample.forEach((s, i) => {
    dot(g.ctx, g.X(q.normal[i]), g.Y(s), 2.2, g.c.ink);
    if (q.t) dot(g.ctx, g.X(q.t[i]), g.Y(s), 2.2, null, g.c.steel, 1);
  });
  g.ctx.font = MONO(10);
  g.ctx.fillStyle = g.c.faint;
  g.ctx.textAlign = "left";
  g.ctx.textBaseline = "top";
  g.ctx.fillText("theoretical quantile →", g.p.l + 6, g.p.t + 2);
  $("t-qq-meta").textContent = "sample quantile against theory";

  const rows = d.tails.map((r) => {
    const years = r.one_in_days / 252;
    const every = years > 1e6 ? `${(years / 1e6).toPrecision(2)} million years` : years > 1000 ? `${thousands(Math.round(years))} years` : `${num(years, 1)} years`;
    return `<tr><td>beyond ${r.k}σ</td><td>${thousands(r.seen)}</td><td>${r.expected < 0.1 ? r.expected.toExponential(1) : num(r.expected, 1)}</td><td>once every ${every}</td></tr>`;
  });
  $("t-table").innerHTML = `<caption>Days far from the mean</caption><thead><tr><th>distance</th><th>seen</th><th>normal expects</th><th>a normal curve says</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  const mo = d.moments;
  $("t-readout").innerHTML = dl([
    ["Annual volatility", pct(mo.sd)],
    ["Skewness", num(mo.skew, 2)],
    ["Excess kurtosis (normal: 0)", num(mo.exkurt, 1)],
    ["Jarque–Bera statistic", thousands(Math.round(mo.jb))],
    ["p-value under normality", mo.jb_p < 1e-300 ? "below 10^−300" : pshort(mo.jb_p)],
    ["Fitted t degrees of freedom", num(d.fit.nu, 2)],
    ["Log-likelihood gain over normal", `+${num(d.fit.dll, 0)}`],
  ]) + `<p>Worst day ${longDate(d.worst.date)}: ${pct(d.worst.ret)}, ${num(Math.abs(d.worst.z), 1)} standard deviations below the mean. Best: ${longDate(d.best.date)}, ${pct(d.best.ret)}.</p>`;
}
onRedraw(drawTails);

function fillAllAssets() {
  const rows = M.normality.rows.map((r) => `<tr><td>${r.ticker} <span class="hint">${info?.names?.[r.ticker] || M.data.names[r.ticker] || ""}</span></td><td>${pct(r.sd)}</td><td>${num(r.skew, 2)}</td><td>${num(r.exkurt, 1)}</td><td>${num(r.nu, 2)}</td><td>${r.beyond4}</td><td>${r.beyond5}</td></tr>`);
  $("t-all").innerHTML = `<thead><tr><th>asset</th><th>vol</th><th>skew</th><th>excess kurtosis</th><th>t ν</th><th>days &gt; 4σ</th><th>days &gt; 5σ</th></tr></thead><tbody>${rows.join("")}</tbody>
  <tfoot><tr><td>normal expects</td><td></td><td>0</td><td>0</td><td>∞</td><td>${num(M.normality.expected_beyond[4], 2)}</td><td>${M.normality.expected_beyond[5].toExponential(1)}</td></tr></tfoot>`;
}

// ---------------------------------------------------------------- Coupon II: frontier
let fr = null;
let frTarget = null;
let dragging = false;

const loadFrontier = latest(async () => {
  await ready;
  const months = info.months;
  const k = Number($("f-end").value);
  const end = months[k];
  state.frontierEnd = end;
  $("f-end-out").textContent = longDate(info.month_dates[k]);
  fr = await runtime.call("frontier", {
    end, lookback: Number($("f-look").value), estimator: $("f-est").value, long_only: $("f-long").checked, target: frTarget,
  });
  frTarget = fr.target;
  drawFrontier();
  setRosette(fr.w, `Engraved from the Coupon II portfolio: target ${pct(fr.target)} a year on the window ending ${longDate(fr.window[1])}.`);
  if (!dragging) loadCov();
  if (!dragging) loadParity();
});

function frontierBounds() {
  const vols = fr.assets.map((a) => a[0]);
  const rets = fr.assets.map((a) => a[1]);
  const xmax = Math.max(...vols) * 1.06;
  const ys = [...rets, ...fr.longonly.map((p) => p[1]), fr.gmv[1]];
  if (fr.after) ys.push(fr.after.ret);
  let y0 = Math.min(...ys);
  let y1 = Math.max(...ys);
  const padY = (y1 - y0) * 0.08;
  return { x0: 0, x1: xmax, y0: y0 - padY, y1: y1 + padY };
}

function drawFrontier() {
  if (!fr) return;
  const b = frontierBounds();
  const f = frame($("f-chart"), { ...b, xfmt: (v) => pct(v, 0), yfmt: (v) => pct(v, 0), pad: { l: 52 } });
  const { ctx, c, X, Y } = f;
  ctx.save();
  ctx.beginPath();
  ctx.rect(f.p.l, f.p.t, f.width - f.p.l - f.p.r, f.height - f.p.t - f.p.b);
  ctx.clip();
  line(ctx, fr.longshort.map(([v, r]) => [X(v), Y(r)]), c.ink, 1.4);
  line(ctx, fr.longonly.map(([v, r]) => [X(v), Y(r)]), c.serial, 2);
  ctx.font = MONO(9.5);
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  fr.assets.forEach(([v, r], i) => {
    dot(ctx, X(v), Y(r), 2.6, c.soft);
    ctx.fillStyle = c.faint;
    ctx.fillText(info.tickers[i], X(v) + 4, Y(r) - 1);
  });
  // tangency and GMV
  dot(ctx, X(fr.gmv[0]), Y(fr.gmv[1]), 4, null, c.ink, 1.2);
  ctx.fillStyle = c.soft;
  ctx.fillText("GMV", X(fr.gmv[0]) + 6, Y(fr.gmv[1]) + 12);
  if (fr.tangency[0] < b.x1 && fr.tangency[1] < b.y1 && fr.tangency[1] > b.y0) {
    ctx.fillStyle = c.ink;
    ctx.font = "14px Gloock, serif";
    ctx.fillText("✶", X(fr.tangency[0]) - 5, Y(fr.tangency[1]) + 6);
  }
  // chosen point and what followed
  const px = X(fr.point[0]);
  const py = Y(fr.point[1]);
  if (fr.after) {
    const ax = X(fr.after.vol);
    const ay = Y(fr.after.ret);
    line(ctx, [[px, py], [ax, ay]], c.intaglio, 1, [3, 3]);
    dot(ctx, ax, ay, 6, null, c.intaglio, 2);
  }
  dot(ctx, px, py, 6.5, c.intaglio, c.sheet, 2);
  ctx.restore();
  $("f-meta").textContent = `${longDate(fr.window[0])} – ${longDate(fr.window[1])}`;

  const after = fr.after
    ? [
        ["Next 12 months, realised vol", pct(fr.after.vol), fr.after.vol > fr.point[0] * 1.25 ? "fail" : ""],
        ["Next 12 months, realised return", pct(fr.after.ret), fr.after.ret < fr.point[1] - 0.05 ? "fail" : ""],
      ]
    : [["Next 12 months", "not yet happened"]];
  $("f-readout").innerHTML = dl([
    ["Target return (in-sample)", pct(fr.point[1])],
    ["Predicted volatility", pct(fr.point[0])],
    ...after,
    ["Shadow price λ of the target", fr.lambda === null ? "–" : num(fr.lambda, 4)],
    ["Holdings", `${fr.holdings} of ${fr.w.length}`],
    ["Gross exposure Σ|w|", num(fr.gross, 2)],
    ["Best in-sample Sharpe ratio", num(fr.max_sharpe, 2)],
  ]) + `<p>λ = dσ²/dr ÷ 2: raising the target by one percentage point adds about ${fr.lambda === null ? "–" : num(2 * fr.lambda * 0.01 * 1e4, 1)} basis points of variance. The in-sample best Sharpe ratio is the number estimation error inflates most; compare it with the walk-forward results in Coupon V.</p>`;
  drawWeights();
}
onRedraw(drawFrontier);

function drawWeights() {
  if (!fr) return;
  const w = fr.w;
  const canvas = $("f-weights");
  const { ctx, width, height } = fitCanvas(canvas);
  const c = colors();
  ctx.clearRect(0, 0, width, height);
  const n = w.length;
  const lo = Math.min(0, ...w);
  const hi = Math.max(...w, 0.05);
  const left = 44;
  const right = 46;
  const rowH = (height - 6) / n;
  const X = (v) => left + ((v - lo) / (hi - lo)) * (width - left - right);
  ctx.font = MONO(Math.min(10, rowH * 0.8));
  ctx.textBaseline = "middle";
  w.forEach((v, i) => {
    const y = 3 + i * rowH + rowH / 2;
    ctx.fillStyle = Math.abs(v) > 1e-6 ? c.ink : c.faint;
    ctx.textAlign = "right";
    ctx.fillText(info.tickers[i], left - 6, y);
    const x0 = X(0);
    const x1 = X(v);
    ctx.fillStyle = v >= 0 ? c.intaglio : c.serial;
    ctx.fillRect(Math.min(x0, x1), y - rowH * 0.32, Math.abs(x1 - x0), rowH * 0.64);
    if (Math.abs(v) > 0.005) {
      ctx.fillStyle = c.soft;
      ctx.textAlign = "left";
      ctx.fillText(pct(v, 0), Math.max(x0, x1) + 4, y);
    }
  });
  ctx.strokeStyle = c.soft;
  ctx.beginPath();
  ctx.moveTo(X(0) + 0.5, 0);
  ctx.lineTo(X(0) + 0.5, height);
  ctx.stroke();
  $("f-w-meta").textContent = $("f-long").checked ? "long only" : "short sales allowed";
}

function frontierFromPointer(ev) {
  if (!fr) return;
  const rect = $("f-chart").getBoundingClientRect();
  const b = frontierBounds();
  const p = { l: 52, r: 12, t: 12, b: 26 };
  const t = (rect.height - p.b - (ev.clientY - rect.top)) / (rect.height - p.t - p.b);
  frTarget = b.y0 + t * (b.y1 - b.y0);
  loadFrontier();
}
$("f-chart").addEventListener("pointerdown", (ev) => {
  dragging = true;
  $("f-chart").setPointerCapture(ev.pointerId);
  frontierFromPointer(ev);
});
$("f-chart").addEventListener("pointermove", (ev) => dragging && frontierFromPointer(ev));
const endDrag = () => {
  if (!dragging) return;
  dragging = false;
  loadFrontier();
};
$("f-chart").addEventListener("pointerup", endDrag);
$("f-chart").addEventListener("pointercancel", endDrag);
$("f-chart").addEventListener("keydown", (ev) => {
  if (!fr || !["ArrowUp", "ArrowDown"].includes(ev.key)) return;
  ev.preventDefault();
  frTarget = fr.target + (ev.key === "ArrowUp" ? 1 : -1) * (ev.shiftKey ? 0.02 : 0.005);
  loadFrontier();
});
for (const id of ["f-end", "f-look", "f-est", "f-long"]) $(id).addEventListener("input", () => loadFrontier());

function fillFrontierCheck() {
  const f = M.frontier;
  const e = (x) => minus(x.toExponential(1));
  $("f-check").innerHTML = `<p class="body">On the two years ending ${longDate(f.window[1])}, at 20 target returns each. Weights are compared entry by entry; the largest gap is shown.</p>
  <div class="scroll"><table class="data"><thead><tr><th>problem</th><th>compared</th><th>largest weight gap</th></tr></thead><tbody>
  <tr><td>short sales allowed</td><td>closed form vs this page's active-set QP</td><td>${e(f.closed_vs_own_qp)}</td></tr>
  <tr><td>short sales allowed</td><td>closed form vs project 15's interior-point QP</td><td>${e(f.closed_vs_ipm)}</td></tr>
  <tr><td>short sales allowed</td><td>closed form vs SciPy SLSQP</td><td>${e(f.closed_vs_slsqp)}</td></tr>
  <tr><td>long only</td><td>active-set QP vs interior point</td><td>${e(f.longonly_own_vs_ipm)}</td></tr>
  <tr><td>long only</td><td>active-set QP vs SLSQP</td><td>${e(f.longonly_own_vs_slsqp)}</td></tr>
  </tbody></table></div>
  <p class="body">SLSQP's variance was never below the active-set answer by more than ${e(-f.longonly_obj_slsqp_minus_own_min)} relative, and the active-set method takes a median ${num(f.own_ms_median, 1)} ms per point against ${num(f.ipm_ms_median, 1)} ms for the interior point in CPython. Exact active sets are what make the long-only frontier's kinks sharp: each kink is a weight hitting zero.</p>`;
}

// ---------------------------------------------------------------- Coupon III: covariance
let cov = null;
const loadCov = latest(async () => {
  await ready;
  cov = await runtime.call("covariance", { end: state.frontierEnd, lookback: Number($("c-look").value) });
  drawCov();
});
$("c-look").addEventListener("input", () => loadCov());

function drawCov() {
  if (!cov) return;
  const ev = cov.eigen;
  const n = ev.length;
  const shr = cov.estimators.ledoit_wolf_corr.eigen;
  const ymin = Math.max(1e-3, Math.min(...ev, ...cov.eigen_shuffled) * 0.7);
  const ymax = Math.max(...ev) * 1.4;
  const f = frame($("c-eigen"), { x0: 0.5, x1: n + 0.5, y0: ymin, y1: ymax, ylog: true, xfmt: (v) => String(Math.round(v)), yfmt: (v) => (v >= 1 ? String(v) : String(v)), xticks: [1, 5, 10, 15, 20, 25, 30].filter((k) => k <= n) });
  const { ctx, c, X, Y } = f;
  ctx.fillStyle = blend(c.sheet, c.bronze, 0.18);
  ctx.fillRect(f.p.l, Y(cov.mp[1]), f.width - f.p.l - f.p.r, Y(cov.mp[0]) - Y(cov.mp[1]));
  ctx.font = MONO(9.5);
  ctx.fillStyle = c.bronze;
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText(`Marchenko–Pastur band, q = ${num(cov.q, 3)}`, f.width - f.p.r - 4, Y(cov.mp[1]) - 2);
  ev.forEach((v, i) => {
    const x = X(i + 1);
    line(ctx, [[x, Y(ymin)], [x, Y(v)]], c.ink, 1.2);
    dot(ctx, x, Y(v), 2.6, c.ink);
    dot(ctx, x + 3, Y(shr[i]), 2.4, null, c.steel, 1.2);
    dot(ctx, x - 3, Y(cov.eigen_shuffled[i]), 2, c.bronze);
  });
  const above = ev.filter((v) => v > cov.mp[1]).length;
  $("c-meta").textContent = `${above} above the band · cond(S) = ${cov.cond_sample.toExponential(1).replace("e+", "e")}`;

  // heat map
  const canvas = $("c-heat");
  const { ctx: h, width, height } = fitCanvas(canvas);
  h.clearRect(0, 0, width, height);
  const lab = 34;
  const size = Math.min(width, height) - lab;
  const cell = size / n;
  const pos = c.serial;
  const neg = c.steel;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = i > j ? cov.corr[i][j] : i < j ? cov.corr_shrunk[i][j] : 1;
      const a = Math.min(1, Math.abs(v));
      h.fillStyle = blend(c.sheet, v >= 0 ? pos : neg, a);
      h.fillRect(lab + j * cell, lab + i * cell, Math.ceil(cell), Math.ceil(cell));
    }
  }
  h.strokeStyle = c.ink;
  h.lineWidth = 1;
  h.beginPath();
  h.moveTo(lab, lab);
  h.lineTo(lab + size, lab + size);
  h.stroke();
  h.font = MONO(Math.max(6, Math.min(9, cell * 0.8)));
  h.fillStyle = c.soft;
  h.textBaseline = "middle";
  h.textAlign = "right";
  if (cell >= 7) {
    info.tickers.forEach((t, i) => {
      h.fillText(t, lab - 3, lab + i * cell + cell / 2);
      h.save();
      h.translate(lab + i * cell + cell / 2, lab - 3);
      h.rotate(-Math.PI / 2);
      h.textAlign = "left";
      h.fillText(t, 0, 0);
      h.restore();
    });
  }
  const est = cov.estimators;
  $("c-heat-meta").textContent = `δ: identity ${num(est.ledoit_wolf.shrinkage, 3)}, correlation ${num(est.ledoit_wolf_corr.shrinkage, 3)}, constant corr. ${num(est.ledoit_wolf_cc.shrinkage, 3)}`;
}
onRedraw(drawCov);

const EST_COL = { sample: "ink", ledoit_wolf: "bronze", ledoit_wolf_corr: "steel", ledoit_wolf_cc: "serial" };
function drawSweep(id, data) {
  const rows = data.rows;
  const ests = Object.keys(EST_COL);
  const vals = rows.flatMap((r) => ests.map((e) => r[e].vol));
  const y0 = Math.min(...vals) * 0.9;
  const y1 = Math.max(...vals) * 1.08;
  const f = frame($(id), { x0: 35, x1: 1200, y0, y1, xlog: true, ylog: y1 / y0 > 3, xticks: rows.map((r) => r.lookback), xfmt: (v) => String(v), yfmt: (v) => pct(v, v < 0.02 ? 1 : 0) });
  for (const e of ests) {
    const col = f.c[EST_COL[e]];
    const pts = rows.map((r) => [f.X(r.lookback), f.Y(r[e].vol)]);
    line(f.ctx, pts, col, e === "sample" ? 2 : 1.5, e === "ledoit_wolf" ? [5, 3] : []);
    pts.forEach(([x, y]) => dot(f.ctx, x, y, 2.6, col));
  }
  f.ctx.font = MONO(9.5);
  f.ctx.fillStyle = f.c.faint;
  f.ctx.textAlign = "right";
  f.ctx.textBaseline = "bottom";
  f.ctx.fillText("lookback, trading days", f.width - f.p.r, f.height - f.p.b - 4);
}

function fillCovStatic() {
  const s = M.covariance.sweep;
  const drawBoth = () => {
    drawSweep("c-sweep-all", s.all);
    drawSweep("c-sweep-eq", s.equity);
  };
  drawBoth();
  onRedraw(drawBoth);
  const a42 = s.all.rows[0];
  const a504 = s.all.rows.find((r) => r.lookback === 504);
  const e42 = s.equity.rows[0];
  const e252 = s.equity.rows.find((r) => r.lookback === 252);
  $("c-verdict").innerHTML = `<p><strong>Where shrinkage failed.</strong> Across all 31 assets the textbook Ledoit–Wolf target, a multiple of the identity,
  made the minimum-variance portfolio ${num(a504.ledoit_wolf.vol / a504.sample.vol, 1)} times as volatile as the sample estimate with two years of data
  (${pct(a504.ledoit_wolf.vol, 2)} against ${pct(a504.sample.vol, 2)}). The identity says every asset has the same variance, and here the most volatile one moves
  about ${Math.round(Math.sqrt(M.covariance.var_ratio))} times as much as the least, so pulling toward it destroys the one thing the minimum-variance portfolio
  relies on. Shrinking the correlations instead and keeping each variance fixes that: ${pct(a42.ledoit_wolf_corr.vol, 2)} against the sample's ${pct(a42.sample.vol, 2)}
  with 42 days of data, and within a few hundredths of a point of the sample from six months on.</p>
  <p><strong>Where it worked.</strong> On the 23 equities, whose variances are similar, shrinkage cut realised volatility from ${pct(e42.sample.vol)} to ${pct(e42.ledoit_wolf.vol)}
  with 42 days, and still won in ${Math.round(e252.ledoit_wolf_corr.wins * 100)}% of months with one year, although by then the average gap was small.
  The gain shrinks as the window grows, as it should: with T days and p assets the noise in the sample covariance falls like p/T.</p>`;
}

// ---------------------------------------------------------------- Coupon IV: VaR
let vd = null;
const loadVar = latest(async () => {
  await ready;
  const args = { portfolio: $("v-port").value, method: $("v-method").value, alpha: Number($("v-alpha").value), window: Number($("v-window").value) };
  $("v-meta").textContent = args.method === "student_t" ? "fitting a t every 20 days, a few seconds…" : "computing…";
  vd = await runtime.call("var", args);
  drawVar();
  loadVarToday();
});
for (const id of ["v-port", "v-method", "v-alpha", "v-window"]) $(id).addEventListener("input", () => loadVar());

function drawVar() {
  if (!vd) return;
  const T = vd.loss.length;
  const ymax = Math.max(...vd.var) * 1.35;
  const ymin = -ymax * 0.25;
  const years = [];
  for (let i = 0; i < vd.dates.length; i++) {
    const y = vd.dates[i].slice(0, 4);
    if (!years.length || years[years.length - 1][1] !== y) years.push([i * 5, y]);
  }
  const xt = years.filter((_, k) => k % 2 === 0).map((y) => y[0]);
  const f = frame($("v-chart"), {
    x0: 0, x1: T, y0: ymin, y1: ymax, xticks: xt, xfmt: (v) => years.find((y) => y[0] === v)?.[1] || "", yfmt: (v) => pct(v, 0), pad: { l: 44 },
  });
  const { ctx, c, X, Y } = f;
  ctx.save();
  ctx.beginPath();
  ctx.rect(f.p.l, f.p.t, f.width - f.p.l - f.p.r, f.height - f.p.t - f.p.b);
  ctx.clip();
  ctx.strokeStyle = c.faint;
  ctx.globalAlpha = 0.55;
  ctx.lineWidth = Math.max(0.5, (f.width - f.p.l) / T);
  ctx.beginPath();
  for (let i = 0; i < T; i++) {
    const x = X(i);
    ctx.moveTo(x, Y(0));
    ctx.lineTo(x, Y(Math.max(ymin, Math.min(ymax, vd.loss[i]))));
  }
  ctx.stroke();
  ctx.globalAlpha = 1;
  line(ctx, vd.var.map((v, i) => [X(i), Y(v)]), c.steel, 1.2);
  for (const i of vd.hits) {
    const l = vd.loss[i];
    if (l > ymax) {
      ctx.fillStyle = c.serial;
      ctx.beginPath();
      ctx.moveTo(X(i) - 3.5, f.p.t + 6);
      ctx.lineTo(X(i) + 3.5, f.p.t + 6);
      ctx.lineTo(X(i), f.p.t);
      ctx.fill();
    } else dot(ctx, X(i), Y(l), 2.4, c.serial);
  }
  ctx.restore();
  const bt = vd.backtest;
  $("v-meta").textContent = `${longDate(vd.first)} – ${longDate(vd.last)} · ${bt.exceedances} exceedances, ${num(bt.expected, 1)} expected`;

  // zone strip
  const zc = $("v-zones");
  const { ctx: z, width, height } = fitCanvas(zc);
  z.clearRect(0, 0, width, height);
  if (vd.zones) {
    const n = vd.zones.length;
    const x0 = f.p.l;
    const ww = width - f.p.l - f.p.r;
    vd.zones.forEach((k, i) => {
      z.fillStyle = k >= 10 ? c.red : k >= 5 ? c.yellow : c.green;
      // the window ending at day (i*5 + 249)
      const xa = x0 + ((i * 5 + 249) / T) * ww;
      z.fillRect(xa, 0, Math.max(1, (5 / T) * ww + 0.5), height);
    });
  } else {
    z.font = MONO(10);
    z.fillStyle = c.faint;
    z.textBaseline = "middle";
    z.fillText("Basel zones are defined for 99% VaR only", f.p.l, height / 2);
  }

  const ok = (p) => (p >= 0.05 ? "pass" : "fail");
  const zn = bt.zones || {};
  const zTotal = (zn.green || 0) + (zn.yellow || 0) + (zn.red || 0);
  $("v-readout").innerHTML = dl([
    ["Days forecast", thousands(bt.T)],
    ["Exceedances / expected", `${bt.exceedances} / ${num(bt.expected, 1)}`],
    ["Exceedance rate", `${pct(bt.rate, 2)} (target ${pct(1 - vd.alpha, 1)})`],
    ["Kupiec coverage test, p", `${pshort(bt.kupiec_p)} ${bt.kupiec_p >= 0.05 ? "pass" : "reject"}`, ok(bt.kupiec_p)],
    ["Christoffersen independence, p", `${pshort(bt.christoffersen_p)} ${bt.christoffersen_p >= 0.05 ? "pass" : "reject"}`, ok(bt.christoffersen_p)],
    ["Conditional coverage (both), p", `${pshort(bt.cc_p)}`, ok(bt.cc_p)],
    ["Back-to-back exceedances", String(bt.n11)],
    ...(zTotal ? [["Trailing-year windows in the red zone", `${pct(zn.red / zTotal, 0)}`, zn.red ? "fail" : "pass"]] : []),
    ["Loss on exceedance days ÷ CVaR forecast", vd.es_ratio === null ? "–" : num(vd.es_ratio, 2), vd.es_ratio > 1.15 ? "fail" : ""],
  ]) + `<p>${bt.kupiec_p >= 0.05 && bt.christoffersen_p < 0.05 ? "The count is right but the misses arrive in clusters: the forecast reacts too slowly when volatility jumps." : bt.kupiec_p < 0.05 && bt.rate > 1 - vd.alpha ? "Too many misses: this method understates the tail." : bt.kupiec_p < 0.05 ? "Too few misses: this forecast is more cautious than it needs to be." : "Both tests pass at the 5% level."}</p>`;
  const yrs = vd.by_year.map(([y, d, x]) => `<tr${x > d * (1 - vd.alpha) * 2.5 ? ' class="bad"' : ""}><td>${y}</td><td>${d}</td><td>${x}</td><td>${num(d * (1 - vd.alpha), 1)}</td></tr>`);
  $("v-years").innerHTML = `<thead><tr><th>year</th><th>days</th><th>exceedances</th><th>expected</th></tr></thead><tbody>${yrs.join("")}</tbody>`;
}
onRedraw(drawVar);

const loadVarToday = latest(async () => {
  const d = await runtime.call("var_today", { portfolio: $("v-port").value, alpha: Number($("v-alpha").value), window: Number($("v-window").value) });
  const label = { historical: "historical", normal: "normal", student_t: "Student t", ewma: "EWMA normal", mc_normal: "Monte Carlo, normal", mc_t: `Monte Carlo, t(${num(Math.max(d.nu, 2.5), 1)})`, cornish_fisher: "Cornish–Fisher" };
  $("v-today").innerHTML = Object.entries(d.rows).map(([k, [v, c]]) => `<div><div class="m">${label[k]}</div><div class="v">${pct(v, 2)}</div><div class="c">${c ? `CVaR ${pct(c, 2)}` : "no CVaR form"}</div></div>`).join("") +
    `<p class="hint" style="grid-column: 1 / -1">One-day ${pct(d.alpha, 1)} VaR of ${d.portfolio} for the day after ${longDate(d.date)}, from the trailing window. Cornish–Fisher corrects the normal quantile for skew and kurtosis; with kurtosis this large the expansion overshoots badly, which is a known limit of it.</p>`;
});

function fillVarTable() {
  const rows = M.var.rows;
  const name = { historical: "historical", normal: "normal", student_t: "Student t", ewma: "EWMA normal", filtered: "filtered historical" };
  const out = [];
  for (const port of ["SPY", "60/40", "1/N"]) {
    for (const a of [0.99, 0.95]) {
      const rs = rows.filter((r) => r.portfolio === port && r.alpha === a);
      rs.forEach((r, k) => {
        const cls = (p) => (p < 0.05 ? "bad" : "good");
        out.push(`<tr><td>${k === 0 ? `<strong>${port}</strong> ${pct(a, 0)}` : ""}</td><td>${name[r.method]}</td><td>${r.exceed} / ${num(r.expected, 0)}</td><td class="${cls(r.kupiec_p)}">${pshort(r.kupiec_p)}</td><td class="${cls(r.ind_p)}">${pshort(r.ind_p)}</td><td>${r.n11}</td><td>${r.zones && r.zones.red !== undefined ? thousands(r.zones.red) : "–"}</td><td>${num(r.es_ratio, 2)}</td></tr>`);
      });
    }
  }
  $("v-table").innerHTML = `<thead><tr><th>portfolio, level</th><th>method</th><th>exceedances / expected</th><th>Kupiec p</th><th>independence p</th><th>back to back</th><th>red-zone days</th><th>realised ÷ CVaR</th></tr></thead><tbody>${out.join("")}</tbody>`;
}

// ---------------------------------------------------------------- Coupon V: backtest
const STRAT = {
  SPY: ["faint", []], "60/40": ["bronze", [6, 3]], "1/N": ["ink", []],
  "Min-var, sample": ["steel", [2, 3]], "Min-var, Ledoit–Wolf": ["steel", [6, 3]], "Min-var, LW correlation": ["steel", []], "Min-var, constant corr.": ["steel", [1, 2]],
  "Min-var long-only, sample": ["intaglio", [2, 3]], "Min-var long-only, LW": ["intaglio", [6, 3]], "Max Sharpe long-only": ["serial", []],
  "Inverse volatility": ["bronze", []], "Risk parity": ["intaglio", []], "Min-CVaR 95%": ["serial", [6, 3]],
};
const shown = new Set(["SPY", "1/N", "Risk parity", "Min-var long-only, LW", "Max Sharpe long-only", "Min-CVaR 95%"]);
let bt = null; // {dates, series: {name: {wealth, summary}}, live}

function btDefaults() {
  return Number($("b-cost").value) === 10 && $("b-look").value === "504" && $("b-every").value === "1" && !$("b-cheat").checked;
}

function useStored() {
  bt = { dates: BT.dates, live: false, series: {} };
  for (const [name, s] of Object.entries(BT.series)) bt.series[name] = { wealth: s.wealth, summary: M.backtest.summary[name] };
  drawBacktest();
}

const loadBacktest = latest(async () => {
  if (btDefaults()) return useStored();
  await ready;
  const names = [...shown].filter((n) => n !== "Min-CVaR 95%");
  if (!names.length) return;
  $("b-meta").textContent = `running ${names.length} strategies in Python…`;
  const d = await runtime.call("backtest", {
    names, cost_bps: Number($("b-cost").value), lookback: Number($("b-look").value), every: Number($("b-every").value),
    lookahead: $("b-cheat").checked ? 21 : 0, n_boot: 600,
  });
  bt = { dates: d.dates, live: true, cheat: d.lookahead > 0, series: {} };
  for (const [name, s] of Object.entries(d.series)) bt.series[name] = { wealth: s.wealth, summary: s.summary };
  drawBacktest(d.ms);
});
$("b-cost").addEventListener("input", () => {
  $("b-cost-out").textContent = `${$("b-cost").value} bp`;
});
for (const id of ["b-cost", "b-look", "b-every", "b-cheat"]) $(id).addEventListener("change", () => loadBacktest());

function buildChips() {
  $("b-chips").innerHTML = "";
  for (const name of Object.keys(STRAT)) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.setAttribute("aria-pressed", String(shown.has(name)));
    b.style.color = `var(--${STRAT[name][0] === "faint" ? "ink-faint" : STRAT[name][0] === "ink" ? "ink" : STRAT[name][0]})`;
    b.innerHTML = `<span class="swatch"></span><span style="color: var(--ink)">${name}</span>`;
    b.addEventListener("click", () => {
      if (shown.has(name)) shown.delete(name);
      else shown.add(name);
      b.setAttribute("aria-pressed", String(shown.has(name)));
      if (bt?.live && !bt.series[name] && name !== "Min-CVaR 95%") loadBacktest();
      else drawBacktest();
    });
    $("b-chips").append(b);
  }
}

function drawBacktest(ms) {
  if (!bt) return;
  const names = Object.keys(STRAT).filter((n) => shown.has(n) && bt.series[n]);
  const all = names.flatMap((n) => bt.series[n].wealth);
  const y0 = Math.max(0.3, Math.min(...all, 1) * 0.9);
  const y1 = Math.max(...all, 1.5) * 1.1;
  const years = [];
  bt.dates.forEach((d, i) => {
    const y = d.slice(0, 4);
    if (!years.length || years[years.length - 1][1] !== y) years.push([i, y]);
  });
  const f = frame($("b-chart"), {
    x0: 0, x1: bt.dates.length - 1, y0, y1, ylog: true, xticks: years.filter((_, k) => k % 2 === 1).map((y) => y[0]),
    xfmt: (v) => years.find((y) => y[0] === v)?.[1] || "", yfmt: (v) => `$${v}`, pad: { r: 168 },
  });
  const labels = [];
  for (const name of names) {
    const [col, dash] = STRAT[name];
    const w = bt.series[name].wealth;
    line(f.ctx, w.map((v, i) => [f.X(i), f.Y(v)]), f.c[col], name === "Risk parity" || name === "1/N" ? 2 : 1.4, dash);
    labels.push([f.Y(w[w.length - 1]), name, f.c[col], w[w.length - 1]]);
  }
  labels.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < labels.length; i++) labels[i][0] = Math.max(labels[i][0], labels[i - 1][0] + 12);
  f.ctx.font = MONO(9.5);
  f.ctx.textAlign = "left";
  f.ctx.textBaseline = "middle";
  for (const [y, name, col, v] of labels) {
    f.ctx.fillStyle = col;
    f.ctx.fillText(`${name.length > 22 ? `${name.slice(0, 21)}…` : name} $${num(v, 2)}`, f.width - f.p.r + 6, y);
  }
  const note = bt.live ? (bt.cheat ? "LOOKAHEAD ON: these results are not achievable" : `recomputed live${ms ? ` in ${(ms / 1000).toFixed(1)} s` : ""}; min-CVaR shown only at the default settings`) : "10 bp, 2-year lookback, monthly";
  $("b-meta").textContent = `${longDate(bt.dates[0])} – ${longDate(bt.dates[bt.dates.length - 1])} · ${note}`;
  $("b-meta").style.color = bt.cheat ? "var(--serial)" : "";
  drawForest();
  fillBacktestTable();
}
onRedraw(() => drawBacktest());

function drawForest() {
  const names = Object.keys(STRAT).filter((n) => bt.series[n]);
  const S = names.map((n) => bt.series[n].summary);
  const lo = Math.min(-0.5, ...S.map((s) => s.sharpe_lo)) - 0.1;
  const hi = Math.max(2, ...S.map((s) => s.sharpe_hi)) + 0.1;
  const canvas = $("b-forest");
  const { ctx, width, height } = fitCanvas(canvas);
  const c = colors();
  ctx.clearRect(0, 0, width, height);
  const left = Math.min(190, width * 0.42);
  const X = (v) => left + ((v - lo) / (hi - lo)) * (width - left - 14);
  const rowH = (height - 24) / names.length;
  ctx.font = MONO(10);
  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  for (const v of niceTicks(lo, hi, 6)) {
    ctx.strokeStyle = c.rule;
    ctx.setLineDash(v === 0 ? [] : [1, 3]);
    ctx.beginPath();
    ctx.moveTo(X(v) + 0.5, 0);
    ctx.lineTo(X(v) + 0.5, height - 20);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = c.faint;
    ctx.fillText(minus(num(v, 1)), X(v), height - 16);
  }
  ctx.textBaseline = "middle";
  names.forEach((n, i) => {
    const s = bt.series[n].summary;
    const y = 4 + i * rowH + rowH / 2;
    const col = c[STRAT[n][0]];
    ctx.textAlign = "right";
    ctx.fillStyle = shown.has(n) ? c.ink : c.faint;
    ctx.font = SERIF(Math.min(12, rowH * 0.75));
    ctx.fillText(n, left - 10, y);
    line(ctx, [[X(s.sharpe_lo), y], [X(s.sharpe_hi), y]], col, 2);
    ctx.fillStyle = col;
    ctx.fillRect(X(s.sharpe) - 3, y - 4, 6, 8);
  });
}

function fillBacktestTable() {
  const names = Object.keys(STRAT).filter((n) => bt.series[n]);
  const rows = names.map((n) => {
    const s = bt.series[n].summary;
    const d = !bt.live && s.vs_1n ? s.vs_1n : null;
    const dcell = d ? `<td class="${d.high < 0 ? "bad" : d.low > 0 ? "good" : ""}">${minus(num(d.diff, 2))} [${minus(num(d.low, 2))}, ${minus(num(d.high, 2))}]</td>` : "<td>–</td>";
    return `<tr${shown.has(n) ? "" : ' class="lowlight"'}><td>${n}</td><td>${pct(s.cagr)}</td><td>${pct(s.vol)}</td><td>${num(s.sharpe, 2)} [${num(s.sharpe_lo, 2)}, ${num(s.sharpe_hi, 2)}]</td><td>${pct(s.max_drawdown, 0)}</td><td>${num(s.turnover, 2)}</td><td>${(s.cost_per_year * 1e4).toFixed(1)} bp</td>${dcell}</tr>`;
  });
  $("b-table").innerHTML = `<thead><tr><th>strategy</th><th>CAGR</th><th>vol</th><th>Sharpe [95%]</th><th>max drawdown</th><th>turnover / yr</th><th>cost / yr</th><th>Sharpe − 1/N's [95%]</th></tr></thead><tbody>${rows.join("")}</tbody>`;
}

function fillBacktestVerdict() {
  const s = M.backtest.summary;
  const eq = M.backtest.equity.summary;
  const rp = s["Risk parity"];
  const ms = s["Max Sharpe long-only"];
  const mv = s["Min-var, sample"];
  const look = s.lookahead;
  const cost = M.backtest.costs.find((r) => r.name === "Max Sharpe long-only");
  $("b-verdict").innerHTML = `<p><strong>Nothing beat 1/N with confidence.</strong> Risk parity had the best Sharpe ratio, ${num(rp.sharpe, 2)} against ${num(s["1/N"].sharpe, 2)}, but the paired bootstrap interval for the difference, [${minus(num(rp.vs_1n.low, 2))}, ${minus(num(rp.vs_1n.high, 2))}], sits squarely on zero. The optimiser that trusts its return estimates most, the long-only maximum Sharpe portfolio, promised ${num(M.frontier.insample_max_sharpe, 1)} in-sample and delivered ${num(ms.sharpe, 2)}, turning over ${num(ms.turnover, 1)} times its value a year; at 100 bp a trade its Sharpe ratio falls to ${num(cost["100"], 2)}.</p>
  <p><strong>Minimum variance works as advertised and still looks bad.</strong> The sample-covariance version ran at ${pct(mv.vol)} volatility because, offered a 1–3 year Treasury fund, it holds mostly that, and a Sharpe ratio measured against T-bills can't reward a near-copy of T-bills (${num(mv.sharpe, 2)}). Restricted to the 23 equities, minimum variance with Ledoit–Wolf cut volatility from 1/N's ${pct(eq["1/N"].vol)} to ${pct(eq["Min-var, Ledoit–Wolf"].vol)}.</p>
  <p><strong>The bug check.</strong> Letting each window run 21 trading days into the future, with everything else unchanged, lifts the maximum Sharpe strategy from ${num(ms.sharpe, 2)} to ${num(look.sharpe, 2)}. A result that good from a backtest is a reason to look for exactly this mistake.</p>`;
}

// ---------------------------------------------------------------- Coupon VI: Sharpe bootstrap
let sb = null;
const loadSharpe = latest(async () => {
  await ready;
  $("s-meta").textContent = "resampling…";
  sb = await runtime.call("sharpe_boot", { name: $("s-name").value, block: Number($("s-block").value) });
  drawSharpe();
});
$("s-name").addEventListener("input", () => loadSharpe());
$("s-block").addEventListener("input", () => {
  $("s-block-out").textContent = `${$("s-block").value} ${$("s-block").value === "1" ? "day (plain bootstrap)" : "days"}`;
});
$("s-block").addEventListener("change", () => loadSharpe());

function drawSharpe() {
  if (!sb) return;
  const e = sb.edges;
  const ymax = Math.max(...sb.counts) * 1.15;
  const f = frame($("s-hist"), { x0: e[0], x1: e[e.length - 1], y0: 0, y1: ymax, xfmt: (v) => num(v, 1), yfmt: (v) => String(Math.round(v)) });
  const { ctx, c, X, Y } = f;
  const bw = e[1] - e[0];
  ctx.fillStyle = c.intaglioSoft;
  ctx.strokeStyle = c.intaglio;
  sb.counts.forEach((n, i) => {
    const x0 = X(e[i]);
    const x1 = X(e[i + 1]);
    ctx.fillRect(x0, Y(n), x1 - x0, Y(0) - Y(n));
    ctx.strokeRect(x0 + 0.5, Y(n) + 0.5, x1 - x0 - 1, Y(0) - Y(n));
  });
  const total = sb.counts.reduce((a, b) => a + b, 0);
  const curve = [];
  for (let k = 0; k <= 200; k++) {
    const x = e[0] + (k / 200) * (e[e.length - 1] - e[0]);
    const z = (x - sb.sharpe) / sb.se_lo;
    curve.push([X(x), Y((total * bw * Math.exp(-0.5 * z * z)) / (sb.se_lo * Math.sqrt(2 * Math.PI)))]);
  }
  line(ctx, curve, c.bronze, 1.5, [5, 3]);
  for (const [v, col, w] of [[sb.low, c.serial, 1.2], [sb.high, c.serial, 1.2], [sb.sharpe, c.ink, 2]]) line(ctx, [[X(v), f.p.t], [X(v), Y(0)]], col, w);
  line(ctx, [[X(0), f.p.t], [X(0), Y(0)]], c.faint, 1, [2, 2]);
  $("s-meta").textContent = `${num(sb.years, 1)} years of daily excess returns · dashed: normal with Lo's SE`;
  const d = sb.diff;
  $("s-readout").innerHTML = dl([
    ["Sharpe ratio", num(sb.sharpe, 2)],
    ["95% bootstrap interval", `[${minus(num(sb.low, 2))}, ${minus(num(sb.high, 2))}]`],
    ["Bootstrap standard error", num(sb.se_boot, 3)],
    ["Lo (IID) standard error", num(sb.se_lo, 3)],
    ["Mertens (fat tails) standard error", num(sb.se_mertens, 3)],
    ["Years of data to tell this SR from 0", sb.years_to_detect ? num(sb.years_to_detect, 1) : "–"],
    ...(d ? [["Difference from 1/N", `${minus(num(d.diff, 2))} [${minus(num(d.low, 2))}, ${minus(num(d.high, 2))}]`, d.low > 0 || d.high < 0 ? "pass" : ""], ["p-value of the difference", pshort(d.p)]] : []),
  ]) + `<p>${M ? `In ${M.sharpe.coverage_sims} simulated GARCH series with t-distributed shocks and a true Sharpe ratio of 0.5, the nominal 95% intervals covered the truth ${pct(M.sharpe.coverage.lo, 0)} (Lo), ${pct(M.sharpe.coverage.mertens, 0)} (Mertens) and ${pct(M.sharpe.coverage.boot, 0)} (bootstrap) of the time.` : ""} Longer blocks keep more of the volatility clustering; the interval narrows a little as they grow because a trending year can no longer be split up and reshuffled.</p>`;
}
onRedraw(drawSharpe);

// ---------------------------------------------------------------- Coupon VII: risk parity, BL, CVaR
let par = null;
const loadParity = latest(async () => {
  await ready;
  par = await runtime.call("parity", { end: state.frontierEnd });
  drawParity();
});
$("p-which").addEventListener("input", () => drawParity());

function barsChart(canvas, series, { fmt = (v) => pct(v, 0), ref = null } = {}) {
  const n = info.tickers.length;
  const vals = series.flatMap((s) => s.values);
  const lo = Math.min(0, ...vals);
  const hi = Math.max(...vals, ref ?? 0) * 1.1;
  const f = frame(canvas, { x0: -0.5, x1: n - 0.5, y0: lo, y1: hi, xticks: [], yfmt: fmt, pad: { b: 40 } });
  const { ctx, c, X, Y } = f;
  const bw = ((f.width - f.p.l - f.p.r) / n) * 0.8;
  series.forEach((s, k) => {
    const sub = bw / series.length;
    s.values.forEach((v, i) => {
      const x = X(i) - bw / 2 + k * sub;
      const y = Y(Math.max(v, 0));
      const h = Math.abs(Y(v) - Y(0));
      if (s.outline) {
        ctx.strokeStyle = c[s.color];
        ctx.lineWidth = 1.2;
        ctx.strokeRect(x + 0.6, Math.min(Y(v), Y(0)) + 0.6, sub - 1.2, Math.max(h - 1.2, 0.5));
      } else {
        ctx.fillStyle = c[s.color];
        ctx.fillRect(x, v >= 0 ? y : Y(0), sub - 0.5, h);
      }
    });
  });
  if (ref !== null) line(ctx, [[f.p.l, Y(ref)], [f.width - f.p.r, Y(ref)]], c.faint, 1, [3, 3]);
  ctx.font = MONO(Math.max(7, Math.min(9, bw)));
  ctx.fillStyle = c.soft;
  info.tickers.forEach((t, i) => {
    ctx.save();
    ctx.translate(X(i), f.height - f.p.b + 4);
    ctx.rotate(-Math.PI / 2.6);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(t, 0, 0);
    ctx.restore();
  });
  return f;
}

function drawParity() {
  if (!par) return;
  const r = par.rows[$("p-which").value];
  barsChart($("p-chart"), [{ values: r.w, color: "intaglio" }, { values: r.rc, color: "serial", outline: true }], { ref: 1 / r.w.length });
  const maxRc = Math.max(...r.rc);
  const i = r.rc.indexOf(maxRc);
  $("p-meta").textContent = `vol ${pct(r.vol)} · largest risk share ${info.tickers[i]} ${pct(maxRc)}${$("p-which").value === "risk_parity" ? ` · ${par.iterations} Newton steps` : ""}`;
}
onRedraw(drawParity);

const views = [{ long: "XLK", short: "XLU", q: 0.03, conf: 1 }, { long: "GLD", short: "", q: 0.06, conf: 0.5 }];
function renderViews() {
  const opts = (sel, blank) => (blank ? `<option value=""${sel ? "" : " selected"}>nothing (absolute view)</option>` : "") + info.tickers.map((t) => `<option${t === sel ? " selected" : ""}>${t}</option>`).join("");
  $("bl-views").innerHTML = views.map((v, k) => `<div class="view" data-k="${k}">
    <select data-f="long" aria-label="Asset expected to do better">${opts(v.long)}</select>
    <span>beats</span>
    <select data-f="short" aria-label="Asset expected to do worse">${opts(v.short, true)}</select>
    <span>by</span>
    <input type="range" data-f="q" min="-0.1" max="0.15" step="0.005" value="${v.q}" aria-label="Size of the view" /> <output>${pct(v.q, 1)} a year</output>
    <span>confidence</span>
    <input type="range" data-f="conf" min="-2" max="3" step="0.1" value="${Math.log10(v.conf)}" aria-label="Confidence in the view" /> <output>× ${num(v.conf, v.conf < 1 ? 2 : 1)}</output>
    <button type="button" class="remove" aria-label="Remove this view">remove</button>
  </div>`).join("");
  $("bl-views").querySelectorAll(".view").forEach((el) => {
    const k = Number(el.dataset.k);
    el.querySelectorAll("[data-f]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const fld = inp.dataset.f;
        if (fld === "conf") views[k].conf = 10 ** Number(inp.value);
        else if (fld === "q") views[k].q = Number(inp.value);
        else views[k][fld] = inp.value;
        const outs = el.querySelectorAll("output");
        outs[0].textContent = `${pct(views[k].q, 1)} a year`;
        outs[1].textContent = `× ${num(views[k].conf, views[k].conf < 1 ? 2 : 1)}`;
        el.querySelector("span").textContent = views[k].short ? "beats" : "returns";
        el.querySelectorAll("span")[1].textContent = views[k].short ? "by" : "";
        loadBL();
      });
    });
    el.querySelector(".remove").addEventListener("click", () => {
      views.splice(k, 1);
      renderViews();
      loadBL();
    });
    el.querySelector("span").textContent = views[k].short ? "beats" : "returns";
    el.querySelectorAll("span")[1].textContent = views[k].short ? "by" : "";
  });
  $("bl-add").disabled = views.length >= 4;
  $("bl-hint").textContent = views.length ? "" : "No views: the posterior is the prior and the weights are the benchmark.";
}
$("bl-add").addEventListener("click", () => {
  views.push({ long: "EEM", short: "EFA", q: 0.02, conf: 1 });
  renderViews();
  loadBL();
});

let bl = null;
const loadBL = latest(async () => {
  await ready;
  bl = await runtime.call("black_litterman", { views, end: state.frontierEnd ?? null });
  drawBL();
});
function drawBL() {
  if (!bl) return;
  barsChart($("bl-mu"), [{ values: bl.pi, color: "faint", outline: true }, { values: bl.mu, color: "steel" }], { fmt: (v) => pct(v, 0) });
  barsChart($("bl-w"), [{ values: bl.w_long, color: "intaglio" }], { ref: 1 / bl.w_long.length });
  $("bl-w-meta").textContent = views.length ? "dashed line: 1/31, the weights with no views" : "no views: exactly 1/31 each";
}
onRedraw(drawBL);

let cv = null;
const runCvar = latest(async () => {
  await ready;
  $("cv-run").disabled = true;
  $("cv-meta").textContent = "solving…";
  try {
    cv = await runtime.call("cvar_lp", { alpha: Number($("cv-alpha").value), lookback: Number($("cv-look").value), end: state.frontierEnd ?? null });
    drawCvar();
  } finally {
    $("cv-run").disabled = false;
  }
});
$("cv-run").addEventListener("click", () => runCvar());

function drawCvar() {
  if (!cv) return;
  const r = cv.rows;
  const k = r.min_cvar.loss.length;
  const all = [...r.min_cvar.loss, ...r.min_var.loss, ...r.equal.loss];
  const f = frame($("cv-chart"), { x0: 0.5, x1: k + 0.5, y0: 0, y1: Math.max(...all) * 1.08, xfmt: (v) => String(Math.round(v)), yfmt: (v) => pct(v, 1) });
  for (const [key, col] of [["equal", "bronze"], ["min_var", "steel"], ["min_cvar", "serial"]]) {
    line(f.ctx, r[key].loss.map((v, i) => [f.X(i + 1), f.Y(v)]), f.c[col], key === "min_cvar" ? 2 : 1.4, key === "equal" ? [5, 3] : []);
  }
  const tail = Math.round((1 - cv.alpha) * Number($("cv-look").value));
  line(f.ctx, [[f.X(tail + 0.5), f.p.t], [f.X(tail + 0.5), f.Y(0)]], f.c.faint, 1, [2, 3]);
  f.ctx.font = MONO(9.5);
  f.ctx.fillStyle = f.c.faint;
  f.ctx.textAlign = "left";
  f.ctx.textBaseline = "top";
  f.ctx.fillText(`← the ${tail} days CVaR averages`, f.X(tail + 0.5) + 4, f.p.t + 2);
  $("cv-meta").textContent = `${longDate(cv.window[0])} – ${longDate(cv.window[1])}`;
  const row = (name, x) => `<tr><td>${name}</td><td>${pct(x.var, 3)}</td><td>${pct(x.cvar, 3)}</td><td>${pct(x.vol)}</td><td>${x.w.filter((v) => v > 1e-4).length}</td></tr>`;
  const a = M.backtest.cvar_audit;
  $("cv-readout").innerHTML = `<table class="data"><thead><tr><th>portfolio</th><th>VaR</th><th>CVaR</th><th>vol</th><th>holdings</th></tr></thead><tbody>${row("min CVaR", r.min_cvar)}${row("min variance", r.min_var)}${row("equal weight", r.equal)}</tbody></table>` +
    dl([
      ["LP size (rows × columns)", `${cv.size[0]} × ${cv.size[1]}`],
      ["Interior-point iterations", String(cv.iterations)],
      ["Status, residual", `${cv.status}, ${cv.residual < 1e-12 ? "below 10^−12" : cv.residual.toExponential(0).replace("e-", "×10^−")}`],
      ["Solve time in this tab", `${thousands(Math.round(cv.lp_ms))} ms`],
    ]) + `<p>Offline, all ${a.n} monthly solves in the backtest were checked against HiGHS: the CVaR agreed to ${a.max_rel_cvar.toExponential(0).replace("e-", "×10^−")} relative and the weights to ${a.max_dw.toExponential(0).replace("e-", "×10^−")}. ${a.n - a.optimal} of them stopped as "stalled" just short of the tolerance, a known weakness of interior-point methods on an LP this degenerate.</p>`;
}
onRedraw(drawCvar);

// ---------------------------------------------------------------- boot
function fillHero() {
  const s = M.backtest.summary;
  $("h-sharpe").textContent = num(s["Risk parity"].sharpe, 2);
  $("h-sharpe-ci").textContent = `95% interval [${num(s["Risk parity"].sharpe_lo, 2)}, ${num(s["Risk parity"].sharpe_hi, 2)}]; 1/N: ${num(s["1/N"].sharpe, 2)}`;
  const spy = M.normality.rows.find((r) => r.ticker === "SPY");
  $("h-tails").textContent = String(spy.beyond4);
  $("h-tails-sub").textContent = `a normal curve expects ${num(M.normality.expected_beyond[4], 1)}`;
  $("h-cheat").textContent = num(s.lookahead.sharpe, 2);
  $("serial-date").textContent = `${longDate(M.data.first)} – ${longDate(M.data.last)}`;
}

async function boot() {
  drawBorder();
  drawRosette();
  [M, BT] = await Promise.all([metricsP, backtestP]);
  fillHero();
  info = { tickers: M.data.tickers, names: M.data.names };
  fillAllAssets();
  fillFrontierCheck();
  fillCovStatic();
  fillVarTable();
  buildChips();
  useStored();
  fillBacktestVerdict();
  const opts = M.data.tickers.map((t) => `<option value="${t}">${t}, ${M.data.names[t]}</option>`).join("");
  $("t-ticker").innerHTML = opts;
  $("t-ticker").value = "SPY";
  $("v-port").innerHTML = `<option value="SPY">SPY</option><option value="60/40">60/40 SPY and IEF</option><option value="1/N">1/N, all 31</option>` + opts.replace('value="SPY"', 'value="SPY" disabled');
  $("s-name").innerHTML = CHEAP_NAMES.map((n) => `<option${n === "Risk parity" ? " selected" : ""}>${n}</option>`).join("");
  $("t-ticker").addEventListener("input", () => loadTails());
  $("t-log").addEventListener("input", () => drawTails());

  info = { ...info, ...(await ready) };
  // frontier slider: month starts with a full lookback behind them; default to the last with a year after it
  const months = info.months;
  const minK = months.findIndex((i) => i >= 1008);
  $("f-end").min = String(minK);
  $("f-end").max = String(months.length - 1);
  let k = months.length - 1;
  while (k > minK && months[k] + 252 > info.T) k--;
  $("f-end").value = String(k);
  renderViews();
  loadTails();
  await loadFrontier();
  loadVar();
  loadSharpe();
  loadBL();
  runCvar();
}
const CHEAP_NAMES = ["1/N", "SPY", "60/40", "Risk parity", "Inverse volatility", "Min-var long-only, LW", "Min-var, Ledoit–Wolf", "Max Sharpe long-only", "Min-var, sample"];
boot().catch((err) => {
  console.error(err);
  $("runtime").dataset.state = "failed";
  $("runtime").textContent = `Something went wrong: ${err.message}`;
});
