import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, hexToRgb, mix, onThemeChange } from "../../shared/ui.js";

const own = [
  "fcast/__init__.py", "fcast/acf.py", "fcast/ar.py", "fcast/optim.py", "fcast/holtwinters.py", "fcast/arima.py",
  "fcast/calendar.py", "fcast/data.py", "fcast/gbm.py", "fcast/metrics.py", "fcast/models.py",
  "web/__init__.py", "web/bridge.py", "data/hourly.csv",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files: own, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. The charts in entries I to III are computed in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const walkP = fetch("../data/web/walk.json").then((r) => r.json());

// ---------------------------------------------------------------- formatting and dates
const minus = (s) => String(s).replace(/-/g, "−");
const num = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x) ? "–" : minus(x.toFixed(d)));
const pct = (x, d = 1) => (x === null || x === undefined ? "–" : minus(`${(x * 100).toFixed(d)}%`));
const thousands = (n) => (n === null || n === undefined ? "–" : Math.round(n).toLocaleString("en-US"));
// Python date ordinals: day 1 is 0001-01-01. JS epoch 1970-01-01 is ordinal 719163.
const ORD0 = 719163;
const ordToDate = (o) => new Date((o - ORD0) * 86400000);
const ordToIso = (o) => ordToDate(o).toISOString().slice(0, 10);
const isoToOrd = (iso) => Math.round(Date.parse(`${iso}T00:00:00Z`) / 86400000) + ORD0;
const longDate = (o) => ordToDate(o).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const shortDate = (o) => ordToDate(o).toLocaleDateString("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });

function colors() {
  return {
    ink: cssColor("--ink"), soft: cssColor("--ink-soft"), faint: cssColor("--ink-faint"), rule: cssColor("--rule"),
    sheet: cssColor("--sheet"), surface: cssColor("--surface"), gmin: cssColor("--grid-minor"), gmaj: cssColor("--grid-major"),
    fc: cssColor("--pen-fc"), b80: cssColor("--band-80"), b95: cssColor("--band-95"), temp: cssColor("--pen-temp"),
    fpl: cssColor("--pen-fpl"), miss: cssColor("--miss"), amber: cssColor("--amber"),
  };
}
function blend(a, b, t) {
  const [r, g, bl] = mix(hexToRgb(a), hexToRgb(b), t);
  return `rgb(${r}, ${g}, ${bl})`;
}
const MONO = (px) => `${px}px "Courier Prime", "Courier New", monospace`;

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

/** Chart paper: a fine and a coarse grid in the recorder's red, then axes and labels. */
function frame(canvas, { x0, x1, y0, y1, pad = {}, xfmt = (v) => num(v, 0), yfmt = (v) => num(v, 0), xticks, yticks, minorX, minorY, paper = true }) {
  const { ctx, width, height } = fitCanvas(canvas);
  const c = colors();
  const p = { l: 52, r: 12, t: 10, b: 26, ...pad };
  ctx.clearRect(0, 0, width, height);
  const X = (v) => p.l + ((v - x0) / (x1 - x0)) * (width - p.l - p.r);
  const Y = (v) => height - p.b - ((v - y0) / (y1 - y0)) * (height - p.t - p.b);
  const invX = (px) => x0 + ((px - p.l) / (width - p.l - p.r)) * (x1 - x0);
  const xt = xticks || niceTicks(x0, x1, Math.max(3, Math.floor((width - p.l - p.r) / 90)));
  const yt = yticks || niceTicks(y0, y1, Math.max(3, Math.floor((height - p.t - p.b) / 48)));
  ctx.lineWidth = 1;
  if (paper) {
    ctx.strokeStyle = c.gmin;
    ctx.beginPath();
    for (const v of minorX || []) {
      const x = Math.round(X(v)) + 0.5;
      ctx.moveTo(x, p.t);
      ctx.lineTo(x, height - p.b);
    }
    for (const v of minorY || []) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.moveTo(p.l, y);
      ctx.lineTo(width - p.r, y);
    }
    ctx.stroke();
  }
  ctx.strokeStyle = c.gmaj;
  ctx.beginPath();
  for (const v of yt) {
    const y = Math.round(Y(v)) + 0.5;
    ctx.moveTo(p.l, y);
    ctx.lineTo(width - p.r, y);
  }
  for (const v of xt) {
    const x = Math.round(X(v)) + 0.5;
    ctx.moveTo(x, p.t);
    ctx.lineTo(x, height - p.b);
  }
  ctx.stroke();
  ctx.font = MONO(11);
  ctx.fillStyle = c.faint;
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  for (const v of yt) ctx.fillText(minus(yfmt(v)), p.l - 6, Y(v));
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of xt) ctx.fillText(minus(xfmt(v)), X(v), height - p.b + 6);
  ctx.strokeStyle = c.faint;
  ctx.strokeRect(p.l + 0.5, p.t + 0.5, width - p.l - p.r - 1, height - p.t - p.b - 1);
  return { ctx, width, height, X, Y, invX, p, c };
}

function line(ctx, xs, ys, X, Y, color, w = 1.6, dash = []) {
  ctx.strokeStyle = color;
  ctx.lineWidth = w;
  ctx.setLineDash(dash);
  ctx.beginPath();
  let pen = false;
  for (let i = 0; i < xs.length; i++) {
    if (ys[i] === null || ys[i] === undefined || Number.isNaN(ys[i])) {
      pen = false;
      continue;
    }
    const x = X(xs[i]);
    const y = Y(ys[i]);
    if (pen) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
    pen = true;
  }
  ctx.stroke();
  ctx.setLineDash([]);
}

function band(ctx, xs, lo, hi, X, Y, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  for (let i = 0; i < xs.length; i++) ctx.lineTo(X(xs[i]), Y(hi[i]));
  for (let i = xs.length - 1; i >= 0; i--) ctx.lineTo(X(xs[i]), Y(lo[i]));
  ctx.closePath();
  ctx.fill();
}

function extent(...arrays) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const a of arrays) for (const v of a || []) if (v !== null && v !== undefined && Number.isFinite(v)) {
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  return [lo, hi];
}

function readout(el, items) {
  el.innerHTML = items.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
}

function pressed(group, attr, value) {
  document.querySelectorAll(`[${attr}]`).forEach((b) => b.setAttribute("aria-pressed", String(b.getAttribute(attr) === value)));
}

const redraws = [];
const onResize = debounce(() => redraws.forEach((f) => f()), 120);
window.addEventListener("resize", onResize);
onThemeChange(() => setTimeout(() => redraws.forEach((f) => f()), 30));

// ---------------------------------------------------------------- hero strip chart
const hero = { end: isoToOrd("2026-08-17"), data: null };

function drawHero() {
  const d = hero.data;
  if (!d) return;
  const n = d.demand.length;
  const xs = d.demand.map((_, i) => i);
  const [lo, hi] = extent(d.demand);
  const ylo = Math.floor(lo / 2000) * 2000;
  const yhi = Math.ceil(hi / 2000) * 2000;
  const dayStarts = [];
  for (let i = 0; i < n; i++) if (d.hour[i] === 0) dayStarts.push(i);
  const minor = [];
  for (let i = 0; i < n; i++) if (d.hour[i] % 6 === 0) minor.push(i);
  const every = Math.max(1, Math.ceil((14 * 64) / Math.max(1, $("hero-chart").getBoundingClientRect().width - 92)));
  const f = frame($("hero-chart"), {
    x0: 0, x1: n - 1, y0: ylo, y1: yhi, pad: { r: 40 },
    xticks: dayStarts.filter((_, k) => k % every === 0), minorX: minor,
    minorY: niceTicks(ylo, yhi, 16), xfmt: (i) => shortDate(d.date[Math.round(i)]), yfmt: (v) => `${v / 1000}k`,
  });
  const { ctx, X, Y, c, width, p } = f;
  // temperature on its own right-hand scale
  const [tlo, thi] = extent(d.temp);
  const t0 = Math.floor(tlo / 5) * 5;
  const t1 = Math.ceil(thi / 5) * 5 + 5;
  const YT = (v) => p.t + (1 - (v - t0) / (t1 - t0)) * (f.height - p.t - p.b);
  line(ctx, xs, d.temp, X, YT, c.temp, 1.2);
  ctx.font = MONO(11);
  ctx.fillStyle = c.temp;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const v of niceTicks(t0, t1, 4)) ctx.fillText(`${v}°`, width - p.r + 4, YT(v));
  line(ctx, xs, d.demand, X, Y, c.ink, 1.7);
  // mark the hours the cleaning step replaced
  ctx.strokeStyle = c.miss;
  ctx.lineWidth = 1.4;
  for (const i of d.repaired) {
    const x = X(i);
    const y = Y(d.demand[i]);
    ctx.beginPath();
    ctx.moveTo(x - 3, y - 3);
    ctx.lineTo(x + 3, y + 3);
    ctx.moveTo(x + 3, y - 3);
    ctx.lineTo(x - 3, y + 3);
    ctx.stroke();
  }
  let k = 0;
  for (let i = 1; i < n; i++) if (d.demand[i] > d.demand[k]) k = i;
  const peak = d.demand[k];
  const mean = d.demand.reduce((a, b) => a + b, 0) / n;
  $("hero-meta").textContent = `peak ${thousands(peak)} MWh · mean ${thousands(mean)}${d.repaired.length ? ` · ${d.repaired.length} hours repaired (×)` : ""}`;
}
redraws.push(drawHero);

const loadHero = latest(async () => {
  hero.data = await runtime.call("window", { end: hero.end, days: 14 });
  drawHero();
});

// ---------------------------------------------------------------- I. correlogram
const corr = { diff: "none", data: null };

function drawCorr() {
  const d = corr.data;
  if (!d) return;
  const canvas = $("acf-chart");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const c = colors();
  const half = (height - 8) / 2;
  const L = d.acf.length - 1;
  const panel = (vals, top, label) => {
    const p = { l: 44, r: 10, t: top + 14, b: height - top - half + 18 };
    const plotH = half - 32;
    const X = (k) => p.l + (k / L) * (width - p.l - p.r);
    const Y = (v) => p.t + (1 - (v + 1) / 2) * plotH;
    ctx.strokeStyle = c.gmin;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = 0; k <= L; k += 6) {
      ctx.moveTo(Math.round(X(k)) + 0.5, p.t);
      ctx.lineTo(Math.round(X(k)) + 0.5, p.t + plotH);
    }
    ctx.stroke();
    ctx.strokeStyle = c.gmaj;
    ctx.beginPath();
    for (let k = 0; k <= L; k += 24) {
      ctx.moveTo(Math.round(X(k)) + 0.5, p.t);
      ctx.lineTo(Math.round(X(k)) + 0.5, p.t + plotH);
    }
    for (const v of [-1, -0.5, 0, 0.5, 1]) {
      ctx.moveTo(p.l, Math.round(Y(v)) + 0.5);
      ctx.lineTo(width - p.r, Math.round(Y(v)) + 0.5);
    }
    ctx.stroke();
    ctx.fillStyle = blend(c.b95, c.sheet, 0.2);
    ctx.fillRect(p.l, Y(d.band), width - p.l - p.r, Y(-d.band) - Y(d.band));
    ctx.strokeStyle = c.ink;
    ctx.lineWidth = Math.max(1, Math.min(2.5, (width - 60) / L - 0.5));
    ctx.beginPath();
    for (let k = 1; k <= L; k++) {
      ctx.moveTo(X(k), Y(0));
      ctx.lineTo(X(k), Y(vals[k]));
    }
    ctx.stroke();
    ctx.font = MONO(11);
    ctx.fillStyle = c.faint;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const v of [-1, 0, 1]) ctx.fillText(minus(String(v)), p.l - 6, Y(v));
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillStyle = c.soft;
    ctx.fillText(label, p.l + 6, top);
    ctx.textAlign = "center";
    ctx.fillStyle = c.faint;
    for (let k = 0; k <= L; k += 24) if (k % (width < 500 ? 48 : 24) === 0) ctx.fillText(k === 0 ? "0" : `${k / 24}d`, X(k), p.t + plotH + 4);
  };
  panel(d.acf, 0, "ACF");
  panel(d.pacf, half + 8, "PACF");
}
redraws.push(drawCorr);

const loadCorr = latest(async () => {
  const end = isoToOrd("2025-11-24");
  const d = await runtime.call("correlogram", { end, weeks: 52, lag24: corr.diff !== "none", lag1: corr.diff === "24-1" });
  corr.data = d;
  drawCorr();
  $("acf-meta").textContent = `52 weeks to 24 Nov 2025 · n = ${thousands(d.n)} · ${d.ms} ms`;
  const adfOk = d.adf < d.adf_crit;
  const kpssOk = d.kpss < d.kpss_crit;
  $("acf-verdicts").innerHTML = `
    <span class="verdict ${adfOk ? "pass" : "fail"}">ADF ${num(d.adf)} vs ${num(d.adf_crit)}: <b>${adfOk ? "no random walk" : "can't rule out a random walk"}</b></span>
    <span class="verdict ${kpssOk ? "pass" : "fail"}">KPSS ${num(d.kpss, 3)} vs ${num(d.kpss_crit, 3)}: <b>${kpssOk ? "no drift found" : "drifts"}</b></span>
    <span class="verdict">lag 1 ${num(d.acf[1], 3)} · lag 24 ${num(d.acf[24], 3)} · lag 168 ${num(d.acf[168] ?? NaN, 3)}</span>`;
});

document.querySelectorAll("[data-diff]").forEach((b) =>
  b.addEventListener("click", () => {
    corr.diff = b.dataset.diff;
    pressed(null, "data-diff", corr.diff);
    loadCorr();
  }),
);

// ---------------------------------------------------------------- I. Yule-Walker vs least squares
const arState = { data: null };

function drawAR() {
  const d = arState.data;
  if (!d) return;
  const p = d.yw.length;
  const [lo, hi] = extent(d.yw, d.ls);
  const yl = Math.min(-0.2, lo * 1.1);
  const yh = Math.max(0.2, hi * 1.1);
  const f = frame($("ar-chart"), {
    x0: 0.5, x1: p + 0.5, y0: yl, y1: yh, xticks: niceTicks(1, p, 8).filter((v) => v >= 1 && Number.isInteger(v)),
    yfmt: (v) => num(v, 1),
  });
  const { ctx, X, Y, c } = f;
  const w = Math.max(1, ((X(2) - X(1)) * 0.8) / 2);
  ctx.strokeStyle = c.faint;
  ctx.beginPath();
  ctx.moveTo(X(0.5), Y(0));
  ctx.lineTo(X(p + 0.5), Y(0));
  ctx.stroke();
  for (let k = 1; k <= p; k++) {
    ctx.fillStyle = c.ink;
    ctx.fillRect(X(k) - w, Math.min(Y(0), Y(d.yw[k - 1])), w, Math.abs(Y(d.yw[k - 1]) - Y(0)));
    ctx.fillStyle = c.fc;
    ctx.fillRect(X(k), Math.min(Y(0), Y(d.ls[k - 1])), w, Math.abs(Y(d.ls[k - 1]) - Y(0)));
  }
}
redraws.push(drawAR);

const loadAR = latest(async (p) => {
  const d = await runtime.call("ar_fit", { end: isoToOrd("2025-11-24"), p, weeks: 52 });
  arState.data = d;
  drawAR();
  $("ar-meta").textContent = `largest gap ${d.gap.toExponential(1).replace("-", "−")} · Yule–Walker ${d.ms_yw} ms, least squares ${d.ms_ls} ms · AIC prefers p = ${d.best_p}`;
});
$("ar-p").addEventListener("input", (e) => {
  $("ar-p-out").textContent = e.target.value;
  loadAR(Number(e.target.value));
});

// ---------------------------------------------------------------- shared: one forecast day chart
const PAST = 36; // hours of history drawn before the issue time

function drawForecastDay(canvas, res, { showFpl = true } = {}) {
  const day = res.day;
  const past = res.past.slice(-PAST);
  const np = past.length;
  const nf = day.mean.length;
  const xsPast = past.map((_, i) => i - np);
  const xsF = day.mean.map((_, i) => i + 15);
  const [lo, hi] = extent(past, day.actual, day.lo95, day.hi95, showFpl ? day.fpl : []);
  const y0 = Math.floor(lo / 2000) * 2000;
  const y1 = Math.ceil(hi / 2000) * 2000;
  const ticks = [-24, 0, 15, 15 + 12, 15 + nf];
  const f = frame(canvas, {
    x0: -np, x1: 15 + nf, y0, y1, pad: { r: 24 }, xticks: ticks.filter((t) => t >= -np), minorX: niceTicks(-np, 15 + nf, 24),
    minorY: niceTicks(y0, y1, 14), yfmt: (v) => `${v / 1000}k`,
    xfmt: (v) => (v === 0 ? "issued 09:00" : v === 15 ? "0:00" : v === 27 ? "noon" : v === 15 + nf ? "24:00" : "−1 day"),
  });
  const { ctx, X, Y, c } = f;
  // the stretch between the issue time and midnight: not forecast, not yet seen
  ctx.fillStyle = blend(c.gmin, c.sheet, 0.3);
  ctx.fillRect(X(0), f.p.t, X(15) - X(0), f.height - f.p.t - f.p.b);
  band(ctx, xsF, day.lo95, day.hi95, X, Y, c.b95);
  band(ctx, xsF, day.lo80, day.hi80, X, Y, c.b80);
  line(ctx, xsPast, past, X, Y, c.ink, 1.6);
  if (showFpl) line(ctx, xsF, day.fpl, X, Y, c.fpl, 1.4, [5, 3]);
  line(ctx, xsF, day.mean, X, Y, c.fc, 2);
  line(ctx, xsF, day.actual, X, Y, c.ink, 1.6);
  ctx.fillStyle = c.miss;
  for (let i = 0; i < nf; i++) {
    const a = day.actual[i];
    if (a < day.lo80[i] || a > day.hi80[i]) {
      ctx.beginPath();
      ctx.arc(X(xsF[i]), Y(a), 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  let ae = 0;
  let inside = 0;
  for (let i = 0; i < nf; i++) {
    ae += Math.abs(day.mean[i] - day.actual[i]) / day.actual[i];
    if (day.actual[i] >= day.lo80[i] && day.actual[i] <= day.hi80[i]) inside++;
  }
  return { mape: ae / nf, inside, n: nf };
}

// ---------------------------------------------------------------- II. Holt-Winters
const hw = { day: isoToOrd("2026-08-16"), seasonal: "mul", crit: "day", res: null, surf: null };

function drawHW() {
  if (!hw.res) return;
  const s = drawForecastDay($("hw-chart"), hw.res);
  $("hw-meta").textContent = `${longDate(hw.day + 1)} · off by ${pct(s.mape)} on average · ${s.inside}/${s.n} hours inside 80%`;
}
function drawSurface() {
  const d = hw.surf;
  if (!d) return;
  const canvas = $("surf-chart");
  const { ctx, width, height } = fitCanvas(canvas);
  const c = colors();
  ctx.clearRect(0, 0, width, height);
  const p = { l: 40, r: 10, t: 10, b: 34 };
  const n = d.alpha.length;
  const W = (width - p.l - p.r) / n;
  const H = (height - p.t - p.b) / n;
  const flat = d.rmse.flat().filter(Number.isFinite);
  const lo = Math.min(...flat);
  const hi = Math.min(Math.max(...flat), lo * 3);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const v = d.rmse[i][j];
    const t = Number.isFinite(v) ? Math.min(1, (v - lo) / (hi - lo)) : 1;
    ctx.fillStyle = blend(c.fc, c.sheet, Math.sqrt(t));
    ctx.fillRect(p.l + i * W, height - p.b - (j + 1) * H, W + 0.5, H + 0.5);
  }
  const fx = p.l + ((d.fit_alpha - d.alpha[0]) / (d.alpha[n - 1] - d.alpha[0])) * (n - 1) * W + W / 2;
  const fy = height - p.b - ((d.fit_gamma_share - d.gamma_share[0]) / (d.gamma_share[n - 1] - d.gamma_share[0])) * (n - 1) * H - H / 2;
  ctx.strokeStyle = c.miss;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(Math.min(Math.max(fx, p.l), width - p.r), Math.min(Math.max(fy, p.t), height - p.b), 7, 0, Math.PI * 2);
  ctx.stroke();
  ctx.font = MONO(11);
  ctx.fillStyle = c.faint;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of [0, 0.5, 1]) ctx.fillText(String(v), p.l + v * n * W, height - p.b + 4);
  ctx.fillText("α, the weight on each new reading", p.l + (n * W) / 2, height - p.b + 18);
  ctx.save();
  ctx.translate(12, p.t + (n * H) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("γ / (1 − α)", 0, -4);
  ctx.restore();
  $("surf-meta").textContent = `${hw.crit === "day" ? "16–39 h" : "next-hour"} RMSE · best ${thousands(lo)} MWh · ${(d.ms / 1000).toFixed(1)} s`;
}
redraws.push(drawHW, drawSurface);

const loadHW = latest(async () => {
  $("hw-meta").textContent = "fitting…";
  const args = { day: hw.day, seasonal: hw.seasonal, m: 168, day_ahead: hw.crit === "day" };
  const res = await runtime.call("holt_winters", args);
  hw.res = res;
  drawHW();
  readout($("hw-readout"), [
    ["α level", num(res.alpha, 3)], ["β* trend", num(res.beta_star, 3)], ["γ season", num(res.gamma, 3)],
    ["φ damping", num(res.phi, 3)], ["Next-hour RMSE in fit", `${thousands(res.one_step_rmse)} MWh`],
    ["Day-ahead RMSE in fit", res.day_ahead_rmse ? `${thousands(res.day_ahead_rmse)} MWh` : "not the target"],
    ["Nelder–Mead evaluations", res.nfev], ["Time", `${(res.ms / 1000).toFixed(2)} s`],
  ]);
  hw.surf = await runtime.call("hw_surface", { ...args, n: 13 });
  drawSurface();
});
document.querySelectorAll("[data-hw-seas]").forEach((b) => b.addEventListener("click", () => {
  hw.seasonal = b.dataset.hwSeas;
  pressed(null, "data-hw-seas", hw.seasonal);
  loadHW();
}));
document.querySelectorAll("[data-hw-crit]").forEach((b) => b.addEventListener("click", () => {
  hw.crit = b.dataset.hwCrit;
  pressed(null, "data-hw-crit", hw.crit);
  loadHW();
}));

// ---------------------------------------------------------------- III. SARIMA and the Kalman filter
const sar = { day: isoToOrd("2026-08-16"), res: null };

function drawSAR() {
  const r = sar.res;
  if (!r) return;
  const s = drawForecastDay($("sar-chart"), r);
  $("ar2-meta").textContent = `${longDate(sar.day + 1)} · off by ${pct(s.mape)} · ${s.inside}/${s.n} inside 80%`;
  // filter panel: F_t settling (top), innovation autocorrelation (bottom)
  const canvas = $("kf-chart");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const c = colors();
  const half = height / 2;
  const F = r.F;
  const pad = { l: 40, r: 10 };
  const Xa = (i) => pad.l + (i / (F.length - 1)) * (width - pad.l - pad.r);
  const fmax = Math.max(...F);
  const fmin = Math.min(...F);
  const lmax = Math.log10(fmax);
  const lmin = Math.log10(fmin);
  const Ya = (v) => 18 + (1 - (Math.log10(v) - lmin) / (lmax - lmin || 1)) * (half - 44);
  ctx.strokeStyle = c.gmaj;
  ctx.strokeRect(pad.l + 0.5, 18.5, width - pad.l - pad.r - 1, half - 44);
  line(ctx, F.map((_, i) => i), F, Xa, Ya, c.fc, 1.8);
  ctx.font = MONO(11);
  ctx.fillStyle = c.soft;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("filter variance F, first 200 hours (log scale)", pad.l, 2);
  ctx.fillStyle = c.faint;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(num(fmax, 2), pad.l - 4, Ya(fmax));
  ctx.fillText(num(fmin, 2), pad.l - 4, Ya(fmin));
  const acf = r.inn_acf;
  const L = acf.length - 1;
  const top = half + 18;
  const hgt = half - 44;
  const Xb = (k) => pad.l + (k / L) * (width - pad.l - pad.r);
  const Yb = (v) => top + (1 - (v + 0.5) / 1) * hgt;
  ctx.strokeStyle = c.gmaj;
  ctx.strokeRect(pad.l + 0.5, top + 0.5, width - pad.l - pad.r - 1, hgt);
  const bandv = 1.96 / Math.sqrt(r.F.length > 0 ? 672 - 24 : 600);
  ctx.fillStyle = blend(c.b95, c.sheet, 0.2);
  ctx.fillRect(pad.l, Yb(bandv), width - pad.l - pad.r, Yb(-bandv) - Yb(bandv));
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let k = 1; k <= L; k++) {
    ctx.moveTo(Xb(k), Yb(0));
    ctx.lineTo(Xb(k), Yb(Math.max(-0.5, Math.min(0.5, acf[k]))));
  }
  ctx.stroke();
  ctx.fillStyle = c.soft;
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("ACF of what the model left over, 3 days of lags", pad.l, half + 2);
  ctx.fillStyle = c.faint;
  ctx.textAlign = "center";
  for (const k of [24, 48, 72]) ctx.fillText(`${k / 24}d`, Xb(k), top + hgt + 4);
  $("kf-meta").textContent = `Ljung–Box Q = ${num(r.lb_q, 0)}, p ${r.lb_p < 0.001 ? "< 0.001" : `= ${num(r.lb_p, 3)}`}`;
}
redraws.push(drawSAR);

const loadSAR = latest(async () => {
  $("ar2-meta").textContent = "maximising the likelihood…";
  const args = { day: sar.day, p: Number($("sar-p").value), q: Number($("sar-q").value), Q: Number($("sar-Q").value) };
  const r = await runtime.call("sarima", args);
  sar.res = r;
  drawSAR();
  readout($("sar-readout"), [
    ["Model", r.label.replace("ARIMA", "ARIMA ")], ["Log-likelihood", num(r.loglik, 1)], ["AIC", num(r.aic, 1)],
    ["AR φ", r.phi.length ? r.phi.map((v) => num(v, 3)).join(", ") : "none"],
    ["MA θ", r.theta.length ? r.theta.map((v) => num(v, 3)).join(", ") : "none"],
    ["Seasonal MA Θ", r.Theta.length ? r.Theta.map((v) => num(v, 3)).join(", ") : "none"],
    ["Likelihood evaluations", r.nfev], ["Fit time", `${(r.ms_fit / 1000).toFixed(2)} s`],
  ]);
});
["sar-p", "sar-q", "sar-Q"].forEach((id) => $(id).addEventListener("change", () => loadSAR()));

// ---------------------------------------------------------------- date inputs
function wireDate(id, initial, min, max, onPick) {
  const el = $(id);
  el.value = ordToIso(initial);
  el.min = ordToIso(min);
  el.max = ordToIso(max);
  el.addEventListener("change", () => {
    if (!el.value) return;
    const o = Math.min(max, Math.max(min, isoToOrd(el.value)));
    onPick(o);
  });
}

// ---------------------------------------------------------------- IV. the year's scores
const MAIN = ["snaive24", "snaive168", "hw_mul168", "hw_mul168_da", "sarima", "dhr", "gbm", "gbm_cal", "fpl", "fpl_cal"];
const walk = { data: null, metrics: null, model: "dhr", day: null };

function board(m) {
  const t = m.walk.table;
  const groups = m.walk.groups;
  const head = `<thead><tr><th>Model</th><th>MASE</th><th>Average miss</th><th>80% range<br>caught</th><th>95% range<br>caught</th><th>80% range<br>width</th><th>Interval<br>score</th></tr></thead>`;
  const best = Math.min(...Object.keys(t).filter((k) => k !== "fpl").map((k) => t[k].mase));
  let rows = "";
  for (const [title, keys] of groups) {
    rows += `<tr class="group"><td colspan="7">${title}</td></tr>`;
    for (const k of keys) {
      const r = t[k];
      if (!r) continue;
      const cov = (v, lo, hi, target) => {
        if (v === null || v === undefined) return "–";
        const ok = lo <= target && target <= hi;
        return `<span class="${ok ? "good" : "bad"}">${pct(v)}</span>`;
      };
      rows += `<tr><td><span class="long">${r.name}</span><span class="short">${m.walk.short[k]}</span></td><td class="${r.mase === best ? "good" : ""}">${num(r.mase, 3)}</td><td>${pct(r.mape, 2)}</td>
        <td>${cov(r.cov80, r.cov80_lo, r.cov80_hi, 0.8)}</td><td>${cov(r.cov95, r.cov95_lo, r.cov95_hi, 0.95)}</td>
        <td>${r.width80 ? `${thousands(r.width80)} MWh` : "–"}</td><td>${r.is80 ? num(r.is80, 2) : "–"}</td></tr>`;
    }
  }
  $("board").insertAdjacentHTML("beforeend", head + `<tbody>${rows}</tbody>`);
}

function drawCoverage() {
  const m = walk.metrics;
  if (!m) return;
  const t = m.walk.table;
  const keys = m.walk.order.filter((k) => t[k] && t[k].cov80 !== null);
  const canvas = $("cover-chart");
  canvas.style.height = `${keys.length * 30 + 40}px`;
  const narrow = canvas.getBoundingClientRect().width < 560;
  const f = frame(canvas, {
    x0: 0.4, x1: 1, y0: keys.length, y1: 0, pad: { l: narrow ? 200 : 290, t: 6, b: 28, r: 16 },
    xticks: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], yticks: [], xfmt: (v) => `${Math.round(v * 100)}%`, paper: false,
  });
  const { ctx, X, Y, c } = f;
  ctx.strokeStyle = c.miss;
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(X(0.8), f.p.t);
  ctx.lineTo(X(0.8), f.height - f.p.b);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.font = MONO(12);
  keys.forEach((k, i) => {
    const r = t[k];
    const y = Y(i + 0.5);
    ctx.strokeStyle = c.fc;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(X(Math.max(0.4, r.cov80_lo)), y);
    ctx.lineTo(X(Math.min(1, r.cov80_hi)), y);
    ctx.stroke();
    ctx.fillStyle = c.ink;
    ctx.beginPath();
    ctx.arc(X(Math.max(0.4, r.cov80)), y, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = c.soft;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.font = MONO(narrow ? 10 : 12);
    ctx.fillText(m.walk.short[k], f.p.l - 8, y);
  });
}
redraws.push(drawCoverage);

function dayIndex(o) {
  return walk.data.days.indexOf(o);
}

const CAL_MAX = 0.15; // a day's average miss that gets the darkest shade

function drawCalendar() {
  const w = walk.data;
  if (!w) return;
  const canvas = $("cal-chart");
  const { ctx, width, height } = fitCanvas(canvas);
  const c = colors();
  ctx.clearRect(0, 0, width, height);
  const err = w.daily[walk.model];
  const n = w.days.length;
  const cols = Math.ceil(n / 7);
  const top = 16;
  const cw = (width - 4) / cols;
  const ch = (height - top - 4) / 7;
  const first = w.days[0];
  const dow0 = (ordToDate(first).getUTCDay() + 6) % 7;
  ctx.font = MONO(10);
  ctx.fillStyle = c.faint;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  for (let i = 0; i < n; i++) {
    const cell = i + dow0;
    const col = Math.floor(cell / 7);
    const row = cell % 7;
    const e = err[i];
    const t = e === null ? 0 : Math.min(1, e / CAL_MAX);
    ctx.fillStyle = e === null ? c.surface : blend(c.sheet, c.miss, t);
    ctx.fillRect(2 + col * cw, top + row * ch, cw - 1, ch - 1);
    const d = ordToDate(w.days[i]);
    if (d.getUTCDate() === 1) {
      ctx.fillStyle = c.faint;
      ctx.fillText(d.toLocaleDateString("en-GB", { month: "short", timeZone: "UTC" }), 2 + col * cw, 1);
    }
    if (w.days[i] === walk.day) {
      ctx.strokeStyle = c.ink;
      ctx.lineWidth = 2;
      ctx.strokeRect(2 + col * cw - 0.5, top + row * ch - 0.5, cw, ch);
    }
  }
  canvas.onclick = (ev) => {
    const r = canvas.getBoundingClientRect();
    const col = Math.floor((ev.clientX - r.left - 2) / cw);
    const row = Math.floor((ev.clientY - r.top - top) / ch);
    const i = col * 7 + row - dow0;
    if (row >= 0 && row < 7 && i >= 0 && i < n) {
      walk.day = w.days[i];
      drawCalendar();
      drawDay();
    }
  };
}

function drawDay() {
  const w = walk.data;
  if (!w || walk.day === null) return;
  const i = dayIndex(walk.day);
  const a = w.off[i];
  const b = w.off[i + 1];
  const f = w.f[walk.model];
  const sl = (arr) => arr.slice(a, b);
  const day = { mean: sl(f.mean), lo80: sl(f.lo80), hi80: sl(f.hi80), lo95: sl(f.lo95), hi95: sl(f.hi95), actual: sl(w.actual), fpl: sl(w.fpl) };
  const past = w.prev.slice(i * 72, i * 72 + 72);
  const s = drawForecastDay($("day-chart"), { day, past }, { showFpl: !walk.model.startsWith("fpl") });
  $("day-title").textContent = `${longDate(w.days[i])}${w.holiday[i] ? ` · ${w.holiday[i]}` : ""}`;
  const fplMape = day.fpl.reduce((acc, v, k) => acc + Math.abs(v - day.actual[k]) / day.actual[k], 0) / day.fpl.length;
  $("day-meta").textContent = `${walk.metrics.walk.short[walk.model]} off by ${pct(s.mape)}${Number.isFinite(day.lo80[0]) && day.lo80[0] !== null ? `, ${s.inside}/${s.n} inside 80%` : ""} · FPL off by ${pct(fplMape)}`;
}
redraws.push(drawCalendar, drawDay);

// ---------------------------------------------------------------- V. by hour, learning curve
function drawByHour() {
  const m = walk.metrics;
  if (!m) return;
  const bh = m.walk.by_hour;
  const keys = ["snaive24", "hw_mul168_da", "sarima", "dhr", "gbm", "fpl"].filter((k) => bh[k]);
  const all = keys.flatMap((k) => bh[k]);
  const f = frame($("hour-chart"), { x0: 0, x1: 23, y0: 0, y1: Math.ceil(Math.max(...all) * 1.45 * 2) / 2, pad: { r: 16 }, xticks: [0, 6, 12, 18], minorX: [...Array(24).keys()], yfmt: (v) => num(v, 1), xfmt: (v) => `${v}:00` });
  const { ctx, X, Y, c } = f;
  const style = { snaive24: [c.faint, [2, 3]], hw_mul168_da: [c.amber, []], sarima: [c.temp, []], dhr: [c.fc, []], gbm: [c.ink, []], fpl: [c.fpl, [6, 3]] };
  for (const k of keys) line(ctx, [...Array(24).keys()], bh[k], X, Y, style[k][0], 2, style[k][1]);
  ctx.font = MONO(11);
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const colW = (f.width - f.p.l - f.p.r) / 2;
  keys.forEach((k, i) => {
    ctx.fillStyle = style[k][0];
    ctx.fillText(m.walk.short[k], f.p.l + 8 + (i % 2) * colW, f.p.t + 10 + Math.floor(i / 2) * 14);
  });
}
function drawLearning() {
  const m = walk.metrics;
  if (!m || !m.learning) return;
  const L = m.learning;
  const xs = L.days;
  const f = frame($("learn-chart"), {
    x0: 0, x1: Math.max(...xs) * 1.05, y0: Math.floor(Math.min(...L.gbm, ...Object.values(L.ref)) * 10 - 1) / 10,
    y1: Math.ceil(Math.max(...L.gbm, ...Object.values(L.ref)) * 10 + 0.5) / 10, xticks: xs.filter((x) => x !== 182), yfmt: (v) => num(v, 2), pad: { r: 16 },
    xfmt: (v) => (v >= 365 ? `${(v / 365).toFixed(v % 365 ? 1 : 0)} yr` : `${Math.round(v / 30.4)} mo`),
  });
  const { ctx, X, Y, c } = f;
  const refStyle = { dhr: c.fc, hw_mul168_da: c.amber, sarima: c.temp };
  ctx.font = MONO(11);
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  const refs = Object.entries(L.ref).sort((a, b) => b[1] - a[1]);
  const ly0 = Y(refs[refs.length - 1][1]) + 6;
  refs.forEach(([k, v], i) => {
    ctx.strokeStyle = refStyle[k] || c.faint;
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(f.p.l, Y(v));
    ctx.lineTo(f.width - f.p.r, Y(v));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = refStyle[k] || c.faint;
    ctx.fillText(m.walk.short[k], f.width - f.p.r - 4, ly0 + i * 13);
  });
  line(ctx, xs, L.gbm, X, Y, c.ink, 2.2);
  ctx.fillStyle = c.ink;
  xs.forEach((x, i) => {
    ctx.beginPath();
    ctx.arc(X(x), Y(L.gbm[i]), 3.5, 0, Math.PI * 2);
    ctx.fill();
  });
}
redraws.push(drawByHour, drawLearning);

// ---------------------------------------------------------------- start
Promise.all([metricsP, walkP]).then(([m, w]) => {
  walk.metrics = m;
  walk.data = w;
  board(m);
  const sel = $("day-model");
  for (const k of MAIN) if (w.f[k]) sel.insertAdjacentHTML("beforeend", `<option value="${k}" ${k === walk.model ? "selected" : ""}>${m.walk.table[k].name}</option>`);
  sel.addEventListener("change", () => {
    walk.model = sel.value;
    drawCalendar();
    drawDay();
  });
  walk.day = w.days.includes(isoToOrd("2026-08-17")) ? isoToOrd("2026-08-17") : w.days[0];
  drawCoverage();
  drawCalendar();
  drawDay();
  drawByHour();
  drawLearning();
  if (m.text) {
    for (const [id, html] of Object.entries(m.text)) if ($(id)) $(id).innerHTML = html;
  }
}).catch((e) => {
  $("walk-intro").insertAdjacentHTML("beforeend", `<p class="bad">The precomputed results didn't load: ${e.message}</p>`);
});

ready.then((info) => {
  const testFirst = isoToOrd("2025-11-25");
  const testLast = isoToOrd("2026-11-24");
  wireDate("hero-date", hero.end, info.first + 14, info.last, (o) => { hero.end = o; loadHero(); });
  document.querySelectorAll("[data-jump]").forEach((b) => b.addEventListener("click", () => {
    hero.end = isoToOrd(b.dataset.jump) + 3;
    $("hero-date").value = ordToIso(hero.end);
    loadHero();
  }));
  wireDate("hw-date", hw.day, info.first + 60, testLast, (o) => { hw.day = o; loadHW(); });
  wireDate("sar-date", sar.day, info.first + 60, testLast, (o) => { sar.day = o; loadSAR(); });
  void testFirst;
  loadHero();
  loadCorr();
  loadAR(26);
  loadSAR();
  loadHW();
}, () => {});
