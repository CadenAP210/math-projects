import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, onThemeChange } from "../../shared/ui.js";

const own = [
  "sunplan/__init__.py", "sunplan/solarpos.py", "sunplan/irradiance.py", "sunplan/pv.py", "sunplan/tariff.py",
  "sunplan/dispatch.py", "sunplan/finance.py", "sunplan/planner.py", "sunplan/shading.py", "sunplan/outage.py",
  "sunplan/data.py", "web/__init__.py", "web/bridge.py",
  "data/web/metrics.json", "data/web/weather.bin", "data/web/load.bin",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files: own, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every chart you change below is recomputed in it.");
const ready = runtime.ready.then(() => runtime.call("warm")).then((w) => {
  const sel = $("b-year");
  for (const y of w.years) sel.add(new Option(String(y), String(y), false, y === 2018));
  return w;
});
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const SITE = { lat: 25.75, lon: -80.33 };
const D2R = Math.PI / 180;

const money = (v, d = 0) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" :
    (v < 0 && Math.abs(v) >= 0.5 * 10 ** -d ? "−$" : "$") + Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d });
const num = (v, d = 0) => (v === null || v === undefined ? "–" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }).replace("-", "−"));
const pct = (v, d = 0) => (v === null || v === undefined ? "–" : `${num(v * 100, d)}%`);
const clock = (min) => {
  if (min === null || min === undefined) return "–";
  const m = ((Math.round(min) % 1440) + 1440) % 1440;
  const h = Math.floor(m / 60), mm = m % 60;
  const ap = h < 12 ? "a.m." : "p.m.";
  return `${((h + 11) % 12) + 1}:${String(mm).padStart(2, "0")} ${ap}`;
};
const minsec = (m) => {
  const s = Math.round(Math.abs(m) * 60);
  return `${m < 0 ? "−" : "+"}${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
};

function colors() {
  return {
    ink: cssColor("--ink"), soft: cssColor("--ink-soft"), rule: cssColor("--rule"), panel: cssColor("--panel"),
    sun: cssColor("--sun"), sunFill: cssColor("--sun-fill"), bat: cssColor("--battery"), batFill: cssColor("--battery-fill"),
    peak: cssColor("--peak"), peakWash: cssColor("--peak-wash"), grid: cssColor("--grid"), good: cssColor("--good"),
    stucco: cssColor("--stucco"), deep: cssColor("--stucco-deep"),
  };
}
const FONT = (px, w = 400) => `${w} ${px}px Jost, system-ui, sans-serif`;

/** A plotting frame: maps data to pixels and draws light axes. */
function frame(ctx, w, h, pad, xr, yr, opt = {}) {
  const c = colors();
  const X = (x) => pad.l + ((x - xr[0]) / (xr[1] - xr[0])) * (w - pad.l - pad.r);
  const Y = (y) => h - pad.b - ((y - yr[0]) / (yr[1] - yr[0])) * (h - pad.t - pad.b);
  ctx.font = FONT(12);
  ctx.fillStyle = c.soft;
  ctx.strokeStyle = c.rule;
  ctx.lineWidth = 1;
  for (const t of opt.yticks || []) {
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(t) + 0.5);
    ctx.lineTo(w - pad.r, Y(t) + 0.5);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(opt.yfmt ? opt.yfmt(t) : String(t), pad.l - 6, Y(t));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const t of opt.xticks || []) {
    const lab = opt.xfmt ? opt.xfmt(t) : String(t);
    if (lab !== "") ctx.fillText(lab, X(t), h - pad.b + 6);
  }
  ctx.strokeStyle = c.ink;
  ctx.beginPath();
  ctx.moveTo(pad.l, h - pad.b + 0.5);
  ctx.lineTo(w - pad.r, h - pad.b + 0.5);
  ctx.stroke();
  if (opt.ylabel) {
    ctx.save();
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillStyle = c.soft;
    ctx.fillText(opt.ylabel, pad.l, pad.t - 6);
    ctx.restore();
  }
  return { X, Y };
}

function line(ctx, xs, ys, X, Y, color, width = 2, dash = []) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  let pen = false;
  xs.forEach((x, i) => {
    const y = ys[i];
    if (y === null || y === undefined || Number.isNaN(y)) { pen = false; return; }
    if (!pen) ctx.moveTo(X(x), Y(y));
    else ctx.lineTo(X(x), Y(y));
    pen = true;
  });
  ctx.stroke();
  ctx.setLineDash([]);
}

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
  return out;
}

const charts = [];
const redrawAll = () => charts.forEach((f) => f());
onThemeChange(redrawAll);
window.addEventListener("resize", debounce(redrawAll, 120));

function setPressed(group, value) {
  group.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === value)));
}

// =====================================================================================================
// Hero: the sun-path dome
// =====================================================================================================

const dome = { paths: null, mask: null, sun: null };

function drawDome() {
  const cv = $("dome");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h * 0.5;
  const R = Math.min(w / 2, h / 2) / 1.2 - 6; // room for the N/E/S/W labels just outside the horizon
  // Stereographic projection from the nadir: the horizon is the outer circle, the zenith the centre,
  // and circles of equal elevation are spaced as tan((90° − h)/2). North up, east to the right.
  const rad = (el) => (R * Math.tan(((90 - el) / 2) * D2R)) / Math.tan(45 * D2R);
  const P = (az, el) => [cx + rad(el) * Math.sin(az * D2R), cy - rad(el) * Math.cos(az * D2R)];

  // Sunburst rays every 15° of azimuth, heavier at the cardinal points.
  for (let a = 0; a < 360; a += 15) {
    const [x, y] = P(a, 0);
    ctx.strokeStyle = c.rule;
    ctx.lineWidth = a % 90 === 0 ? 1.6 : 0.8;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(x, y);
    ctx.stroke();
  }
  for (const el of [0, 15, 30, 45, 60, 75]) {
    ctx.strokeStyle = el === 0 ? c.ink : c.rule;
    ctx.lineWidth = el === 0 ? 2.5 : 0.8;
    ctx.beginPath();
    ctx.arc(cx, cy, rad(el), 0, 2 * Math.PI);
    ctx.stroke();
    if (el > 0) {
      ctx.fillStyle = c.soft;
      ctx.font = FONT(11);
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(`${el}°`, cx + 3, cy - rad(el) - 6);
    }
  }
  ctx.fillStyle = c.ink;
  ctx.font = FONT(14, 500);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  [["N", 0], ["E", 90], ["S", 180], ["W", 270]].forEach(([t, a]) => {
    const [x, y] = P(a, -9.5);
    ctx.fillText(t, x, y);
  });

  // What the shade scene blocks, seen from the middle of the array.
  if (dome.mask) {
    const { az, el } = dome.mask;
    ctx.beginPath();
    az.forEach((a, i) => {
      const [x, y] = P(a, el[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    for (let i = az.length - 1; i >= 0; i--) {
      const [x, y] = P(az[i], 0);
      ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = c.grid;
    ctx.globalAlpha = 0.28;
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  if (dome.paths) {
    // Analemmas: the sun at the same clock time (standard time) every few days of the year.
    for (const a of dome.paths.analemmas) {
      ctx.strokeStyle = c.soft;
      ctx.lineWidth = 1;
      ctx.beginPath();
      let pen = false;
      a.az.forEach((az, i) => {
        if (a.el[i] < 0) { pen = false; return; }
        const [x, y] = P(az, a.el[i]);
        if (!pen) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        pen = true;
      });
      ctx.stroke();
      // Label at the analemma's highest point.
      let k = 0;
      a.el.forEach((e, i) => { if (e > a.el[k]) k = i; });
      if (a.el[k] > 4) {
        const [x, y] = P(a.az[k], a.el[k]);
        ctx.fillStyle = c.soft;
        ctx.font = FONT(10.5);
        ctx.fillText(String(((a.hour + 11) % 12) + 1), x, y - 9);
      }
    }
    // Day paths on the 21st of each month, from June (highest, palest) to December.
    dome.paths.paths.forEach((p, i) => {
      const t = i / (dome.paths.paths.length - 1);
      ctx.strokeStyle = c.sun;
      ctx.globalAlpha = 0.45 + 0.55 * (1 - t);
      ctx.lineWidth = p.month === 6 || p.month === 12 ? 2.6 : 1.6;
      ctx.beginPath();
      p.az.forEach((az, j) => {
        const [x, y] = P(az, Math.max(p.el[j], 0));
        if (j === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.globalAlpha = 1;
    });
    // Label each solstice path where it climbs through 12° in the morning, just inside the horizon.
    const lab = (month, text) => {
      const p = dome.paths.paths.find((q) => q.month === month);
      const k = Math.max(0, p.el.findIndex((e) => e > 12));
      const [x, y] = P(p.az[k], p.el[k]);
      ctx.fillStyle = c.sun;
      ctx.font = FONT(12, 500);
      ctx.textAlign = "right";
      ctx.fillText(text, x - 8, y + (month === 6 ? -10 : 12));
      ctx.textAlign = "center";
    };
    lab(6, "21 June");
    lab(12, "21 December");
  }

  if (dome.sun && dome.sun.elevation > -0.8) {
    const [x, y] = P(dome.sun.azimuth, Math.max(dome.sun.elevation, 0));
    const g = ctx.createRadialGradient(x, y, 2, x, y, 26);
    g.addColorStop(0, c.sunFill);
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, 26, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = c.sun;
    ctx.strokeStyle = c.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, 9, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}
charts.push(drawDome);

function heroInputs() {
  const date = $("sun-date").value || "2026-11-27";
  const minute = +$("sun-time").value;
  return { date, minute };
}

let sunBusy = false, sunAgain = false;
async function updateSun() {
  if (sunBusy) { sunAgain = true; return; }
  sunBusy = true;
  const { date, minute } = heroInputs();
  $("sun-time-out").textContent = clock(minute);
  try {
    const s = await runtime.call("sun_at", { lat: SITE.lat, lon: SITE.lon, date, minute });
    dome.sun = s;
    drawDome();
    const tz = s.utc_offset === -4 ? "EDT" : "EST";
    $("r-el").textContent = s.elevation > -0.833 ? `${num(s.elevation, 1)}°` : `below the horizon (${num(s.elevation, 1)}°)`;
    $("r-az").textContent = `${num(s.azimuth, 1)}°`;
    $("r-solar").textContent = clock(s.solar_time);
    $("r-noon").textContent = `${clock(s.noon_local)} ${tz}`;
    $("r-eot").textContent = minsec(s.eot);
    $("r-dec").textContent = `${num(s.declination, 2)}°`;
    $("r-rise").textContent = `${clock(s.sunrise_local)} / ${clock(s.sunset_local)}`;
  } finally {
    sunBusy = false;
    if (sunAgain) { sunAgain = false; updateSun(); }
  }
}

$("sun-time").addEventListener("input", updateSun);
$("sun-date").addEventListener("input", updateSun);
document.querySelectorAll("[data-date]").forEach((b) =>
  b.addEventListener("click", () => {
    $("sun-date").value = b.dataset.date;
    if (b.dataset.min) $("sun-time").value = b.dataset.min;
    updateSun();
  }));

ready.then(async () => {
  dome.paths = await runtime.call("sunpath", { lat: SITE.lat, lon: SITE.lon, year: 2026 });
  drawDome();
  updateSun();
});

// =====================================================================================================
// Clock time and solar time
// =====================================================================================================

let clockData = null;
function drawClock() {
  if (!clockData) return;
  const cv = $("clock");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const days = clockData.noon.map((_, i) => i);
  const monthStarts = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
  const pad = { l: 70, r: 64, t: 26, b: 28 };
  const f = frame(ctx, w, h, pad, [0, 365], [12 * 60, 14 * 60], {
    yticks: [720, 750, 780, 810, 840], yfmt: (m) => clock(m).replace(" p.m.", "").replace(" a.m.", ""),
    xticks: monthStarts.map((d) => d + 15), xfmt: (d) => (w < 520 && monthStarts.indexOf(d - 15) % 2 ? "" : MONTHS[monthStarts.indexOf(d - 15)]),
    ylabel: "Solar noon on the clock",
  });
  // Daylight-saving span shaded.
  let a = clockData.offset.indexOf(-4), b = clockData.offset.lastIndexOf(-4);
  ctx.fillStyle = c.deep;
  ctx.fillRect(f.X(a), pad.t, f.X(b) - f.X(a), h - pad.t - pad.b);
  ctx.fillStyle = c.soft;
  ctx.font = FONT(12);
  ctx.textAlign = "center";
  ctx.fillText("daylight time", (f.X(a) + f.X(b)) / 2, pad.t + 4);
  // Noon, split at the jumps so the line doesn't draw the vertical step.
  const ys = clockData.noon.map((v, i) => (i > 0 && clockData.offset[i] !== clockData.offset[i - 1] ? null : v));
  line(ctx, days, ys, f.X, f.Y, c.sun, 3);
  // Equation of time on the right axis: −15 … +17 minutes.
  const Ye = (e) => h - pad.b - ((e + 16) / 34) * (h - pad.t - pad.b);
  line(ctx, days, clockData.eot, f.X, Ye, c.bat, 1.6, [5, 4]);
  ctx.fillStyle = c.bat;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const e of [-15, -10, -5, 0, 5, 10, 15]) ctx.fillText(`${e > 0 ? "+" : e < 0 ? "−" : ""}${Math.abs(e)}`, w - pad.r + 8, Ye(e));
  ctx.textBaseline = "bottom";
  ctx.textAlign = "right";
  ctx.fillText("Equation of time, min", w - 4, pad.t - 6);
}
charts.push(drawClock);

// =====================================================================================================
// Clear sky against real sky, and the years of sunshine
// =====================================================================================================

let M = null;

function drawSky() {
  if (!M) return;
  const s = M.clearsky.sample_days;
  const cv = $("sky");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const xs = s.bird.map((_, i) => i);
  const f = frame(ctx, w, h, { l: 52, r: 12, t: 26, b: 28 }, [0, 72], [0, 1100], {
    yticks: [0, 250, 500, 750, 1000], xticks: [12, 36, 60],
    xfmt: (i) => ["21 April", "22 April", "23 April"][Math.floor(i / 24)], ylabel: "W/m² on flat ground",
  });
  ctx.fillStyle = c.sunFill;
  ctx.globalAlpha = 0.45;
  ctx.beginPath();
  ctx.moveTo(f.X(0), f.Y(0));
  xs.forEach((x) => ctx.lineTo(f.X(x + 0.5), f.Y(s.power_all[x])));
  ctx.lineTo(f.X(72), f.Y(0));
  ctx.fill();
  ctx.globalAlpha = 1;
  line(ctx, xs.map((x) => x + 0.5), s.power_clear, f.X, f.Y, c.ink, 2);
  line(ctx, xs.map((x) => x + 0.5), s.bird, f.X, f.Y, c.sun, 2.2, [6, 4]);
}
charts.push(drawSky);

function drawYears() {
  if (!M) return;
  const cv = $("years");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const ys = M.clearsky.years, g = M.clearsky.ghi_by_year;
  const lo = 1650, hi = 1950;
  const f = frame(ctx, w, h, { l: 52, r: 12, t: 26, b: 28 }, [ys[0] - 0.6, ys[ys.length - 1] + 0.6], [lo, hi], {
    yticks: [1700, 1800, 1900], xticks: ys.filter((y) => y % 4 === 1), ylabel: "kWh/m² of sunlight a year",
  });
  const bw = Math.max(2, (f.X(1) - f.X(0)) * 0.66);
  ys.forEach((y, i) => {
    ctx.fillStyle = c.sun;
    ctx.fillRect(f.X(y) - bw / 2, f.Y(g[i]), bw, f.Y(lo) - f.Y(g[i]));
  });
}
charts.push(drawYears);

// =====================================================================================================
// Orientation
// =====================================================================================================

const orient = { tilt: 20, azimuth: 180, layer: "kwh" };

function drawOrient() {
  if (!M) return;
  const S = M.sweep;
  const grid = orient.layer === "rtr" ? S.rtr : orient.layer === "clear" ? S.clear : S.kwh;
  const cv = $("orient");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const T = S.tilts, A = S.azimuths;
  const pad = { l: 52, r: 16, t: 26, b: 40 };
  const f = frame(ctx, w, h, pad, [A[0] - 3.75, A[A.length - 1] + 3.75], [T[0] - 1, T[T.length - 1] + 1], {
    yticks: [0, 10, 20, 30, 40, 50, 60], yfmt: (t) => `${t}°`,
    xticks: [90, 135, 180, 225, 270], xfmt: (a) => ({ 90: "east", 135: "SE", 180: "south", 225: "SW", 270: "west" })[a],
    ylabel: "Tilt from flat",
  });
  const flat = grid.flat();
  const best = Math.max(...flat);
  const lo = Math.min(...flat);
  const sunRGB = c.sun, deep = c.deep;
  for (let i = 0; i < T.length; i++) {
    for (let j = 0; j < A.length; j++) {
      const v = (grid[i][j] - lo) / (best - lo);
      ctx.fillStyle = sunRGB;
      ctx.globalAlpha = 0.06 + 0.94 * v ** 2.2;
      ctx.fillRect(f.X(A[j] - 3.75), f.Y(T[i] + 1), f.X(A[j] + 3.75) - f.X(A[j] - 3.75) + 0.5, f.Y(T[i] - 1) - f.Y(T[i] + 1) + 0.5);
    }
  }
  ctx.globalAlpha = 1;
  // Contours at 95% and 90% of the best, drawn as cell outlines.
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = 1.2;
  for (const level of [0.95, 0.9]) {
    for (let i = 0; i < T.length; i++) {
      for (let j = 0; j < A.length; j++) {
        const inside = grid[i][j] >= level * best;
        if (!inside) continue;
        const edges = [[i + 1, j, "t"], [i - 1, j, "b"], [i, j - 1, "l"], [i, j + 1, "r"]];
        for (const [ii, jj, side] of edges) {
          const out = ii < 0 || jj < 0 || ii >= T.length || jj >= A.length || grid[ii][jj] < level * best;
          if (!out) continue;
          const x0 = f.X(A[j] - 3.75), x1 = f.X(A[j] + 3.75), y0 = f.Y(T[i] + 1), y1 = f.Y(T[i] - 1);
          ctx.setLineDash(level === 0.9 ? [3, 3] : []);
          ctx.beginPath();
          if (side === "t") { ctx.moveTo(x0, y0); ctx.lineTo(x1, y0); }
          if (side === "b") { ctx.moveTo(x0, y1); ctx.lineTo(x1, y1); }
          if (side === "l") { ctx.moveTo(x0, y0); ctx.lineTo(x0, y1); }
          if (side === "r") { ctx.moveTo(x1, y0); ctx.lineTo(x1, y1); }
          ctx.stroke();
        }
      }
    }
  }
  ctx.setLineDash([]);
  const bestKey = orient.layer === "rtr" ? S.best_rtr : orient.layer === "clear" ? S.best_clear : S.best_kwh;
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(f.X(bestKey.azimuth), f.Y(bestKey.tilt), 7, 0, 2 * Math.PI);
  ctx.stroke();
  // Chosen orientation.
  ctx.strokeStyle = c.bat;
  ctx.lineWidth = 2.5;
  const x = f.X(orient.azimuth), y = f.Y(orient.tilt);
  ctx.beginPath();
  ctx.moveTo(x - 11, y); ctx.lineTo(x + 11, y);
  ctx.moveTo(x, y - 11); ctx.lineTo(x, y + 11);
  ctx.stroke();
  orient.f = f;
  orient.pad = pad;
  const unit = orient.layer === "rtr" ? "dollars of on-peak-weighted value per m²" : "kWh/m² a year";
  $("orient-best").textContent =
    `Best: ${bestKey.tilt}° tilt facing ${num(bestKey.azimuth, 1)}° (${orient.layer === "rtr" ? money(bestKey.value, 0) : num(bestKey.value, 0)} ${unit}). ` +
    "Solid outline: within 5% of the best. Dashed: within 10%.";
}
charts.push(drawOrient);

$("orient").addEventListener("click", (e) => {
  if (!orient.f) return;
  const rect = $("orient").getBoundingClientRect();
  const px = e.clientX - rect.left, py = e.clientY - rect.top;
  const A = M.sweep.azimuths, T = M.sweep.tilts;
  const az = A.reduce((b, a) => (Math.abs(orient.f.X(a) - px) < Math.abs(orient.f.X(b) - px) ? a : b), A[0]);
  const tl = T.reduce((b, t) => (Math.abs(orient.f.Y(t) - py) < Math.abs(orient.f.Y(b) - py) ? t : b), T[0]);
  orient.tilt = tl;
  orient.azimuth = az;
  $("o-tilt").value = tl;
  $("o-az").value = az;
  drawOrient();
  runOrient();
});
$("orient-layer").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  orient.layer = b.dataset.v;
  setPressed($("orient-layer"), orient.layer);
  drawOrient();
});
for (const id of ["o-tilt", "o-az"]) {
  $(id).addEventListener("change", () => {
    orient.tilt = +$("o-tilt").value;
    orient.azimuth = +$("o-az").value;
    drawOrient();
    runOrient();
  });
}

let orientRes = null;
async function runOrient() {
  $("orient-out").classList.add("busy");
  orientRes = await runtime.call("orientation", { tilt: orient.tilt, azimuth: orient.azimuth, dc_kw: 8, year: 2018 });
  $("orient-out").classList.remove("busy");
  $("o-annual").textContent = `${num(orientRes.annual_kwh)} kWh`;
  $("o-yield").textContent = `${num(orientRes.specific_yield)} kWh per kW`;
  $("o-onpeak").textContent = pct(orientRes.on_peak_share);
  $("o-time").textContent = `${num(orientRes.seconds, 2)} s`;
  drawOrientMonths();
}

function drawOrientMonths() {
  if (!orientRes) return;
  const cv = $("orient-months");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const v = orientRes.monthly_kwh;
  const f = frame(ctx, w, h, { l: 44, r: 8, t: 24, b: 24 }, [0.4, 12.6], [0, 1400], {
    yticks: [0, 500, 1000], xticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], xfmt: (m) => MONTHS[m - 1][0],
    ylabel: "kWh a month, 8 kW array, 2018 weather",
  });
  v.forEach((k, i) => {
    ctx.fillStyle = c.sun;
    const bw = (f.X(2) - f.X(1)) * 0.62;
    ctx.fillRect(f.X(i + 1) - bw / 2, f.Y(k), bw, f.Y(0) - f.Y(k));
  });
}
charts.push(drawOrientMonths);

// =====================================================================================================
// Validation against two real roofs
// =====================================================================================================

function drawValidation(id, sid) {
  if (!M) return;
  const v = M.validation[sid];
  const cv = $(id);
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const keys = v.monthly.keys;
  const xs = keys.map((k) => +k.slice(0, 4) + (+k.slice(5, 7) - 0.5) / 12);
  const hi = Math.max(...v.monthly.measured, ...v.monthly.model) * 1.08;
  const y0 = Math.floor(xs[0]), y1 = Math.ceil(xs[xs.length - 1]);
  const f = frame(ctx, w, h, { l: 44, r: 10, t: 24, b: 26 }, [y0, y1], [0, hi], {
    yticks: niceTicks(0, hi, 4), xticks: Array.from({ length: y1 - y0 }, (_, i) => y0 + i + 0.5).filter((_, i) => w > 460 || i % 2 === 0),
    xfmt: (x) => String(Math.floor(x)), ylabel: "Average kWh a day, by month",
  });
  // Points rather than a joined line: months with missing data leave gaps.
  for (const [arr, col, r] of [[v.monthly.model, c.ink, 2.4], [v.monthly.measured, c.sun, 3]]) {
    ctx.fillStyle = col;
    arr.forEach((y, i) => {
      ctx.beginPath();
      ctx.arc(f.X(xs[i]), f.Y(y), r, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
}
charts.push(() => drawValidation("val-a", "10723"));
charts.push(() => drawValidation("val-b", "11242"));

// =====================================================================================================
// The battery, scheduled
// =====================================================================================================

const bat = { week: 1, tariff: "rtr1", data: null };

function batArgs() {
  return {
    year: +$("b-year").value, month: +$("b-month").value, dc_kw: +$("b-pv").value,
    battery_kwh: +$("b-size").value, power_kw: Math.max(5.0, (5.0 * +$("b-size").value) / 13.5),
    tariff: bat.tariff, wear: +$("b-wear").value / 100, grid_charging: $("b-gridcharge").checked,
  };
}

let batBusy = false, batAgain = false;
async function runBattery() {
  if (batBusy) { batAgain = true; return; }
  batBusy = true;
  $("battery-out").classList.add("busy");
  $("b-status").textContent = "Solving…";
  try {
    bat.data = await runtime.call("month_dispatch", batArgs());
    const d = bat.data;
    const b = d.bills;
    $("b-bill0").textContent = money(b.no_solar_rs1);
    $("b-bill1").textContent = money(b.solar_only);
    $("b-bill2").textContent = money(b.solar_battery);
    $("b-extra").textContent = money(b.solar_only - b.solar_battery);
    const lp = d.lp;
    $("b-status").textContent = lp.iterations
      ? `${num(lp.variables)} variables, ${num(lp.constraints)} constraints, ${lp.iterations} interior-point iterations, ${num(lp.seconds, 2)} s.`
      : "No battery, so nothing to schedule.";
    drawBattery();
    drawConvergence();
  } catch (err) {
    $("b-status").textContent = `The solver stopped: ${err.message}`;
  } finally {
    $("battery-out").classList.remove("busy");
    batBusy = false;
    if (batAgain) { batAgain = false; runBattery(); }
  }
}

function drawBattery() {
  const d = bat.data;
  if (!d) return;
  const cv = $("battery");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const n = d.pv.length;
  const weeks = Math.ceil(n / 168);
  bat.week = Math.min(bat.week, weeks);
  $("b-week").max = weeks;
  const i0 = (bat.week - 1) * 168, i1 = Math.min(n, i0 + 168);
  const idx = Array.from({ length: i1 - i0 }, (_, k) => i0 + k);
  const pad = { l: 46, r: 12, t: 24, b: 26 };
  const split = h * 0.6;
  const topH = split - 6;
  // Upper panel: energy flows.
  const hi = Math.max(4, ...idx.map((i) => Math.max(d.pv[i], d.load[i] + d.charge[i])));
  const lo = -Math.max(1, ...idx.map((i) => d.export[i]));
  const X = (k) => pad.l + ((k - i0) / (i1 - i0)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + ((hi - v) / (hi - lo)) * (topH - pad.t);
  // On-peak hours.
  ctx.fillStyle = c.peakWash;
  idx.forEach((i) => { if (d.on_peak[i]) ctx.fillRect(X(i), pad.t, X(i + 1) - X(i) + 0.5, h - pad.t - pad.b); });
  // Gridlines.
  ctx.font = FONT(12);
  ctx.strokeStyle = c.rule;
  ctx.fillStyle = c.soft;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const t of niceTicks(lo, hi, 4)) {
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(t) + 0.5);
    ctx.lineTo(w - pad.r, Y(t) + 0.5);
    ctx.stroke();
    ctx.fillText(num(t, 1), pad.l - 6, Y(t));
  }
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText("kWh in the hour (export below zero)", pad.l, pad.t - 6);
  // Solar as a filled area, export below zero.
  ctx.fillStyle = c.sunFill;
  ctx.globalAlpha = 0.75;
  ctx.beginPath();
  ctx.moveTo(X(i0), Y(0));
  idx.forEach((i) => { ctx.lineTo(X(i), Y(d.pv[i])); ctx.lineTo(X(i + 1), Y(d.pv[i])); });
  ctx.lineTo(X(i1), Y(0));
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.fillStyle = c.sun;
  idx.forEach((i) => { if (d.export[i] > 1e-3) ctx.fillRect(X(i), Y(0), X(i + 1) - X(i), Y(-d.export[i]) - Y(0)); });
  // Grid import as slate bars, discharge stacked on it in violet.
  idx.forEach((i) => {
    const x = X(i) + 1, bw = Math.max(1, X(i + 1) - X(i) - 2);
    ctx.fillStyle = c.grid;
    ctx.globalAlpha = 0.55;
    ctx.fillRect(x, Y(d.grid[i]), bw, Y(0) - Y(d.grid[i]));
    ctx.globalAlpha = 1;
    ctx.fillStyle = c.bat;
    ctx.fillRect(x, Y(d.grid[i] + d.discharge[i]), bw, Y(d.grid[i]) - Y(d.grid[i] + d.discharge[i]));
  });
  // House load (plus what goes into the battery) as a line.
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  idx.forEach((i, k) => {
    const v = d.load[i];
    if (k === 0) ctx.moveTo(X(i), Y(v));
    else ctx.lineTo(X(i), Y(v));
    ctx.lineTo(X(i + 1), Y(v));
  });
  ctx.stroke();
  // Lower panel: state of charge.
  const top2 = split + 18, bot2 = h - pad.b;
  const cap = Math.max(d.capacity, 1e-9);
  const Y2 = (v) => bot2 - (v / cap) * (bot2 - top2);
  ctx.fillStyle = c.soft;
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText(d.capacity > 0 ? `Battery charge, kWh of ${num(d.capacity, 1)}` : "No battery", pad.l, top2 - 2);
  ctx.strokeStyle = c.rule;
  ctx.beginPath();
  ctx.moveTo(pad.l, top2 + 0.5); ctx.lineTo(w - pad.r, top2 + 0.5);
  ctx.moveTo(pad.l, bot2 + 0.5); ctx.lineTo(w - pad.r, bot2 + 0.5);
  ctx.stroke();
  if (d.capacity > 0) {
    ctx.fillStyle = c.batFill;
    ctx.beginPath();
    ctx.moveTo(X(i0), Y2(0));
    idx.forEach((i) => ctx.lineTo(X(i + 1), Y2(d.soc[i])));
    ctx.lineTo(X(i1), Y2(0));
    ctx.fill();
    ctx.strokeStyle = c.bat;
    ctx.lineWidth = 2;
    ctx.beginPath();
    idx.forEach((i, k) => (k ? ctx.lineTo(X(i + 1), Y2(d.soc[i])) : ctx.moveTo(X(i + 1), Y2(d.soc[i]))));
    ctx.stroke();
  }
  // Day labels.
  const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  ctx.fillStyle = c.soft;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = i0; i < i1; i++) {
    const hr = (d.local_hour0 + i) % 24;
    if (hr === 12) {
      const dow = (d.dow0 + Math.floor((d.local_hour0 + i) / 24)) % 7;
      const day = 1 + Math.floor((d.local_hour0 + i) / 24);
      ctx.fillText(w > 560 ? `${days[dow]} ${day}` : days[dow][0], X(i), h - pad.b + 6);
    }
  }
}
charts.push(drawBattery);

function drawConvergence() {
  const d = bat.data;
  const cv = $("conv");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  if (!d || !d.lp.history.length) return;
  const hist = d.lp.history;
  const val = (v) => Math.log10(Math.max(v, 1e-14));
  const f = frame(ctx, w, h, { l: 44, r: 8, t: 22, b: 24 }, [0, hist.length - 1], [-12, 4], {
    yticks: [-12, -8, -4, 0, 4], yfmt: (t) => (t === 0 ? "1" : `10${t < 0 ? "⁻" : ""}${String(Math.abs(t)).replace(/./g, (ch) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+ch])}`),
    xticks: niceTicks(0, hist.length - 1, 4), ylabel: "Duality measure μ and primal residual, by iteration",
  });
  line(ctx, hist.map((r) => r[0]), hist.map((r) => val(r[1])), f.X, f.Y, c.bat, 2);
  line(ctx, hist.map((r) => r[0]), hist.map((r) => val(r[2])), f.X, f.Y, c.grid, 1.5, [4, 3]);
}
charts.push(drawConvergence);

for (const id of ["b-year", "b-month", "b-pv", "b-size", "b-gridcharge"]) $(id).addEventListener("change", runBattery);
$("b-wear").addEventListener("change", runBattery);
$("b-wear").addEventListener("input", () => ($("b-wear-out").textContent = `${$("b-wear").value}¢`));
$("b-week").addEventListener("input", () => { bat.week = +$("b-week").value; drawBattery(); });
$("b-tariff").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  bat.tariff = b.dataset.v;
  setPressed($("b-tariff"), bat.tariff);
  runBattery();
});

// =====================================================================================================
// The money
// =====================================================================================================

const moneyState = { tariff: "rs1" };
function fillMoney() {
  if (!M) return;
  const rows = Object.values(M.money).filter((r) => r.tariff === moneyState.tariff && !(r.dc_kw === 0 && r.battery_kwh === 0));
  rows.sort((a, b) => a.battery_kwh - b.battery_kwh || a.dc_kw - b.dc_kw);
  const best = rows.reduce((b, r) => (r.npv_q[1] > b.npv_q[1] ? r : b), rows[0]);
  const tb = $("money-table").querySelector("tbody");
  tb.innerHTML = "";
  for (const r of rows) {
    const tr = document.createElement("tr");
    if (r === best) tr.className = "pick";
    const pb = r.payback_q[1];
    tr.innerHTML = `<td>${r.dc_kw ? `${r.dc_kw} kW` : "none"}</td><td>${r.battery_kwh ? `${r.battery_kwh} kWh` : "none"}</td>
      <td>${money(r.savings_mean)}</td><td>${money(r.savings_min)} to ${money(r.savings_max)}</td>
      <td class="${r.npv_q[1] < 0 ? "neg" : "pos"}">${money(r.npv_q[1])}</td><td>${money(r.npv_q[0])} to ${money(r.npv_q[2])}</td>
      <td>${pb === null || pb > 25 ? "never" : `${num(pb, 1)} yr`}</td><td>${pct(r.p_positive)}</td>`;
    tb.appendChild(tr);
  }
  drawNPV(rows, best);
}

function drawNPV(rows, best) {
  const cv = $("npv");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const lo = Math.min(...rows.map((r) => r.npv_q[0]), -5000), hi = Math.max(...rows.map((r) => r.npv_q[2]), 5000);
  const pad = { l: 150, r: 16, t: 26, b: 28 };
  const rowH = (h - pad.t - pad.b) / rows.length;
  const X = (v) => pad.l + ((v - lo) / (hi - lo)) * (w - pad.l - pad.r);
  ctx.font = FONT(12);
  ctx.fillStyle = c.soft;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.strokeStyle = c.rule;
  ctx.lineWidth = 1;
  for (const t of niceTicks(lo, hi, 5)) {
    ctx.beginPath();
    ctx.moveTo(X(t) + 0.5, pad.t);
    ctx.lineTo(X(t) + 0.5, h - pad.b);
    ctx.stroke();
    ctx.fillText(t === 0 ? "$0" : `${t < 0 ? "−" : ""}$${num(Math.abs(t) / 1000)}k`, X(t), h - pad.b + 6);
  }
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(X(0) + 0.5, pad.t - 4);
  ctx.lineTo(X(0) + 0.5, h - pad.b);
  ctx.stroke();
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.textAlign = w < 560 ? "right" : "left";
  ctx.fillText(w < 560 ? "Net present value, 10th to 90th percentile" : "Net present value over 25 years: 10th to 90th percentile, median marked",
    w < 560 ? w - pad.r : pad.l, pad.t - 8);
  rows.forEach((r, i) => {
    const y = pad.t + (i + 0.5) * rowH;
    const col = r.battery_kwh > 0 ? c.bat : c.sun;
    ctx.strokeStyle = col;
    ctx.lineWidth = Math.min(10, rowH * 0.5);
    ctx.globalAlpha = r === best ? 1 : 0.7;
    ctx.beginPath();
    ctx.moveTo(X(r.npv_q[0]), y);
    ctx.lineTo(X(r.npv_q[2]), y);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = c.ink;
    ctx.fillRect(X(r.npv_q[1]) - 1.5, y - rowH * 0.36, 3, rowH * 0.72);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillStyle = c.ink;
    ctx.fillText(`${r.dc_kw ? `${r.dc_kw} kW` : "no panels"}${r.battery_kwh ? ` + ${r.battery_kwh} kWh` : ""}`, pad.l - 8, y);
  });
}
charts.push(fillMoney);

$("money-tariff").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  moneyState.tariff = b.dataset.v;
  setPressed($("money-tariff"), moneyState.tariff);
  fillMoney();
});

// =====================================================================================================
// Shade: a site plan you can rearrange
// =====================================================================================================

const scene = {
  array: { tilt: 20, azimuth: 180, rows: 2, cols: 10, eave_z: 3.5 },
  boxes: [{ cx: 9, cy: -12, width: 10, depth: 8, height: 7, rotation: 0 }],
  trees: [{ x: -8, y: -9, crown_z: 8, crown_r: 5, trunk_r: 0.4, k: 0.5 }, { x: -11, y: 1, crown_z: 14, crown_r: 2.5, trunk_r: 0.25, k: 0.8 }],
};
let selected = { kind: "tree", i: 0 };
let shadeRes = null;
const PLAN_HALF = 22; // metres from the array to the edge of the plan

function planXY(cv) {
  const { width: w, height: h } = cv.getBoundingClientRect();
  const s = Math.min(w, h) / (2 * PLAN_HALF);
  return { w, h, s, X: (x) => w / 2 + x * s, Y: (y) => h / 2 - y * s, inv: (px, py) => [(px - w / 2) / s, (h / 2 - py) / s] };
}

function drawPlan() {
  const cv = $("plan");
  const { ctx } = fitCanvas(cv);
  const { w, h, s, X, Y } = planXY(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = c.panel;
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = c.rule;
  ctx.lineWidth = 0.6;
  for (let m = -20; m <= 20; m += 5) {
    ctx.beginPath(); ctx.moveTo(X(m), 0); ctx.lineTo(X(m), h); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(0, Y(m)); ctx.lineTo(w, Y(m)); ctx.stroke();
  }
  // The house and its south roof face with the array.
  ctx.fillStyle = c.deep;
  ctx.strokeStyle = c.ink;
  ctx.lineWidth = 2;
  ctx.fillRect(X(-7), Y(9), 14 * s, 12 * s);
  ctx.strokeRect(X(-7), Y(9), 14 * s, 12 * s);
  const aw = scene.array.cols * 1.13, ad = scene.array.rows * 1.72 * Math.cos(scene.array.tilt * D2R);
  ctx.fillStyle = c.ink;
  ctx.globalAlpha = 0.85;
  ctx.fillRect(X(-aw / 2), Y(ad), aw * s, ad * s);
  ctx.globalAlpha = 1;
  ctx.strokeStyle = c.panel;
  ctx.lineWidth = 0.8;
  for (let k = 1; k < scene.array.cols; k++) {
    ctx.beginPath(); ctx.moveTo(X(-aw / 2 + k * 1.13), Y(ad)); ctx.lineTo(X(-aw / 2 + k * 1.13), Y(0)); ctx.stroke();
  }
  // Neighbouring buildings.
  scene.boxes.forEach((b, i) => {
    ctx.fillStyle = c.grid;
    ctx.globalAlpha = 0.55;
    ctx.fillRect(X(b.cx - b.width / 2), Y(b.cy + b.depth / 2), b.width * s, b.depth * s);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = selected.kind === "box" && selected.i === i ? c.bat : c.ink;
    ctx.lineWidth = selected.kind === "box" && selected.i === i ? 3 : 1.5;
    ctx.strokeRect(X(b.cx - b.width / 2), Y(b.cy + b.depth / 2), b.width * s, b.depth * s);
    ctx.fillStyle = c.ink;
    ctx.font = FONT(12, 500);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${num(b.height, 1)} m`, X(b.cx), Y(b.cy));
  });
  // Trees as crowns.
  scene.trees.forEach((t, i) => {
    ctx.fillStyle = c.good;
    ctx.globalAlpha = 0.35;
    ctx.beginPath();
    ctx.arc(X(t.x), Y(t.y), t.crown_r * s, 0, 2 * Math.PI);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = selected.kind === "tree" && selected.i === i ? c.bat : c.good;
    ctx.lineWidth = selected.kind === "tree" && selected.i === i ? 3 : 1.5;
    ctx.stroke();
    ctx.fillStyle = c.ink;
    ctx.font = FONT(12, 500);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${num(t.crown_z + t.crown_r, 0)} m`, X(t.x), Y(t.y));
  });
  ctx.fillStyle = c.ink;
  ctx.font = FONT(13, 500);
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText("N ↑", 10, 8);
  ctx.textAlign = "right";
  ctx.fillText("5 m grid", w - 10, 8);
}
charts.push(drawPlan);

function hitTest(x, y) {
  for (let i = scene.trees.length - 1; i >= 0; i--) {
    const t = scene.trees[i];
    if ((x - t.x) ** 2 + (y - t.y) ** 2 <= t.crown_r ** 2) return { kind: "tree", i };
  }
  for (let i = scene.boxes.length - 1; i >= 0; i--) {
    const b = scene.boxes[i];
    if (Math.abs(x - b.cx) <= b.width / 2 && Math.abs(y - b.cy) <= b.depth / 2) return { kind: "box", i };
  }
  return null;
}

function syncObjectControls() {
  const o = selected.kind === "tree" ? scene.trees[selected.i] : scene.boxes[selected.i];
  if (!o) return;
  $("obj-name").textContent = selected.kind === "tree" ? `Tree ${selected.i + 1}` : `Building ${selected.i + 1}`;
  const ht = selected.kind === "tree" ? o.crown_z + o.crown_r : o.height;
  $("obj-height").value = ht;
  $("obj-height-out").textContent = `${num(ht, 1)} m`;
}

let drag = null;
const plan = $("plan");
plan.addEventListener("pointerdown", (e) => {
  const rect = plan.getBoundingClientRect();
  const { inv } = planXY(plan);
  const [x, y] = inv(e.clientX - rect.left, e.clientY - rect.top);
  const hit = hitTest(x, y);
  if (!hit) return;
  selected = hit;
  syncObjectControls();
  const o = hit.kind === "tree" ? scene.trees[hit.i] : scene.boxes[hit.i];
  drag = { dx: x - (o.x ?? o.cx), dy: y - (o.y ?? o.cy) };
  plan.setPointerCapture(e.pointerId);
  plan.classList.add("dragging");
  drawPlan();
});
plan.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const rect = plan.getBoundingClientRect();
  const { inv } = planXY(plan);
  let [x, y] = inv(e.clientX - rect.left, e.clientY - rect.top);
  x = Math.max(-PLAN_HALF, Math.min(PLAN_HALF, x - drag.dx));
  y = Math.max(-PLAN_HALF, Math.min(PLAN_HALF, y - drag.dy));
  if (selected.kind === "tree") Object.assign(scene.trees[selected.i], { x, y });
  else Object.assign(scene.boxes[selected.i], { cx: x, cy: y });
  drawPlan();
});
const endDrag = () => {
  if (!drag) return;
  drag = null;
  plan.classList.remove("dragging");
  runShade();
};
plan.addEventListener("pointerup", endDrag);
plan.addEventListener("pointercancel", endDrag);
plan.addEventListener("keydown", (e) => {
  const step = e.shiftKey ? 2 : 0.5;
  const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
  if (e.key === "Tab" || (!d && e.key !== "n")) return;
  e.preventDefault();
  if (e.key === "n") {
    const all = [...scene.trees.map((_, i) => ({ kind: "tree", i })), ...scene.boxes.map((_, i) => ({ kind: "box", i }))];
    const k = all.findIndex((s) => s.kind === selected.kind && s.i === selected.i);
    selected = all[(k + 1) % all.length];
  } else if (selected.kind === "tree") {
    scene.trees[selected.i].x += d[0];
    scene.trees[selected.i].y += d[1];
  } else {
    scene.boxes[selected.i].cx += d[0];
    scene.boxes[selected.i].cy += d[1];
  }
  syncObjectControls();
  drawPlan();
  runShadeSoon();
});
$("obj-height").addEventListener("input", () => {
  const v = +$("obj-height").value;
  $("obj-height-out").textContent = `${num(v, 1)} m`;
  if (selected.kind === "tree") {
    const t = scene.trees[selected.i];
    t.crown_z = Math.max(t.crown_r + 0.5, v - t.crown_r);
  } else scene.boxes[selected.i].height = v;
  drawPlan();
});
$("obj-height").addEventListener("change", () => runShade());
$("add-tree").addEventListener("click", () => {
  scene.trees.push({ x: 0, y: -14, crown_z: 7, crown_r: 4, trunk_r: 0.3, k: 0.5 });
  selected = { kind: "tree", i: scene.trees.length - 1 };
  syncObjectControls();
  drawPlan();
  runShade();
});
$("remove-obj").addEventListener("click", () => {
  if (selected.kind === "tree") scene.trees.splice(selected.i, 1);
  else scene.boxes.splice(selected.i, 1);
  selected = scene.trees.length ? { kind: "tree", i: 0 } : { kind: "box", i: 0 };
  syncObjectControls();
  drawPlan();
  runShade();
});

let shadeBusy = false, shadeAgain = false;
async function runShade() {
  if (shadeBusy) { shadeAgain = true; return; }
  shadeBusy = true;
  $("shade-out").classList.add("busy");
  try {
    shadeRes = await runtime.call("shade", { scene, dc_kw: 8, year: 2018 });
    $("s-mlpe").textContent = pct(shadeRes.mlpe.loss, 1);
    $("s-string").textContent = pct(shadeRes.string.loss, 1);
    $("s-sky").textContent = pct(1 - shadeRes.sky_view, 1);
    $("s-kwh").textContent = `${num(shadeRes.mlpe.annual_kwh)} kWh`;
    $("s-time").textContent = `${num(shadeRes.seconds, 1)} s`;
    dome.mask = shadeRes.mask;
    drawDome();
    drawShadeMonths();
  } finally {
    $("shade-out").classList.remove("busy");
    shadeBusy = false;
    if (shadeAgain) { shadeAgain = false; runShade(); }
  }
}
const runShadeSoon = debounce(runShade, 500);

function drawShadeMonths() {
  if (!shadeRes) return;
  const cv = $("shade-months");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const a = shadeRes.mlpe.monthly_loss, b = shadeRes.string.monthly_loss;
  const hi = Math.max(0.1, ...b) * 1.1;
  const f = frame(ctx, w, h, { l: 44, r: 8, t: 24, b: 24 }, [0.4, 12.6], [0, hi], {
    yticks: niceTicks(0, hi, 4), yfmt: (t) => pct(t), xticks: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], xfmt: (m) => MONTHS[m - 1][0],
    ylabel: "Energy lost to shade, by month",
  });
  const bw = (f.X(2) - f.X(1)) * 0.36;
  a.forEach((v, i) => {
    ctx.fillStyle = c.sun;
    ctx.fillRect(f.X(i + 1) - bw, f.Y(v), bw, f.Y(0) - f.Y(v));
    ctx.fillStyle = c.grid;
    ctx.fillRect(f.X(i + 1), f.Y(b[i]), bw, f.Y(0) - f.Y(b[i]));
  });
}
charts.push(drawShadeMonths);

// =====================================================================================================
// When the grid goes down
// =====================================================================================================

function drawSurvival() {
  if (!M) return;
  const o = M.outage;
  const cv = $("survival");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const f = frame(ctx, w, h, { l: 48, r: 34, t: 26, b: 30 }, [0, 54], [0, 1], {
    yticks: [0, 0.25, 0.5, 0.75, 1], yfmt: (t) => pct(t), xticks: [0, 13.5, 27, 40, 54], xfmt: (x) => `${x} kWh`,
    ylabel: "Outages where every essential kWh was served",
  });
  const styles = { 3: [c.sun, []], 7: [c.bat, []], 14: [c.ink, [6, 4]] };
  for (const d of ["3", "7", "14"]) {
    const [col, dash] = styles[d];
    line(ctx, o.caps, o.curves[d].full, f.X, f.Y, col, 2.4, dash);
    o.caps.forEach((x, i) => {
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(f.X(x), f.Y(o.curves[d].full[i]), 3, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
}
charts.push(drawSurvival);

let outageRes = null;
async function runOutage() {
  $("outage-out").classList.add("busy");
  try {
    outageRes = await runtime.call("outage", {
      battery_kwh: +$("u-size").value, power_kw: Math.max(5, (5 * +$("u-size").value) / 13.5), dc_kw: +$("u-pv").value,
      days: +$("u-days").value, critical_scale: 1.0, ac_share: +$("u-ac").value / 100,
    });
    $("u-full").textContent = pct(outageRes.full);
    $("u-served").textContent = pct(outageRes.served, 1);
    $("u-worst").textContent = pct(outageRes.worst);
    $("u-n").textContent = num(outageRes.n);
    $("u-day").textContent = `${num(outageRes.per_day, 1)} kWh`;
    drawIrma();
  } finally {
    $("outage-out").classList.remove("busy");
  }
}
for (const id of ["u-size", "u-pv", "u-days", "u-ac"]) $(id).addEventListener("change", runOutage);
$("u-ac").addEventListener("input", () => ($("u-ac-out").textContent = `${$("u-ac").value}%`));

function drawIrma() {
  if (!outageRes) return;
  const d = outageRes.irma;
  const cv = $("irma");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const n = d.pv.length;
  const cap = Math.max(+$("u-size").value, 1);
  const hi = Math.max(cap, 2 * Math.max(...d.pv), 4) * 1.05;
  // Noon of each local day: the replay starts at the evening hour irma_local_hour0 on 10 September.
  const h0 = outageRes.irma_local_hour0;
  const noons = Array.from({ length: Math.ceil(n / 24) }, (_, k) => 24 * k + ((36 - h0) % 24)).filter((x) => x < n);
  const f = frame(ctx, w, h, { l: 44, r: 12, t: 26, b: 28 }, [0, n], [0, hi], {
    yticks: niceTicks(0, hi, 4), xticks: noons,
    xfmt: (x) => `${10 + Math.floor((x + h0) / 24)} Sep`, ylabel: "The week after Hurricane Irma, 2017, from the evening it passed",
  });
  const xs = d.pv.map((_, i) => i);
  // Solar per hour doubled so it reads against the battery's kWh.
  ctx.fillStyle = c.sunFill;
  ctx.globalAlpha = 0.7;
  ctx.beginPath();
  ctx.moveTo(f.X(0), f.Y(0));
  xs.forEach((i) => ctx.lineTo(f.X(i + 0.5), f.Y(d.pv[i] * 2)));
  ctx.lineTo(f.X(n), f.Y(0));
  ctx.fill();
  ctx.globalAlpha = 1;
  line(ctx, xs.map((x) => x + 1), d.soc, f.X, f.Y, c.bat, 2.4);
  ctx.fillStyle = c.peak;
  xs.forEach((i) => { if (d.unserved[i] > 1e-3) ctx.fillRect(f.X(i), f.Y(0) - 6, f.X(i + 1) - f.X(i) + 0.5, 6); });
}
charts.push(drawIrma);

// =====================================================================================================
// Fill in the numbers from the analysis, then start the live parts
// =====================================================================================================

function fillNumbers() {
  document.querySelectorAll("[data-m]").forEach((el) => {
    const path = el.dataset.m.split(".");
    let v = M;
    for (const p of path) v = v?.[isNaN(p) ? p : +p];
    const fmt = el.dataset.f || "num0";
    const k = fmt.match(/\d+$/)?.[0] ?? 0;
    if (v === undefined || v === null) return;
    if (fmt.startsWith("money")) el.textContent = money(v, +k);
    else if (fmt.startsWith("pct")) el.textContent = pct(v, +k);
    else if (fmt === "clock") el.textContent = clock(v);
    else if (fmt.startsWith("sci")) el.textContent = Number(v).toExponential(1).replace("e-", "×10⁻").replace(/\d+$/, (m) => m.replace(/./g, (ch) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+ch]));
    else el.textContent = num(v, +k);
  });
}

metricsP.then((m) => {
  M = m;
  fillNumbers();
  clockData = { noon: M.solarpos.noon_clock_min, eot: M.solarpos.eot_min, offset: null };
  // Offsets from the noon times: daylight time is the span where noon is after 1 p.m.
  clockData.offset = M.solarpos.noon_clock_min.map((v) => (v > 780 ? -4 : -5));
  drawClock();
  drawSky();
  drawYears();
  drawOrient();
  drawValidation("val-a", "10723");
  drawValidation("val-b", "11242");
  fillMoney();
  drawSurvival();
  drawPlan();
  syncObjectControls();
});

ready.then(() => {
  runOrient();
  runBattery();
  runShade();
  runOutage();
});
