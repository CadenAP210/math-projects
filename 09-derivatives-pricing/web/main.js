import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, onThemeChange } from "../../shared/ui.js";

const PRICER = ["__init__.py", "ad_greeks.py", "binomial.py", "black_scholes.py", "heston.py", "lsm.py", "market.py", "monte_carlo.py", "pde.py"];
const files = [
  ...PRICER.map((m) => ({ url: `../pricer/${m}`, path: `pricer/${m}` })),
  ...["__init__.py", "tensor.py"].map((m) => ({ url: `../../01-autodiff-engine/autodiff/${m}`, path: `autodiff/${m}` })),
  { url: "../data/spy_2026-11-18.csv", path: "data/spy_2026-11-18.csv" },
  { url: "../data/treasury_2026-11-18.csv", path: "data/treasury_2026-11-18.csv" },
  { url: "./__init__.py", path: "web/__init__.py" },
  { url: "./bridge.py", path: "web/bridge.py" },
];

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", packages: ["numpy", "scipy"], onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab, with NumPy, SciPy and the pricer loaded.");

const minus = (text) => String(text).replace(/-/g, "−");
const fixed = (x, d = 4) => (x === null || x === undefined || Number.isNaN(x) ? "—" : minus(x.toFixed(d)));
const pct = (x, d = 1) => `${fixed(x * 100, d)}%`;
const ms = (t) => (t < 1000 ? `${Math.max(1, Math.round(t))} ms` : `${(t / 1000).toFixed(1)} s`);
const count = (n) => n.toLocaleString("en-US");

/* ---------- inputs ---------- */

const form = $("controls");
function terms() {
  const data = new FormData(form);
  const num = (k) => Number(data.get(k));
  return { S: num("S"), K: num("K"), T: num("T"), r: num("r"), sigma: num("sigma"), q: num("q"), kind: data.get("kind"), style: data.get("style") };
}
function showOutputs() {
  for (const input of form.querySelectorAll("input[type=range]")) {
    const v = Number(input.value);
    const asPct = ["sigma", "r", "q"].includes(input.name);
    input.nextElementSibling.textContent = asPct ? `${+(v * 100).toFixed(1)}%` : input.name === "T" ? v.toFixed(2) : String(v);
  }
}

/* ---------- the fan of paths, drawn in JavaScript so it moves with the sliders ---------- */

function mulberry(seed) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry(9);
const normal = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
const STEPS = 100;
const SHOWN = 90;
const walks = Array.from({ length: SHOWN }, () => {
  const w = [0];
  for (let i = 0; i < STEPS; i++) w.push(w[i] + normal() / Math.sqrt(STEPS));
  return w; // a Brownian path on [0, 1]; scaled by sqrt(T) when drawn
});
const ends = Array.from({ length: 8000 }, normal);

function drawFan() {
  const { S, K, T, r, sigma, q, kind } = terms();
  const { ctx, width, height } = fitCanvas($("fan"));
  const ink = cssColor("--ink");
  const soft = cssColor("--ink-soft");
  const accent = cssColor(kind === "call" ? "--call" : "--put");
  ctx.clearRect(0, 0, width, height);
  const drift = (r - q - (sigma * sigma) / 2) * T;
  const at = (z) => S * Math.exp(drift + sigma * Math.sqrt(T) * z);
  const finals = ends.map(at).sort((a, b) => a - b);
  let lo = Math.min(finals[Math.floor(finals.length * 0.01)], S, K) * 0.95;
  let hi = Math.max(finals[Math.floor(finals.length * 0.99)], S, K) * 1.05;
  const left = 56;
  const histW = Math.min(150, width * 0.2);
  const right = width - histW - 14;
  const top = 22;
  const bottom = height - 30;
  const y = (s) => bottom - ((Math.log(s) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * (bottom - top);
  const x = (i) => left + (i / STEPS) * (right - left);
  const inMoney = (s) => (kind === "call" ? s > K : s < K);

  // Paths: out-of-the-money ones faint, in-the-money ones in the option's colour.
  ctx.lineWidth = 1;
  for (const pass of [false, true]) {
    for (const w of walks) {
      const path = w.map((z, i) => S * Math.exp(drift * (i / STEPS) + sigma * Math.sqrt(T) * z));
      if (inMoney(path[STEPS]) !== pass) continue;
      ctx.strokeStyle = pass ? accent : soft;
      ctx.globalAlpha = pass ? 0.55 : 0.22;
      ctx.beginPath();
      path.forEach((s, i) => (i ? ctx.lineTo(x(i), y(s)) : ctx.moveTo(x(i), y(s))));
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;

  // Where all 8,000 end: a sideways histogram on a log scale.
  const bins = 40;
  const counts = new Array(bins).fill(0);
  const edge = (b) => lo * Math.pow(hi / lo, b / bins);
  for (const s of finals) {
    const b = Math.floor((Math.log(s / lo) / Math.log(hi / lo)) * bins);
    if (b >= 0 && b < bins) counts[b]++;
  }
  const peak = Math.max(...counts);
  const hx = right + 10;
  for (let b = 0; b < bins; b++) {
    const mid = Math.sqrt(edge(b) * edge(b + 1));
    ctx.fillStyle = inMoney(mid) ? accent : soft;
    ctx.globalAlpha = inMoney(mid) ? 0.8 : 0.35;
    const y0 = y(edge(b + 1));
    ctx.fillRect(hx, y0 + 0.5, (counts[b] / peak) * (histW - 4), y(edge(b)) - y0 - 1);
  }
  ctx.globalAlpha = 1;

  // Strike, spot and axes.
  ctx.strokeStyle = ink;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(left, y(K));
  ctx.lineTo(width - 4, y(K));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = ink;
  ctx.font = `500 13px ${getComputedStyle(document.body).getPropertyValue("--sans") || "sans-serif"}`;
  ctx.textBaseline = "bottom";
  ctx.fillText(`strike ${K}`, left + 6, y(K) - 4);
  ctx.beginPath();
  ctx.arc(left, y(S), 4, 0, 2 * Math.PI);
  ctx.fill();
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(String(S), left - 9, y(S));
  ctx.fillStyle = soft;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText("today", left, bottom + 9);
  ctx.textAlign = "right";
  ctx.fillText(`expiry, ${T.toFixed(2)} years`, right, bottom + 9);
  ctx.textAlign = "left";
  ctx.fillText("final prices", hx, bottom + 9);
  const share = finals.filter(inMoney).length / finals.length;
  $("fan-caption").textContent = `90 of the simulated risk-neutral price paths, from today to expiry. The ${kind === "call" ? "green" : "plum"} ones finish in the money; the bars on the right show where 8,000 of them end. ${Math.round(share * 100)}% finish in the money.`;
}

/* ---------- three prices ---------- */

let priceToken = 0;
let lastPrice = null;

async function price() {
  const t = terms();
  const token = ++priceToken;
  $("methods").setAttribute("aria-busy", "true");
  try {
    const out = await runtime.call("price", { ...t, mc_draws: 200000, nodes: 100 });
    if (token !== priceToken) return;
    lastPrice = { terms: t, out };
    renderMethods(t, out);
    drawCurve();
  } catch (err) {
    if (token === priceToken) $("methods-note").textContent = `Pricing failed: ${err.message}`;
  } finally {
    if (token === priceToken) $("methods").removeAttribute("aria-busy");
  }
}

function row(name, sub, value, unc, time, timeSub = "") {
  return `<tr><td>${name}<span class="sub">${sub}</span></td><td>${fixed(value)}</td><td>${unc}</td><td>${time}<span class="sub">${timeSub}</span></td></tr>`;
}

function renderMethods(t, out) {
  const { pde, mc, closed } = out;
  const kindWord = t.kind === "call" ? "call" : "put";
  if (t.style === "european") {
    const z = (mc.price - closed.price) / mc.stderr;
    $("methods").innerHTML =
      row("Closed form", "Black–Scholes formula", closed.price, "exact", ms(closed.ms)) +
      row("Crank–Nicolson PDE", `${count(pde.nodes)} price nodes, Thomas algorithm`, pde.price, `off by ${formatNumber(Math.abs(pde.price - closed.price), 2)}`, ms(pde.ms)) +
      row("Monte Carlo", `${count(mc.draws)} draws, antithetic + control variate`, mc.price, `± ${fixed(mc.stderr)}`, ms(mc.ms), "one standard error");
    $("methods-note").textContent =
      `The simulation lands ${minus(z.toFixed(1))} standard errors from the formula; anything within about ±2 is the agreement you expect from chance. ` +
      `Delta ${fixed(closed.delta)}, gamma ${fixed(closed.gamma)}, from the formula.`;
  } else {
    const premium = pde.price - closed.european;
    $("methods").innerHTML =
      row("Binomial tree", "2,000-step Cox–Ross–Rubinstein, the reference", closed.price, "reference", ms(closed.ms)) +
      row("PDE, projected SOR", `${count(pde.nodes)} nodes, ${count(pde.sweeps)} relaxation sweeps`, pde.price, `off by ${formatNumber(Math.abs(pde.price - closed.price), 2)}`, ms(pde.ms)) +
      row("Longstaff–Schwartz", `${count(mc.draws)} paths, 40 exercise dates`, mc.price, `± ${fixed(mc.stderr)}`, ms(mc.ms), "one standard error");
    let text = `The right to exercise early is worth ${fixed(premium)} over the European ${kindWord} at ${fixed(closed.european)}. `;
    if (pde.boundary === null || premium < 1e-4) {
      text += `Here early exercise never pays, so the American and European prices are the same.`;
    } else {
      text += `Exercise as soon as the stock ${t.kind === "put" ? "falls below" : "rises above"} about ${fixed(pde.boundary, 1)} today. ` +
        `Longstaff–Schwartz tends to sit a little low: its exercise rule is learned by regression on 40 dates, and any rule short of the best one is worth less.`;
    }
    $("methods-note").textContent = text;
  }
}

function drawCurve() {
  if (!lastPrice) return;
  const { terms: t, out } = lastPrice;
  const { ctx, width, height } = fitCanvas($("curve"));
  const ink = cssColor("--ink");
  const soft = cssColor("--ink-soft");
  const rule = cssColor("--rule");
  const accent = cssColor(t.kind === "call" ? "--call" : "--put");
  ctx.clearRect(0, 0, width, height);
  const sMax = Math.max(t.S, t.K) * 1.8;
  const pts = out.curve.s.map((s, i) => [s, out.curve.v[i]]).filter(([s]) => s <= sMax);
  const pay = (s) => (t.kind === "call" ? Math.max(s - t.K, 0) : Math.max(t.K - s, 0));
  const vMax = Math.max(...pts.map(([s, v]) => Math.max(v, pay(s)))) * 1.08 || 1;
  const left = 48, right = width - 12, top = 14, bottom = height - 30;
  const x = (s) => left + (s / sMax) * (right - left);
  const y = (v) => bottom - (v / vMax) * (bottom - top);
  ctx.font = `400 12px ${getComputedStyle(document.body).getPropertyValue("--sans") || "sans-serif"}`;
  ctx.strokeStyle = rule;
  ctx.fillStyle = soft;
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const step = niceStep(vMax / 4);
  for (let v = 0; v <= vMax; v += step) {
    ctx.beginPath();
    ctx.moveTo(left, y(v));
    ctx.lineTo(right, y(v));
    ctx.stroke();
    ctx.fillText(minus(+v.toFixed(6)), left - 6, y(v));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const sStep = niceStep(sMax / 6);
  for (let s = 0; s <= sMax; s += sStep) ctx.fillText(String(+s.toFixed(6)), x(s), bottom + 8);
  // Payoff at expiry.
  ctx.strokeStyle = soft;
  ctx.beginPath();
  for (let i = 0; i <= 200; i++) {
    const s = (i / 200) * sMax;
    i ? ctx.lineTo(x(s), y(pay(s))) : ctx.moveTo(x(s), y(pay(s)));
  }
  ctx.stroke();
  // Value today.
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  pts.forEach(([s, v], i) => (i ? ctx.lineTo(x(s), y(v)) : ctx.moveTo(x(s), y(v))));
  ctx.stroke();
  // Early-exercise boundary.
  if (t.style === "american" && out.pde.boundary !== null) {
    ctx.strokeStyle = ink;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x(out.pde.boundary), top);
    ctx.lineTo(x(out.pde.boundary), bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = ink;
    ctx.textAlign = t.kind === "put" ? "right" : "left";
    ctx.fillText("exercise", x(out.pde.boundary) + (t.kind === "put" ? -6 : 6), top);
  }
  // Spot.
  ctx.fillStyle = ink;
  ctx.beginPath();
  ctx.arc(x(t.S), y(out.pde.price), 4.5, 0, 2 * Math.PI);
  ctx.fill();
  $("curve-caption").textContent =
    `Value today against the stock price, the whole PDE grid at once; the dot is today's price, ${fixed(out.pde.price)}. ` +
    `The thin line is the payoff at expiry${t.style === "american" ? ", which an American option never falls below" : ""}.`;
}

function niceStep(raw) {
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

/* ---------- Greeks ---------- */

const GREEK_NAMES = {
  delta: ["Delta", "per $1 of stock"],
  gamma: ["Gamma", "change in delta per $1"],
  vega: ["Vega", "per 1.00 of volatility"],
  theta: ["Theta", "per year that passes"],
  rho: ["Rho", "per 1.00 of interest rate"],
};
let greeksToken = 0;

async function greeks() {
  const t = terms();
  const token = ++greeksToken;
  $("greeks-run").disabled = true;
  try {
    const out = await runtime.call("greeks", { S: t.S, K: t.K, T: t.T, r: t.r, sigma: t.sigma, q: t.q, kind: t.kind, draws: 100000 });
    if (token !== greeksToken) return;
    const est = (e, d) => `${fixed(e.value, d)}<span class="sub">± ${fixed(e.stderr, d)}</span>`;
    $("greeks").innerHTML = ["delta", "gamma", "vega", "theta", "rho"]
      .map((name) => {
        const r = out.rows.find((x) => x.name === name);
        const d = name === "gamma" ? 5 : 4;
        const [label, unit] = GREEK_NAMES[name];
        const ad =
          name === "gamma"
            ? `<td class="zero">0, exactly<span class="sub">likelihood ratio: ${fixed(r.likelihood_ratio.value, 5)} ± ${fixed(r.likelihood_ratio.stderr, 5)}</span></td>`
            : `<td>${est(r.autodiff, d)}</td>`;
        return `<tr><td>${label}<span class="sub">${unit}</span></td><td>${fixed(r.closed, d)}</td>${ad}<td>${est(r.fd_common, d)}</td><td>${est(r.fd_fresh, d)}</td></tr>`;
      })
      .join("");
    const delta = out.rows.find((x) => x.name === "delta");
    const ratio = delta.fd_fresh.stderr / delta.autodiff.stderr;
    $("greeks-note").textContent =
      `${count(out.draws)} draws; autodiff took ${ms(out.ms_autodiff)} for every path's four derivatives in one backward pass. ` +
      `Fresh draws make the delta ${Math.round(ratio)}× noisier. Autodiff's gamma is exactly zero because each path's payoff is a straight line on either side of the strike: ` +
      `the second derivative lives only at the kink, which no sample ever lands on. Differentiating the probability density instead (the likelihood ratio) recovers it.`;
  } catch (err) {
    if (token === greeksToken) $("greeks-note").textContent = `Greeks failed: ${err.message}`;
  } finally {
    if (token === greeksToken) $("greeks-run").disabled = false;
  }
}

/* ---------- the SPY smile ---------- */

let chain = null;
let fit = null;
const smiles = new Map();

async function loadChain() {
  chain = await runtime.call("chain");
  const slider = $("expiry");
  slider.max = String(chain.expiries.length - 1);
  const year = chain.expiries.findIndex((e) => e.T > 0.5);
  slider.value = String(year >= 0 ? year : 0);
  slider.disabled = false;
  await calibrate();
}

async function calibrate() {
  $("calibrate").disabled = true;
  $("smile-note").textContent = "Fitting five parameters to every expiry at once…";
  try {
    fit = await runtime.call("calibrate", { per_expiry: 12 });
    smiles.clear();
    const p = fit.params;
    const vals = [pct(Math.sqrt(p.v0)), pct(Math.sqrt(p.theta)), fixed(p.kappa, 2), fixed(p.xi, 2), fixed(p.rho, 2), `${fixed(fit.rmse_vol * 100, 2)} vol pts`];
    $("params").querySelectorAll("dd").forEach((dd, i) => (dd.textContent = vals[i]));
    $("smile-note").textContent =
      `SPY at the close on ${new Date(chain.as_of).toLocaleDateString("en-US", { dateStyle: "long" })}, spot ${chain.spot}. ` +
      `${count(fit.quotes)} quotes across ${chain.expiries.length} expiries, fitted in ${ms(fit.ms)} by least squares on implied volatility. ` +
      `ρ = ${fixed(p.rho, 2)}: when SPY falls, volatility tends to rise, which is the skew. ` +
      `The Feller ratio 2κθ/ξ² is ${fixed(fit.feller, 2)}; below 1 the variance can touch zero, as is usual for equity fits.`;
    await showSmile();
  } catch (err) {
    $("smile-note").textContent = `Calibration failed: ${err.message}`;
  } finally {
    $("calibrate").disabled = false;
  }
}

async function showSmile() {
  if (!chain || !fit) return;
  const i = Number($("expiry").value);
  const e = chain.expiries[i];
  $("expiry-out").textContent = `${new Date(`${e.expiry}T12:00:00Z`).toLocaleDateString("en-US", { dateStyle: "medium", timeZone: "UTC" })}, ${Math.round(e.T * 365)} days`;
  if (!smiles.has(i)) {
    smiles.set(i, await runtime.call("smile", { T: e.T, r: e.r, q: e.q, kmin: Math.min(...e.strikes), kmax: Math.max(...e.strikes) }));
  }
  if (Number($("expiry").value) === i) drawSmile();
}

function drawSmile() {
  if (!chain || !fit) return;
  const i = Number($("expiry").value);
  const e = chain.expiries[i];
  const model = smiles.get(i);
  const { ctx, width, height } = fitCanvas($("smile"));
  const soft = cssColor("--ink-soft");
  const rule = cssColor("--rule");
  const market = cssColor("--market");
  const line = cssColor("--call");
  ctx.clearRect(0, 0, width, height);
  const ks = e.strikes.map((k) => Math.log(k / e.forward));
  const vols = e.vols.map((v) => v * 100);
  const mv = model ? model.vols.filter((v) => v !== null).map((v) => v * 100) : [];
  const vLo = Math.floor(Math.min(...vols, ...mv) - 1);
  const vHi = Math.ceil(Math.max(...vols, ...mv) + 1);
  const kLo = Math.min(...ks), kHi = Math.max(...ks);
  const left = 44, right = width - 12, top = 12, bottom = height - 30;
  const x = (k) => left + ((k - kLo) / (kHi - kLo)) * (right - left);
  const y = (v) => bottom - ((v - vLo) / (vHi - vLo)) * (bottom - top);
  ctx.font = `400 12px ${getComputedStyle(document.body).getPropertyValue("--sans") || "sans-serif"}`;
  ctx.lineWidth = 1;
  ctx.strokeStyle = rule;
  ctx.fillStyle = soft;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const vs = niceStep((vHi - vLo) / 5);
  for (let v = Math.ceil(vLo / vs) * vs; v <= vHi; v += vs) {
    ctx.beginPath();
    ctx.moveTo(left, y(v));
    ctx.lineTo(right, y(v));
    ctx.stroke();
    ctx.fillText(`${+v.toFixed(4)}%`, left - 6, y(v));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const kStep = niceStep((kHi - kLo) / 6);
  for (let k = Math.ceil(kLo / kStep) * kStep; k <= kHi; k += kStep) ctx.fillText(minus(+k.toFixed(4)), x(k), bottom + 8);
  ctx.strokeStyle = soft;
  ctx.beginPath();
  ctx.moveTo(x(0), top);
  ctx.lineTo(x(0), bottom);
  ctx.stroke();
  ctx.textAlign = "left";
  ctx.fillText("forward", x(0) + 5, top);
  // Market: bid-ask range as a bar, mid as a dot.
  ctx.strokeStyle = market;
  ctx.fillStyle = market;
  ctx.globalAlpha = 0.45;
  ks.forEach((k, j) => {
    const half = e.spreads[j] * 50;
    ctx.beginPath();
    ctx.moveTo(x(k), y(vols[j] - half));
    ctx.lineTo(x(k), y(vols[j] + half));
    ctx.stroke();
  });
  ctx.globalAlpha = 1;
  ks.forEach((k, j) => {
    ctx.beginPath();
    ctx.arc(x(k), y(vols[j]), 2.4, 0, 2 * Math.PI);
    ctx.fill();
  });
  // Heston.
  if (model) {
    ctx.strokeStyle = line;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    let started = false;
    model.strikes.forEach((k, j) => {
      const v = model.vols[j];
      if (v === null) return (started = false);
      const px = x(Math.log(k / e.forward));
      const py = y(v * 100);
      started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
      started = true;
    });
    ctx.stroke();
  }
  // Legend.
  ctx.font = `500 12px ${getComputedStyle(document.body).getPropertyValue("--sans") || "sans-serif"}`;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillStyle = market;
  ctx.fillText("market, mid and bid–ask", right, top + 8);
  ctx.fillStyle = line;
  ctx.fillText("Heston, calibrated", right, top + 26);
}

/* ---------- wiring ---------- */

const repriceSoon = debounce(() => {
  price();
  greeks();
}, 250);

form.addEventListener("input", () => {
  showOutputs();
  drawFan();
  repriceSoon();
});
$("greeks-run").addEventListener("click", greeks);
$("calibrate").addEventListener("click", calibrate);
$("expiry").addEventListener("input", showSmile);

const redraw = () => {
  drawFan();
  drawCurve();
  drawSmile();
};
window.addEventListener("resize", debounce(redraw, 100));
onThemeChange(redraw);

showOutputs();
drawFan();
runtime.ready.then(async () => {
  await price();
  await greeks();
  await loadChain();
}, () => {
  $("methods").innerHTML = `<tr><td colspan="4" class="waiting">Python isn't running, so nothing can be priced.</td></tr>`;
  $("greeks").innerHTML = `<tr><td colspan="5" class="waiting">Python isn't running.</td></tr>`;
});
