import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, hexToRgb, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = [
  ...["rl/__init__.py", "rl/mdp.py", "rl/dp.py", "rl/td.py", "rl/cartpole.py", "rl/nets.py", "rl/pg.py",
    "rl/offpolicy.py", "web/__init__.py", "web/bridge.py"].map((path) => ({ url: `../${path}`, path })),
  // The policy networks are differentiated by project 01's reverse-mode autodiff engine.
  ...["autodiff/__init__.py", "autodiff/tensor.py", "autodiff/nn.py", "autodiff/optim.py"].map((path) => ({
    url: `../../01-autodiff-engine/${path}`, path,
  })),
];

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every agent on this page learns or plans in it.");
let trainRuntime = null;
const trainer = () => (trainRuntime ??= new PyRuntime({ files, entry: "web.bridge" }));

const reduced = prefersReducedMotion();
const saved = fetch("../data/results.json").then((r) => r.json());
const metrics = fetch("../results/metrics.json").then((r) => r.json());
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻" };
const pow10 = (e) => `10${String(e).replace(/[-0-9]/g, (c) => SUP[c])}`;
const sci = (x, d = 2) => {
  if (!Number.isFinite(x)) return "—";
  if (x === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)));
  if (e >= -2 && e <= 3) return formatNumber(x, d + 1);
  return `${(x / 10 ** e).toFixed(d - 1)} × ${pow10(e)}`;
};
const tally = (el, rows) => {
  el.innerHTML = rows.map(([k, v, cls]) => `<div><dt>${k}</dt><dd${cls ? ` class="${cls}"` : ""}>${v}</dd></div>`).join("");
};
const minus = (s) => String(s).replace(/-/g, "−");
const theme = () => ({
  paper: cssColor("--paper"), sheet: cssColor("--sheet"), ink: cssColor("--ink"), soft: cssColor("--ink-soft"),
  faint: cssColor("--ink-faint"), rule: cssColor("--rule"), strong: cssColor("--rule-strong"), red: cssColor("--red"),
  redSoft: cssColor("--red-soft"), blue: cssColor("--blue"), blueSoft: cssColor("--blue-soft"), mark: cssColor("--mark"), wall: cssColor("--wall"),
});
let T = theme();
const rgba = (hex, a) => `rgba(${hexToRgb(hex).join(",")},${a})`;

function visibility(el) {
  const state = { on: false };
  new IntersectionObserver(([e]) => (state.on = e.isIntersecting), { rootMargin: "80px" }).observe(el);
  return state;
}

/* ---------------------------------------------------------------------------
 * A small chart: axes, grid, ticks. Log axes take log10 values and label them as powers of ten.
 * ------------------------------------------------------------------------- */

function niceTicks(lo, hi, n = 5) {
  const raw = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function axes(canvas, { x, y, xLog = false, yLog = false, xLabel = "", yLabel = "", xFormat, yFormat, yTicks, xTicks }) {
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  const narrow = w < 420;
  const P = { l: narrow ? 52 : 58, r: 14, t: 14, b: 40 };
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = T.sheet;
  ctx.fillRect(0, 0, w, h);
  const X = (v) => P.l + ((v - x[0]) / (x[1] - x[0])) * (w - P.l - P.r);
  const Y = (v) => h - P.b - ((v - y[0]) / (y[1] - y[0])) * (h - P.t - P.b);
  ctx.font = `500 ${narrow ? 10.5 : 11.5}px ${getComputedStyle(document.body).getPropertyValue("--display")}`;
  ctx.lineWidth = 1;
  const yt = yTicks ?? (yLog ? niceTicks(y[0], y[1], 5).filter(Number.isInteger) : niceTicks(y[0], y[1], 5));
  const xt = xTicks ?? (xLog ? niceTicks(x[0], x[1], 5).filter(Number.isInteger) : niceTicks(x[0], x[1], narrow ? 4 : 6));
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  for (const v of yt) {
    ctx.strokeStyle = T.rule;
    ctx.beginPath();
    ctx.moveTo(P.l, Y(v));
    ctx.lineTo(w - P.r, Y(v));
    ctx.stroke();
    ctx.fillStyle = T.faint;
    ctx.fillText(yFormat ? yFormat(v) : yLog ? pow10(v) : minus(v), P.l - 6, Y(v));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of xt) {
    ctx.strokeStyle = T.rule;
    ctx.beginPath();
    ctx.moveTo(X(v), P.t);
    ctx.lineTo(X(v), h - P.b);
    ctx.stroke();
    ctx.fillStyle = T.faint;
    ctx.fillText(xFormat ? xFormat(v) : xLog ? pow10(v) : minus(v), X(v), h - P.b + 6);
  }
  ctx.fillStyle = T.soft;
  ctx.textAlign = "right";
  ctx.fillText(xLabel, w - P.r, h - 16);
  ctx.save();
  ctx.translate(4, P.t);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
  ctx.save();
  ctx.beginPath();
  ctx.rect(P.l, P.t - 2, w - P.l - P.r, h - P.t - P.b + 4);
  ctx.clip();
  return { ctx, X, Y, w, h, P, done: () => ctx.restore() };
}

function line(ctx, xs, ys, X, Y, { color, width = 1.6, dash = [] } = {}) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  let pen = false;
  for (let i = 0; i < xs.length; i++) {
    if (ys[i] === null || !Number.isFinite(ys[i])) {
      pen = false;
      continue;
    }
    if (pen) ctx.lineTo(X(xs[i]), Y(ys[i]));
    else ctx.moveTo(X(xs[i]), Y(ys[i]));
    pen = true;
  }
  ctx.stroke();
  ctx.setLineDash([]);
}

function band(ctx, xs, lo, hi, X, Y, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  xs.forEach((x, i) => (i ? ctx.lineTo(X(x), Y(hi[i])) : ctx.moveTo(X(x), Y(hi[i]))));
  for (let i = xs.length - 1; i >= 0; i--) ctx.lineTo(X(xs[i]), Y(lo[i]));
  ctx.closePath();
  ctx.fill();
}

function label(ctx, text, x, y, color, align = "left") {
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.font = `600 12px ${getComputedStyle(document.body).getPropertyValue("--display")}`;
  ctx.fillText(text, x, y);
}

/* ---------------------------------------------------------------------------
 * The maze: value iteration, one sweep per frame, and a mouse that follows the greedy policy.
 * ------------------------------------------------------------------------- */

const HERO = [
  "S....#......",
  ".##..#..XX..",
  ".#...#......",
  ".#.###.##.#.",
  ".#.....#..#G",
  ".####.##..##",
  "......#.....",
  ".X.#....#..g",
];
const EXITS = { G: "+1", g: "+½", X: "−1" };
const MOVES = [[-1, 0], [0, 1], [1, 0], [0, -1]];

const maze = (() => {
  const canvas = $("maze");
  const seen = visibility(canvas);
  let grid = HERO.map((r) => [...r]);
  let sol = null;
  let k = 0;
  let playing = false;
  let lastTick = 0;
  let solving = 0;
  const mouse = { r: 0, c: 0, x: 0, y: 0, flash: null, trail: [] };
  let mouseTick = 0;

  const settings = () => ({
    layout: grid.map((r) => r.join("")), gamma: +$("gamma").value, slip: +$("slip").value,
    episodic: radio("process") === "episodic",
  });

  async function solve() {
    const id = ++solving;
    const res = await runtime.call("grid_solve", settings());
    if (id !== solving) return;
    sol = res;
    sol.index = new Map(sol.cells.map((cell, s) => [cell, s]));
    sol.vmax = Math.max(1e-9, ...sol.vstar.map(Math.abs));
    sol.last = sol.values.length - 1;
    k = 0;
    playing = !reduced;
    if (reduced) k = sol.last;
    draw();
    drawStrip();
    updateTally();
  }

  const frameValues = () => (k >= sol.last && sol.sweeps > sol.last ? sol.vstar : sol.values[Math.min(k, sol.last)]);
  const framePolicy = () => (k >= sol.last ? sol.policy.join("") : sol.policies[Math.min(k, sol.last)]);

  function geometry() {
    const { ctx, width, height } = fitCanvas(canvas);
    const H = grid.length;
    const W = grid[0].length;
    const cell = Math.min(width / W, height / H);
    const ox = (width - cell * W) / 2;
    const oy = (height - cell * H) / 2;
    return { ctx, width, height, H, W, cell, ox, oy };
  }

  function draw() {
    const g = geometry();
    const { ctx, width, height, H, W, cell, ox, oy } = g;
    ctx.fillStyle = T.sheet;
    ctx.fillRect(0, 0, width, height);
    const values = sol ? frameValues() : null;
    const policy = sol ? framePolicy() : null;
    const font = getComputedStyle(document.body).getPropertyValue("--display");
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const x = ox + c * cell;
        const y = oy + r * cell;
        const ch = grid[r][c];
        if (ch === "#") {
          ctx.fillStyle = T.wall;
          ctx.fillRect(x, y, cell + 0.5, cell + 0.5);
          ctx.save();
          ctx.beginPath();
          ctx.rect(x, y, cell, cell);
          ctx.clip();
          ctx.strokeStyle = rgba(T.paper, 0.16);
          ctx.lineWidth = 1;
          for (let d = -cell; d < cell; d += 6) {
            ctx.beginPath();
            ctx.moveTo(x + d, y + cell);
            ctx.lineTo(x + d + cell, y);
            ctx.stroke();
          }
          ctx.restore();
          continue;
        }
        const s = sol?.index.get(r * W + c);
        const v = values && s !== undefined ? values[s] : 0;
        let wash = 0;
        if (ch in EXITS) {
          ctx.fillStyle = ch === "X" ? T.redSoft : T.sheet;
          ctx.fillRect(x, y, cell, cell);
          ctx.strokeStyle = ch === "X" ? T.red : T.ink;
          ctx.lineWidth = 2;
          ctx.strokeRect(x + 3, y + 3, cell - 6, cell - 6);
          ctx.fillStyle = ch === "X" ? T.red : T.ink;
          ctx.font = `700 ${Math.round(cell * 0.34)}px ${font}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(EXITS[ch], x + cell / 2, y + cell / 2 + 1);
          continue;
        }
        if (!sol) {
          ctx.fillStyle = T.sheet;
        } else if (v > 0) {
          wash = Math.min(1, v / sol.vmax) ** 0.85 * 0.88;
          ctx.fillStyle = rgba(T.ink, wash);
        } else {
          ctx.fillStyle = rgba(T.red, Math.min(1, -v / sol.vmax) * 0.8);
        }
        ctx.fillRect(x, y, cell + 0.5, cell + 0.5);
        if (policy && s !== undefined && !(sol.terminal[s])) {
          const a = +policy[s];
          const [dr, dc] = MOVES[a];
          const cx = x + cell / 2;
          const cy = y + cell / 2;
          const L = cell * 0.24;
          ctx.strokeStyle = wash > 0.45 ? rgba(T.paper, 0.85) : rgba(T.ink, 0.55);
          ctx.lineWidth = Math.max(1.2, cell * 0.035);
          ctx.beginPath();
          ctx.moveTo(cx - dc * L, cy - dr * L);
          ctx.lineTo(cx + dc * L, cy + dr * L);
          ctx.lineTo(cx + dc * L - (dc * 0.5 + dr * 0.45) * L, cy + dr * L - (dr * 0.5 - dc * 0.45) * L);
          ctx.moveTo(cx + dc * L, cy + dr * L);
          ctx.lineTo(cx + dc * L - (dc * 0.5 - dr * 0.45) * L, cy + dr * L - (dr * 0.5 + dc * 0.45) * L);
          ctx.stroke();
        }
        if (ch === "S") {
          ctx.fillStyle = wash > 0.45 ? T.paper : T.ink;
          ctx.font = `700 ${Math.round(cell * 0.24)}px ${font}`;
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          ctx.fillText("S", x + 4, y + 3);
        }
      }
    }
    // Grid lines, drawn like a plan: hairlines between floor squares.
    ctx.strokeStyle = rgba(T.ink, 0.12);
    ctx.lineWidth = 1;
    for (let r = 0; r <= H; r++) {
      ctx.beginPath();
      ctx.moveTo(ox, oy + r * cell);
      ctx.lineTo(ox + W * cell, oy + r * cell);
      ctx.stroke();
    }
    for (let c = 0; c <= W; c++) {
      ctx.beginPath();
      ctx.moveTo(ox + c * cell, oy);
      ctx.lineTo(ox + c * cell, oy + H * cell);
      ctx.stroke();
    }
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(ox, oy, W * cell, H * cell);
    drawMouse(g);
  }

  function drawMouse({ ctx, cell, ox, oy }) {
    if (!sol) return;
    if (mouse.flash) {
      const age = (performance.now() - mouse.flash.t) / 600;
      if (age < 1) {
        ctx.strokeStyle = mouse.flash.bad ? T.red : T.mark;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(ox + (mouse.flash.c + 0.5) * cell, oy + (mouse.flash.r + 0.5) * cell, cell * (0.3 + age * 0.5), 0, 2 * Math.PI);
        ctx.stroke();
      }
    }
    const cx = ox + (mouse.x + 0.5) * cell;
    const cy = oy + (mouse.y + 0.5) * cell;
    const R = cell * 0.17;
    ctx.fillStyle = T.mark;
    ctx.strokeStyle = "#1d2b3a";
    ctx.lineWidth = 1.5;
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(cx + side * R * 0.75, cy - R * 0.85, R * 0.48, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }

  function moveMouse() {
    if (!sol) return;
    const H = grid.length;
    const W = grid[0].length;
    const s = sol.index.get(mouse.r * W + mouse.c);
    if (s === undefined) return resetMouse();
    let a = +framePolicy()[s];
    const slip = +$("slip").value;
    const u = Math.random();
    if (u < slip / 2) a = (a + 1) % 4;
    else if (u < slip) a = (a + 3) % 4;
    const nr = mouse.r + MOVES[a][0];
    const nc = mouse.c + MOVES[a][1];
    if (nr < 0 || nr >= H || nc < 0 || nc >= W || grid[nr][nc] === "#") return;
    mouse.r = nr;
    mouse.c = nc;
    const ch = grid[nr][nc];
    if (ch in EXITS) {
      mouse.flash = { r: nr, c: nc, t: performance.now(), bad: ch === "X" };
      setTimeout(resetMouse, 260);
    }
  }

  function resetMouse() {
    for (let r = 0; r < grid.length; r++) {
      const c = grid[r].indexOf("S");
      if (c >= 0) {
        mouse.r = mouse.y = r;
        mouse.c = mouse.x = c;
      }
    }
  }

  function updateTally() {
    if (!sol) return;
    const kk = Math.min(k, sol.sweeps);
    const err = sol.errors[kk];
    const ratio = kk > 0 && sol.errors[kk - 1] > 1e-11 ? err / sol.errors[kk - 1] : null;
    tally($("vi-tally"), [
      ["Sweep", `${kk}`],
      ["‖V − V*‖∞", sci(err)],
      ["Shrink this sweep", ratio === null ? "—" : formatNumber(ratio, 3), "red"],
      ["Policy iteration", `${sol.pi_iterations} solves`],
      ["Value iteration", `${sol.sweeps} sweeps`],
    ]);
  }

  function drawStrip() {
    if (!sol) return;
    const errs = sol.errors.map((e) => Math.log10(Math.max(e, 1e-13)));
    const n = errs.length - 1;
    const top = Math.ceil(Math.max(...errs) + 0.2);
    const { ctx, X, Y, done, P, w } = axes($("strip"), {
      x: [0, Math.max(n, 10)], y: [-12, Math.max(top, 0)], yLog: true, xLabel: "sweep",
      yTicks: niceTicks(-12, Math.max(top, 0), 4).filter(Number.isInteger),
    });
    const gamma = +$("gamma").value;
    const ks = errs.map((_, i) => i);
    line(ctx, ks, ks.map((i) => errs[0] + i * Math.log10(gamma)), X, Y, { color: T.faint, width: 1.2, dash: [5, 4] });
    line(ctx, ks, errs, X, Y, { color: T.ink, width: 1.8 });
    const kk = Math.min(k, n);
    ctx.fillStyle = T.red;
    ctx.beginPath();
    ctx.arc(X(kk), Y(errs[kk]), 4, 0, 2 * Math.PI);
    ctx.fill();
    done();
    label(ctx, `γᵏ, γ = ${gamma.toFixed(2)}`, w - P.r - 4, P.t + 10, T.faint, "right");
  }

  let wantStrip = 0;
  function loop(t) {
    if (seen.on && sol) {
      if (playing && t - lastTick > (k < 25 ? 120 : k < 70 ? 55 : 22)) {
        lastTick = t;
        k += 1;
        if (k >= sol.last) {
          k = sol.sweeps;
          playing = false;
        }
        updateTally();
        if (++wantStrip % 2 === 0 || !playing) drawStrip();
      }
      if (!reduced && t - mouseTick > 300) {
        mouseTick = t;
        moveMouse();
      }
      mouse.x += (mouse.c - mouse.x) * 0.3;
      mouse.y += (mouse.r - mouse.y) * 0.3;
      draw();
    }
    requestAnimationFrame(loop);
  }

  const resolve = debounce(solve, 120);
  canvas.addEventListener("click", (e) => {
    const { cell, ox, oy, H, W } = geometry();
    const rect = canvas.getBoundingClientRect();
    const c = Math.floor((e.clientX - rect.left - ox) / cell);
    const r = Math.floor((e.clientY - rect.top - oy) / cell);
    if (r < 0 || r >= H || c < 0 || c >= W || grid[r][c] === "S") return;
    const tool = radio("tool");
    if (grid[r][c] === tool) return;
    grid[r][c] = tool;
    if (mouse.r === r && mouse.c === c && tool === "#") resetMouse();
    draw();
    resolve();
  });
  for (const id of ["gamma", "slip"]) {
    $(id).addEventListener("input", () => {
      $(`${id}-out`).textContent = (+$(id).value).toFixed(2);
      resolve();
    });
  }
  document.querySelectorAll('input[name="process"]').forEach((el) => el.addEventListener("change", solve));
  $("vi-play").addEventListener("click", () => {
    k = 0;
    playing = !reduced;
    if (reduced) k = sol.sweeps;
    updateTally();
    drawStrip();
  });
  $("vi-reset").addEventListener("click", () => {
    grid = HERO.map((r) => [...r]);
    resetMouse();
    solve();
  });

  resetMouse();
  draw();
  solve();
  requestAnimationFrame(loop);
  return { redraw: () => { draw(); drawStrip(); }, settings };
})();

/* ---------------------------------------------------------------------------
 * The contraction, checked on random pairs.
 * ------------------------------------------------------------------------- */

const contraction = (() => {
  let data = null;
  let seed = 1;

  function draw() {
    if (!data) return;
    const bins = 50;
    const counts = new Array(bins).fill(0);
    for (const r of data.ratios) counts[Math.min(bins - 1, Math.floor(r * bins))] += 1;
    const top = Math.max(...counts) * 1.12;
    const { ctx, X, Y, done, P } = axes($("ratios"), {
      x: [0, 1], y: [0, top], xLabel: "‖TV − TU‖∞ / ‖V − U‖∞", yLabel: "pairs",
      xFormat: (v) => v.toFixed(1),
    });
    ctx.fillStyle = rgba(T.ink, 0.8);
    counts.forEach((n, i) => {
      if (!n) return;
      ctx.fillRect(X(i / bins) + 0.5, Y(n), X(1 / bins) - X(0) - 1, Y(0) - Y(n));
    });
    ctx.strokeStyle = T.red;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(X(data.gamma), P.t);
    ctx.lineTo(X(data.gamma), Y(0));
    ctx.stroke();
    done();
    label(ctx, `γ = ${data.gamma.toFixed(2)}`, X(data.gamma) - 6, P.t + 10, T.red, "right");
    $("ratio-caption").innerHTML =
      `${data.ratios.length.toLocaleString()} random pairs of value functions on this maze. The largest ratio is ` +
      `${data.max.toFixed(6)}; ${data.violations === 0 ? "none" : data.violations} went above γ. Pairs that differ by ` +
      `a constant sit exactly on the line, so the bound cannot be improved.`;
  }

  saved.then((d) => {
    if (data) return;
    data = { ratios: d.ratios, gamma: 0.9, max: Math.max(...d.ratios), violations: 0 };
    draw();
  });
  $("ratio-run").addEventListener("click", async () => {
    const b = $("ratio-run");
    b.disabled = true;
    try {
      data = await runtime.call("contraction", { ...maze.settings(), n: 2000, seed: seed++ });
      draw();
    } finally {
      b.disabled = false;
    }
  });
  return { redraw: draw };
})();

/* ---------------------------------------------------------------------------
 * The cliff: two live agents, and where 20 trained ones walk.
 * ------------------------------------------------------------------------- */

const cliff = (() => {
  const canvas = $("cliff");
  const seen = visibility(canvas);
  const W = 12;
  const H = 4;
  const methods = ["q-learning", "sarsa"];
  const names = { "q-learning": "Q-learning", sarsa: "SARSA", "expected-sarsa": "Expected SARSA" };
  const color = (m) => (m === "q-learning" ? T.red : m === "sarsa" ? T.blue : T.faint);
  let agents = null;
  let queue = null;
  let fetching = false;
  let paused = false;
  let generation = 0;
  let data = null;
  let started = false;

  function fresh() {
    agents = Object.fromEntries(methods.map((m) => [m, {
      pos: 36, trail: [], falls: [], returns: [], episodes: 0, greedy: null, fallsTotal: 0,
    }]));
    queue = Object.fromEntries(methods.map((m) => [m, []]));
  }

  async function start() {
    const gen = ++generation;
    started = false;
    fresh();
    await runtime.call("cliff_start", { seed: Math.floor(Math.random() * 1e6) });
    if (gen !== generation) return;
    started = true;
    pump(gen);
  }

  async function pump(gen) {
    if (fetching || !started || gen !== generation) return;
    fetching = true;
    try {
      const res = await runtime.call("cliff_steps", { n: 40 });
      if (gen !== generation) return;
      for (const m of methods) {
        const r = res[m];
        r.path.forEach((s, i) => queue[m].push({ s, fell: r.fell[i] >= 0 ? r.fell[i] : null }));
        queue[m].push({ meta: { returns: r.new_returns, greedy: r.greedy, episodes: r.episodes } });
      }
    } finally {
      fetching = false;
    }
  }

  function consume(perFrame) {
    for (const m of methods) {
      const a = agents[m];
      let n = 0;
      while (n < perFrame && queue[m].length) {
        const item = queue[m].shift();
        if (item.meta) {
          a.returns.push(...item.meta.returns);
          a.greedy = item.meta.greedy;
          a.episodes = item.meta.episodes;
          continue;
        }
        a.pos = item.s;
        a.trail.push(item.s);
        if (a.trail.length > 90) a.trail.shift();
        if (item.fell !== null) {
          a.falls.push({ cell: item.fell, t: performance.now() });
          a.fallsTotal += 1;
        }
        n++;
      }
      a.falls = a.falls.filter((f) => performance.now() - f.t < 900);
    }
  }

  function board(ctx, x0, y0, cell, method, mode) {
    const font = getComputedStyle(document.body).getPropertyValue("--display");
    const a = agents?.[method];
    ctx.fillStyle = T.sheet;
    ctx.fillRect(x0, y0, W * cell, H * cell);
    if (mode === "visits" && data) {
      const v = data.cliff[method].visits;
      const vm = Math.max(...v);
      v.forEach((n, s) => {
        if (!n) return;
        const r = Math.floor(s / W);
        const c = s % W;
        ctx.fillStyle = rgba(color(method), 0.12 + 0.75 * Math.sqrt(n / vm));
        ctx.fillRect(x0 + c * cell, y0 + r * cell, cell, cell);
      });
    }
    if (mode === "live" && a) {
      a.trail.forEach((s, i) => {
        const r = Math.floor(s / W);
        const c = s % W;
        ctx.fillStyle = rgba(color(method), 0.04 + 0.22 * (i / a.trail.length));
        ctx.fillRect(x0 + c * cell, y0 + r * cell, cell, cell);
      });
      if (a.greedy) {
        ctx.strokeStyle = rgba(T.ink, 0.35);
        ctx.lineWidth = 1.2;
        for (let s = 0; s < 36; s++) {
          if (a.greedy[s] < 0) continue;
          const [dr, dc] = MOVES[a.greedy[s]];
          const cx = x0 + (s % W + 0.5) * cell;
          const cy = y0 + (Math.floor(s / W) + 0.5) * cell;
          const L = cell * 0.18;
          ctx.beginPath();
          ctx.moveTo(cx - dc * L, cy - dr * L);
          ctx.lineTo(cx + dc * L, cy + dr * L);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(cx + dc * L, cy + dr * L, 1.6, 0, 2 * Math.PI);
          ctx.fillStyle = rgba(T.ink, 0.45);
          ctx.fill();
        }
      }
    }
    // The cliff.
    ctx.fillStyle = T.redSoft;
    ctx.fillRect(x0 + cell, y0 + 3 * cell, 10 * cell, cell);
    ctx.save();
    ctx.beginPath();
    ctx.rect(x0 + cell, y0 + 3 * cell, 10 * cell, cell);
    ctx.clip();
    ctx.strokeStyle = rgba(T.red, 0.35);
    ctx.lineWidth = 1;
    for (let d = 0; d < 11 * cell; d += 7) {
      ctx.beginPath();
      ctx.moveTo(x0 + cell + d, y0 + 4 * cell);
      ctx.lineTo(x0 + cell + d + cell, y0 + 3 * cell);
      ctx.stroke();
    }
    ctx.restore();
    ctx.fillStyle = T.red;
    ctx.font = `600 ${Math.max(10, Math.round(cell * 0.3))}px ${font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("the cliff, −100", x0 + 6 * cell, y0 + 3.5 * cell);
    if (mode === "visits" && data) {
      const f = data.cliff[method].falls;
      const fm = Math.max(1, ...f);
      f.forEach((n, s) => {
        if (!n || s < 24) return;
        const c = s % W;
        ctx.fillStyle = T.red;
        const hgt = (n / fm) * cell * 0.8;
        ctx.fillRect(x0 + (c + 0.3) * cell, y0 + 3 * cell, cell * 0.4, hgt);
      });
    }
    if (mode === "live" && a) {
      for (const f of a.falls) {
        const age = (performance.now() - f.t) / 900;
        const c = f.cell % W;
        ctx.strokeStyle = rgba(T.red, 1 - age);
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(x0 + (c + 0.5) * cell, y0 + 3.5 * cell, cell * (0.15 + 0.35 * age), 0, 2 * Math.PI);
        ctx.stroke();
      }
    }
    ctx.fillStyle = T.ink;
    ctx.font = `700 ${Math.round(cell * 0.34)}px ${font}`;
    ctx.fillText("S", x0 + 0.5 * cell, y0 + 3.5 * cell);
    ctx.fillText("G", x0 + 11.5 * cell, y0 + 3.5 * cell);
    ctx.strokeStyle = rgba(T.ink, 0.13);
    ctx.lineWidth = 1;
    for (let r = 1; r < H; r++) {
      ctx.beginPath();
      ctx.moveTo(x0, y0 + r * cell);
      ctx.lineTo(x0 + W * cell, y0 + r * cell);
      ctx.stroke();
    }
    for (let c = 1; c < W; c++) {
      ctx.beginPath();
      ctx.moveTo(x0 + c * cell, y0);
      ctx.lineTo(x0 + c * cell, y0 + H * cell);
      ctx.stroke();
    }
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 2;
    ctx.strokeRect(x0, y0, W * cell, H * cell);
    if (mode === "live" && a) {
      const r = Math.floor(a.pos / W);
      const c = a.pos % W;
      ctx.fillStyle = color(method);
      ctx.strokeStyle = T.sheet;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell, cell * 0.24, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
    ctx.fillStyle = color(method);
    ctx.font = `700 ${Math.max(12, Math.round(cell * 0.36))}px ${font}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    const extra = mode === "live" && a ? `   episode ${a.episodes}` : "   last 50 episodes, 20 seeds";
    ctx.fillText(names[method], x0, y0 - 6);
    const wName = ctx.measureText(names[method]).width;
    ctx.fillStyle = T.faint;
    ctx.font = `500 ${Math.max(11, Math.round(cell * 0.28))}px ${font}`;
    ctx.fillText(extra, x0 + wName, y0 - 6);
  }

  function draw() {
    // Height follows the width so both boards and their labels always fit.
    const cssWidth = canvas.getBoundingClientRect().width;
    const want = Math.min((cssWidth - 4) / W, 64);
    canvas.style.height = `${Math.round(30 + 2 * H * want + 40 + 8)}px`;
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.fillStyle = T.sheet;
    ctx.fillRect(0, 0, width, height);
    const cell = Math.min((width - 4) / W, (height - 78) / (2 * H));
    const x0 = (width - W * cell) / 2;
    const mode = radio("cliff-view");
    board(ctx, x0, 30, cell, "q-learning", mode);
    board(ctx, x0, 30 + H * cell + 40, cell, "sarsa", mode);
  }

  function drawCurve() {
    if (!data) return;
    const { ctx, X, Y, done, P, w } = axes($("cliff-curve"), {
      x: [0, 500], y: [-120, -5], xLabel: "episode", yLabel: "return per episode",
    });
    for (const m of ["expected-sarsa", "sarsa", "q-learning"]) {
      const b = data.cliff[m];
      const xs = b.mean.map((_, i) => i + 10);
      const clip = (arr) => arr.map((v) => Math.max(v, -125));
      band(ctx, xs, clip(b.lo), clip(b.hi), X, Y, rgba(color(m), 0.18));
      line(ctx, xs, clip(b.mean), X, Y, { color: color(m), width: m === "expected-sarsa" ? 1.3 : 1.8 });
    }
    if (agents) {
      for (const m of methods) {
        const R = agents[m].returns;
        ctx.fillStyle = color(m);
        for (let i = 9; i < Math.min(R.length, 500); i += 1) {
          let s = 0;
          for (let j = i - 9; j <= i; j++) s += R[j];
          const v = Math.max(s / 10, -125);
          ctx.beginPath();
          ctx.arc(X(i + 1), Y(v), 1.9, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
    done();
    const end = (m) => data.cliff[m].mean[data.cliff[m].mean.length - 1];
    label(ctx, "SARSA", w - P.r - 4, Y(end("sarsa")) + 13, T.blue, "right");
    label(ctx, "Expected SARSA", w - P.r - 4, Y(end("expected-sarsa")) - 12, T.faint, "right");
    label(ctx, "Q-learning", w - P.r - 4, Y(end("q-learning")) + 14, T.red, "right");
  }

  function updateTally() {
    if (!agents) return;
    const avg = (R) => (R.length ? R.slice(-20).reduce((a, b) => a + b, 0) / Math.min(20, R.length) : null);
    const q = agents["q-learning"];
    const s = agents.sarsa;
    tally($("cliff-tally"), [
      ["Q-learning, last 20", avg(q.returns) === null ? "—" : minus(avg(q.returns).toFixed(1)), "red"],
      ["SARSA, last 20", avg(s.returns) === null ? "—" : minus(avg(s.returns).toFixed(1)), "blue"],
      ["Falls, Q-learning", `${q.fallsTotal}`],
      ["Falls, SARSA", `${s.fallsTotal}`],
    ]);
  }

  let frames = 0;
  function loop() {
    if (seen.on && agents && radio("cliff-view") === "live") {
      if (!paused) {
        const done = methods.every((m) => agents[m].episodes >= 500);
        if (!done) {
          if (methods.some((m) => queue[m].length < 80)) pump(generation);
          consume(6);
        }
      }
      draw();
      if (++frames % 15 === 0) {
        drawCurve();
        updateTally();
      }
    }
    requestAnimationFrame(loop);
  }

  saved.then((d) => {
    data = d;
    $("pi-iters").textContent = d.cliff.pi_returns.length;
    draw();
    drawCurve();
  });
  document.querySelectorAll('input[name="cliff-view"]').forEach((el) => el.addEventListener("change", draw));
  $("cliff-pause").addEventListener("click", () => {
    paused = !paused;
    $("cliff-pause").textContent = paused ? "Resume" : "Pause";
  });
  $("cliff-restart").addEventListener("click", () => {
    paused = false;
    $("cliff-pause").textContent = "Pause";
    start();
  });
  fresh();
  runtime.ready.then(start);
  requestAnimationFrame(loop);
  return { redraw: () => { draw(); drawCurve(); } };
})();

/* ---------------------------------------------------------------------------
 * CartPole: playback at real time (50 steps a second), and live training in a second worker.
 * ------------------------------------------------------------------------- */

const cart = (() => {
  const canvas = $("cart");
  const seen = visibility(canvas);
  let queue = [];
  let fetching = false;
  let state = [0, 0, 0, 0];
  let action = 1;
  let info = { t: 0, falls: 0, best: 0 };
  let nudge = 0;
  let clock = 0;
  let generation = 0;
  let trainedWeights = null;
  const tips = [];
  let live = { episodes: [], running: false, method: null, steps: 0 };
  let ready = false;
  let data = null;
  let mets = null;

  async function setPolicy(kind) {
    const gen = ++generation;
    ready = false;
    queue = [];
    tips.length = 0;
    if (kind === "trained") await runtime.call("cart_start", { weights: trainedWeights, seed: Math.floor(Math.random() * 1e6) });
    else if (kind === "untrained") await runtime.call("cart_start", { weights: null, seed: Math.floor(Math.random() * 1e6) });
    else await runtime.call("cart_start", { weights: live.weights ?? null, seed: Math.floor(Math.random() * 1e6) });
    if (gen === generation) {
      info = { t: 0, falls: 0, best: 0 };
      ready = true;
    }
  }

  async function pump() {
    if (fetching || !ready) return;
    fetching = true;
    const gen = generation;
    try {
      const res = await runtime.call("cart_steps", { n: 25, nudge });
      nudge = 0;
      if (gen !== generation) return;
      res.states.forEach((s, i) => queue.push({ s, a: res.actions[i], reset: res.resets.includes(i) }));
      queue.push({ info: { t: res.t, falls: res.falls, best: res.best } });
    } finally {
      fetching = false;
    }
  }

  function draw() {
    const { ctx, width: w, height: h } = fitCanvas(canvas);
    const font = getComputedStyle(document.body).getPropertyValue("--display");
    ctx.fillStyle = T.sheet;
    ctx.fillRect(0, 0, w, h);
    const scale = (w - 40) / 5.6;
    const ground = h * 0.8;
    const X = (x) => w / 2 + x * scale;
    // Rail and its limits.
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(X(-2.7), ground);
    ctx.lineTo(X(2.7), ground);
    ctx.stroke();
    ctx.strokeStyle = rgba(T.ink, 0.25);
    ctx.lineWidth = 1;
    for (let x = -2.6; x <= 2.61; x += 0.2) {
      ctx.beginPath();
      ctx.moveTo(X(x), ground);
      ctx.lineTo(X(x) - 6, ground + 8);
      ctx.stroke();
    }
    for (const side of [-1, 1]) {
      ctx.strokeStyle = T.red;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(X(side * 2.4), ground - 16);
      ctx.lineTo(X(side * 2.4), ground + 10);
      ctx.stroke();
    }
    ctx.fillStyle = T.red;
    ctx.font = `500 11px ${font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("−2.4 m", X(-2.4), ground + 13);
    ctx.fillText("2.4 m", X(2.4), ground + 13);

    const [x, , theta] = state;
    const cw = 0.5 * scale;
    const ch = 0.26 * scale;
    const wheel = 0.06 * scale;
    const top = ground - 2 * wheel - ch;
    const px = X(x);
    const py = top + 2;
    // ±12° failure wedge.
    const L = 1.0 * scale;
    ctx.strokeStyle = rgba(T.red, 0.3);
    ctx.setLineDash([4, 4]);
    for (const side of [-1, 1]) {
      const a = (side * 12 * Math.PI) / 180;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + Math.sin(a) * L * 1.05, py - Math.cos(a) * L * 1.05);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    // Tip trace.
    ctx.strokeStyle = rgba(T.blue, 0.5);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    tips.forEach(([tx, c], i) => (i ? ctx.lineTo(X(tx), py - c * L) : ctx.moveTo(X(tx), py - c * L)));
    ctx.stroke();
    // Cart.
    ctx.fillStyle = T.ink;
    ctx.fillRect(px - cw / 2, top, cw, ch);
    ctx.fillStyle = T.sheet;
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(px + side * cw * 0.3, ground - wheel, wheel, 0, 2 * Math.PI);
      ctx.fillStyle = T.ink;
      ctx.fill();
    }
    // Push arrow on the side the force acts from.
    const dir = action === 1 ? 1 : -1;
    const ax = px - dir * (cw / 2 + 6);
    const ay = top + ch / 2;
    ctx.strokeStyle = T.mark;
    ctx.fillStyle = T.mark;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(ax - dir * 22, ay);
    ctx.lineTo(ax - dir * 6, ay);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(ax - dir * 8, ay - 6);
    ctx.lineTo(ax - dir * 8, ay + 6);
    ctx.closePath();
    ctx.fill();
    // Pole.
    const tx = px + Math.sin(theta) * L;
    const ty = py - Math.cos(theta) * L;
    const fallen = Math.abs(theta) > (12 * Math.PI) / 180;
    ctx.strokeStyle = fallen ? T.red : T.blue;
    ctx.lineWidth = Math.max(5, 0.05 * scale);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(tx, ty);
    ctx.stroke();
    ctx.lineCap = "butt";
    ctx.fillStyle = T.sheet;
    ctx.beginPath();
    ctx.arc(px, py, 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = T.faint;
    ctx.font = `500 12px ${font}`;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(`θ = ${minus(((theta * 180) / Math.PI).toFixed(1))}°   x = ${minus(x.toFixed(2))} m`, 12, 10);
  }

  function updateTally() {
    const kind = radio("policy");
    tally($("cart-tally"), [
      ["Balanced for", `${(info.t * 0.02).toFixed(1)} s`],
      ["Longest", `${(info.best * 0.02).toFixed(1)} s`, "blue"],
      ["Falls", `${info.falls}`, info.falls ? "red" : ""],
      ["Policy", kind === "trained" ? "PPO, 200k steps" : kind === "untrained" ? "random weights" : "training"],
    ]);
  }

  function drawCurve() {
    if (!data) return;
    const c = data.cartpole;
    const { ctx, X, Y, done, P, w } = axes($("cart-curve"), {
      x: [0, 200000], y: [0, 520], xLabel: "environment steps", yLabel: "episode return",
      xFormat: (v) => (v ? `${v / 1000}k` : "0"),
    });
    const styles = { reinforce: [T.blue, []], ppo: [T.red, []], "ppo-bug": [T.faint, [6, 4]] };
    for (const name of ["ppo-bug", "reinforce", "ppo"]) {
      const [col, dash] = styles[name];
      band(ctx, c.grid, c[name].lo, c[name].hi, X, Y, rgba(col, 0.16));
      line(ctx, c.grid, c[name].mean, X, Y, { color: col, width: 1.8, dash });
    }
    if (live.episodes.length) {
      const xs = [];
      const ys = [];
      const R = live.episodes;
      for (let i = 0; i < R.length; i++) {
        let s = 0;
        const lo = Math.max(0, i - 9);
        for (let j = lo; j <= i; j++) s += R[j][1];
        xs.push(R[i][0]);
        ys.push(s / (i - lo + 1));
      }
      line(ctx, xs, ys, X, Y, { color: T.ink, width: 2.2 });
    }
    done();
    const at = (name, i) => c[name].mean[i];
    const i1 = Math.floor(c.grid.length * 0.18);
    label(ctx, "PPO", X(c.grid[i1]) + 4, Y(at("ppo", i1)) - 14, T.red);
    label(ctx, "REINFORCE", X(c.grid[i1 + 6]), Y(at("reinforce", i1 + 6)) + 16, T.blue);
    const i2 = c.grid.length - 8;
    label(ctx, "PPO, bootstrapping through falls", X(c.grid[i2]), Y(at("ppo-bug", i2)) + 16, T.faint, "right");
    if (live.episodes.length) label(ctx, live.running ? "training here…" : "trained here", w - P.r - 4, P.t + 12, T.ink, "right");
  }

  async function train() {
    const b = $("train");
    b.disabled = true;
    const method = radio("method");
    live = { episodes: [], running: true, method, steps: 0, weights: null };
    $("train-note").textContent = "Loading a second copy of Python for the trainer…";
    const tr = trainer();
    await tr.call("train_start", { method, seed: Math.floor(Math.random() * 1e6), total_steps: 120000 });
    const liveChip = document.querySelector('input[name="policy"][value="live"]');
    liveChip.disabled = false;
    liveChip.checked = true;
    await setPolicy("live");
    let lastPush = 0;
    while (true) {
      const res = await tr.call("train_step", { budget_ms: 300, with_weights: true });
      live.episodes.push(...res.episodes);
      if (res.steps) live.steps = res.steps;
      live.weights = res.weights;
      const recent = live.episodes.slice(-10);
      const avg = recent.length ? recent.reduce((a, e) => a + e[1], 0) / recent.length : 0;
      $("train-note").textContent =
        `${method === "ppo" ? "PPO" : "REINFORCE"}: ${live.steps.toLocaleString()} of 120,000 steps, ` +
        `${live.episodes.length} episodes, recent return ${avg.toFixed(0)}. ${res.seconds.toFixed(0)} s so far.`;
      if (radio("policy") === "live" && res.weights && performance.now() - lastPush > 1000) {
        lastPush = performance.now();
        runtime.call("cart_set_weights", { weights: res.weights });
      }
      drawCurve();
      if (res.done) break;
    }
    live.running = false;
    if (radio("policy") === "live" && live.weights) runtime.call("cart_set_weights", { weights: live.weights });
    const recent = live.episodes.slice(-10);
    const avg = recent.reduce((a, e) => a + e[1], 0) / Math.max(1, recent.length);
    $("train-note").textContent =
      `Done: ${method === "ppo" ? "PPO" : "REINFORCE"} trained for 120,000 steps in this tab. Its last 10 episodes ` +
      `averaged ${avg.toFixed(0)}. The cart is now driven by that policy; train again for a different seed.`;
    drawCurve();
    b.disabled = false;
  }

  function loop(t) {
    if (seen.on) {
      if (!clock) clock = t;
      let budget = Math.min(200, t - clock);
      while (budget >= 20 && queue.length) {
        const item = queue.shift();
        if (item.info) {
          info = item.info;
          updateTally();
          continue;
        }
        state = item.s;
        action = item.a;
        if (item.reset) tips.length = 0;
        tips.push([state[0] + Math.sin(state[2]), Math.cos(state[2])]);
        if (tips.length > 60) tips.shift();
        budget -= 20;
        clock += 20;
      }
      if (!queue.length) clock = t;
      if (queue.length < 30) pump();
      draw();
    } else {
      clock = 0;
    }
    requestAnimationFrame(loop);
  }

  document.querySelectorAll('input[name="policy"]').forEach((el) =>
    el.addEventListener("change", () => setPolicy(radio("policy")).then(updateTally)));
  $("nudge").addEventListener("click", () => (nudge = (Math.random() < 0.5 ? -1 : 1) * 0.8));
  $("train").addEventListener("click", train);

  Promise.all([saved, metrics, runtime.ready]).then(async ([d, m]) => {
    data = d;
    mets = m;
    trainedWeights = d.cartpole.policy;
    const bug = m.cartpole["ppo-bug"];
    $("bug-solved").textContent =
      `none of its 20 seeds ends up solved, and its final policies balance for ${bug.final_greedy_return_mean.toFixed(0)} ` +
      `steps on average, against ${m.cartpole.ppo.final_greedy_return_mean.toFixed(0)} for correct PPO`;
    await setPolicy("trained");
    drawCurve();
    updateTally();
  });
  requestAnimationFrame(loop);
  return { redraw: () => { draw(); drawCurve(); } };
})();

/* ---------------------------------------------------------------------------
 * Baird's counterexample, and the eigenvalue that decides it.
 * ------------------------------------------------------------------------- */

const bairdView = (() => {
  let data = null;
  let result = null;
  let running = 0;

  function diagram() {
    const { ctx, width: w, height: h } = fitCanvas($("baird-diagram"));
    const font = getComputedStyle(document.body).getPropertyValue("--display");
    ctx.fillStyle = T.sheet;
    ctx.fillRect(0, 0, w, h);
    const r = Math.min(w / 16, 20);
    const top = h * 0.24;
    const bx = w / 2;
    const by = h * 0.74;
    const xs = [...Array(6)].map((_, i) => w * (0.1 + (0.8 * i) / 5));
    // Dashed behaviour arrows from the bottom state up to each top state.
    ctx.strokeStyle = rgba(T.ink, 0.35);
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    for (const x of xs) {
      ctx.beginPath();
      ctx.moveTo(bx, by - r);
      ctx.quadraticCurveTo((bx + x) / 2 + (x < bx ? -20 : 20), (by + top) / 2, x, top + r);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    // Solid target arrows down to state 7.
    ctx.strokeStyle = T.red;
    ctx.lineWidth = 1.6;
    for (const x of xs) {
      const dx = bx - x;
      const dy = by - top;
      const d = Math.hypot(dx, dy);
      const ex = bx - (dx / d) * r;
      const ey = by - (dy / d) * r;
      ctx.beginPath();
      ctx.moveTo(x + (dx / d) * r, top + (dy / d) * r);
      ctx.lineTo(ex, ey);
      ctx.stroke();
      const ang = Math.atan2(dy, dx);
      ctx.fillStyle = T.red;
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - 8 * Math.cos(ang - 0.4), ey - 8 * Math.sin(ang - 0.4));
      ctx.lineTo(ex - 8 * Math.cos(ang + 0.4), ey - 8 * Math.sin(ang + 0.4));
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(bx + r * 1.2, by + r * 0.9, r * 0.7, -0.6, Math.PI * 1.25);
    ctx.stroke();
    ctx.font = `600 ${Math.max(10, Math.round(r * 0.55))}px ${font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    xs.forEach((x, i) => {
      ctx.fillStyle = T.sheet;
      ctx.strokeStyle = T.ink;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x, top, r, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = T.ink;
      ctx.fillText(`${i + 1}`, x, top);
      ctx.fillStyle = T.faint;
      ctx.fillText(`2w${"₁₂₃₄₅₆"[i]}+w₈`, x, top - r - 10);
    });
    ctx.fillStyle = T.sheet;
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(bx, by, r * 1.1, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = T.ink;
    ctx.fillText("7", bx, by);
    ctx.fillStyle = T.faint;
    ctx.fillText("w₇+2w₈", bx - r * 2.9, by);
  }

  function chart() {
    if (!data) return;
    const { ctx, X, Y, done, P, w } = axes($("baird"), {
      x: [0, 30000], y: [-8, 36], yLog: true, xLabel: "update", yLabel: "RMS value error",
      xFormat: (v) => (v ? `${v / 1000}k` : "0"), yTicks: [-8, 0, 8, 16, 24, 32],
    });
    const ref = data.baird["0"];
    const cut = ref.steps.findIndex((s) => s > 30000);
    const rs = ref.steps.slice(0, cut);
    line(ctx, rs, ref.median.slice(0, cut), X, Y, { color: rgba(T.red, 0.35), width: 1.2, dash: [5, 4] });
    if (result) {
      const col = result.K === 0 ? T.red : T.blue;
      band(ctx, result.steps, result.lo, result.hi, X, Y, rgba(col, 0.2));
      line(ctx, result.steps, result.median, X, Y, { color: col, width: 2 });
    }
    done();
    label(ctx, "live weights", X(20000), Y(ref.median[rs.findIndex((s) => s >= 20000)]) - 12, T.red, "right");
    if (result) {
      const K = result.K;
      $("baird-caption").innerHTML = K === 0
        ? `Bootstrapping from the live weights: every update multiplies the error by about ${result.per_step.toFixed(4)}, ` +
          `so after 30,000 updates it is ${sci(result.final)}. Median of 20 seeds, with the 10–90% range.`
        : `A frozen copy refreshed every ${K} updates: one phase multiplies the error by ${result.radius.toFixed(4)} ` +
          `(${result.radius > 1 ? "more than 1, so it still diverges" : "less than 1, so it converges"}). After 30,000 ` +
          `updates the median error is ${sci(result.final)}.`;
    }
  }

  function radiusChart() {
    if (!data) return;
    const rd = data.baird.radius;
    const { ctx, X, Y, done, P, w } = axes($("radius"), {
      x: [0, 400], y: [0.94, 1.035], xLabel: "refresh interval K", yLabel: "spectral radius",
      yFormat: (v) => v.toFixed(2), yTicks: [0.94, 0.96, 0.98, 1.0, 1.02],
    });
    ctx.strokeStyle = T.red;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(X(0), Y(1));
    ctx.lineTo(X(400), Y(1));
    ctx.stroke();
    line(ctx, [0, 400], [0.99, 0.99], X, Y, { color: T.faint, width: 1, dash: [5, 4] });
    ctx.fillStyle = rgba(T.red, 0.08);
    ctx.fillRect(X(0), P.t, X(rd.threshold) - X(0), Y(0.94) - P.t);
    line(ctx, rd.K, rd.radius, X, Y, { color: T.ink, width: 2 });
    if (result) {
      const K = result.K;
      ctx.fillStyle = result.radius > 1 ? T.red : T.blue;
      ctx.beginPath();
      ctx.arc(X(K), Y(Math.min(1.034, result.radius)), 5, 0, 2 * Math.PI);
      ctx.fill();
    }
    done();
    label(ctx, "diverges", X(rd.threshold) - 6, P.t + 12, T.red, "right");
    label(ctx, `converges from K = ${rd.threshold}`, X(rd.threshold) + 70, Y(0.948), T.blue);
    label(ctx, "γ = 0.99", w - P.r - 4, Y(0.99) - 10, T.faint, "right");
  }

  async function runK() {
    const K = +radio("K");
    const id = ++running;
    $("baird-caption").textContent = "Running 20 seeds for 30,000 updates…";
    const res = await runtime.call("baird_run", { K, steps: 30000, seeds: 20, record_every: 250 });
    if (id !== running) return;
    result = { ...res, K };
    chart();
    radiusChart();
  }

  document.querySelectorAll('input[name="K"]').forEach((el) => el.addEventListener("change", runK));
  saved.then((d) => {
    data = d;
    chart();
    radiusChart();
  });
  runtime.ready.then(runK);
  diagram();
  return { redraw: () => { diagram(); chart(); radiusChart(); } };
})();

/* --------------------------------------------------------------------------- */

const redrawAll = () => {
  T = theme();
  maze.redraw();
  contraction.redraw();
  cliff.redraw();
  cart.redraw();
  bairdView.redraw();
};
onThemeChange(redrawAll);
new MutationObserver(redrawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
window.addEventListener("resize", debounce(redrawAll, 150));
document.fonts?.ready.then(redrawAll);
runtime.call("warm").catch(() => {});
