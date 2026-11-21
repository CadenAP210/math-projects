import { PyPool, PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = [
  ...["hmc/__init__.py", "hmc/targets.py", "hmc/integrators.py", "hmc/adapt.py", "hmc/diagnostics.py",
    "hmc/samplers.py", "hmc/credit.py", "data/german.data", "web/__init__.py", "web/bridge.py"]
    .map((path) => ({ url: `../${path}`, path })),
  // The credit posterior's gradient comes from project 01's reverse-mode autodiff engine.
  ...["autodiff/__init__.py", "autodiff/tensor.py"].map((path) => ({ url: `../../01-autodiff-engine/${path}`, path })),
];

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
// The four-chain runs go to workers of their own so the map and sliders above stay responsive.
const pool = new PyPool({ files, entry: "web.bridge", primary: runtime, size: Math.min(4, PyPool.defaultSize()), sharePrimary: false });
pool.forEachWorker((rt) => rt.call("warm"));
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in your browser. Every result below comes from the code in this project.");

const fmt = (x, d = 3) => formatNumber(x, d);
const SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻" };
const sci = (x) => {
  if (x === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(x)));
  return `${(x / 10 ** e).toFixed(1)} × 10${String(e).replace(/[-0-9]/g, (c) => SUP[c])}`;
};
const seed = () => Math.floor(Math.random() * 1e9);
const reduced = prefersReducedMotion();
const tally = (el, rows) => {
  el.innerHTML = rows.map(([k, v, bad]) => `<dt>${k}</dt><dd${bad ? ' class="bad"' : ""}>${v}</dd>`).join("");
};
const colours = () => ({
  graphite: cssColor("--graphite"), soft: cssColor("--graphite-soft"), blue: cssColor("--blue"),
  blueSoft: cssColor("--blue-soft"), red: cssColor("--red"), sheet: cssColor("--sheet"), rule: cssColor("--rule"),
  ruleStrong: cssColor("--rule-strong"),
  chains: [cssColor("--chain-1"), cssColor("--chain-2"), cssColor("--chain-3"), cssColor("--chain-4")],
});

const saved = fetch("../data/results.json").then((r) => r.json());

/* ---------------------------------------------------------------------------
 * The map: contours of the target, the puck, and its trajectories.
 * ------------------------------------------------------------------------- */

const plane = $("plane");
const STEP = { gaussian: 0.12, banana: 0.1, funnel: 0.05 }; // for flicks, fixed so the energy error is visible
const hero = { target: "gaussian", density: null, contours: null, trails: [], draws: [], anim: null, drag: null };

const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;

function toPx(box, w, h, x, y) {
  return [((x - box[0]) / (box[1] - box[0])) * w, h - ((y - box[2]) / (box[3] - box[2])) * h];
}

function fromPx(box, w, h, px, py) {
  return [box[0] + (px / w) * (box[1] - box[0]), box[2] + ((h - py) / h) * (box[3] - box[2])];
}

/** Contour lines of log p by marching squares, at the levels that hold 10%, 30%, … of a Gaussian's mass. */
function contourSegments(d) {
  const { n, logp } = d;
  const levels = [0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999].map((m) => Math.log(1 - m));
  const segs = levels.map(() => []);
  for (let i = 0; i < n - 1; i++) {
    for (let j = 0; j < n - 1; j++) {
      const v = [logp[i][j], logp[i][j + 1], logp[i + 1][j + 1], logp[i + 1][j]];
      const c = [[j, i], [j + 1, i], [j + 1, i + 1], [j, i + 1]];
      levels.forEach((L, k) => {
        const pts = [];
        for (let e = 0; e < 4; e++) {
          const a = v[e], b = v[(e + 1) % 4];
          if ((a < L) !== (b < L)) {
            const t = (L - a) / (b - a);
            const [x0, y0] = c[e], [x1, y1] = c[(e + 1) % 4];
            pts.push([x0 + t * (x1 - x0), y0 + t * (y1 - y0)]);
          }
        }
        if (pts.length === 2) segs[k].push(pts);
        else if (pts.length === 4) segs[k].push([pts[0], pts[1]], [pts[2], pts[3]]);
      });
    }
  }
  return segs;
}

function drawPlane(extra = {}) {
  const { ctx, width: w, height: h } = fitCanvas(plane);
  const c = colours();
  ctx.fillStyle = c.sheet;
  ctx.fillRect(0, 0, w, h);
  const d = hero.density;
  if (!d) return;
  const box = d.box;
  // grid every unit, heavier on integers divisible by 5 (the pad's own ruling)
  ctx.lineWidth = 1;
  for (let x = Math.ceil(box[0]); x <= box[1]; x++) {
    ctx.strokeStyle = x === 0 ? c.ruleStrong : c.rule;
    const [px] = toPx(box, w, h, x, 0);
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
  }
  for (let y = Math.ceil(box[2]); y <= box[3]; y++) {
    ctx.strokeStyle = y === 0 ? c.ruleStrong : c.rule;
    const [, py] = toPx(box, w, h, 0, y);
    ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke();
  }
  const sx = w / (d.n - 1), sy = h / (d.n - 1);
  hero.contours.forEach((segs, k) => {
    ctx.strokeStyle = c.graphite;
    ctx.globalAlpha = 0.75 - k * 0.08;
    ctx.lineWidth = k === 0 ? 1.6 : 1;
    ctx.beginPath();
    for (const [[x0, y0], [x1, y1]] of segs) {
      ctx.moveTo(x0 * sx, h - y0 * sy);
      ctx.lineTo(x1 * sx, h - y1 * sy);
    }
    ctx.stroke();
  });
  ctx.globalAlpha = 1;
  // axis labels
  ctx.fillStyle = c.soft;
  ctx.font = "12px 'Sofia Sans', sans-serif";
  const [xl, yl] = hero.target === "funnel" ? ["x₁", "v"] : ["q₁", "q₂"];
  ctx.fillText(xl, w - 18, h - 8);
  ctx.fillText(yl, 6, 14);

  // old trajectories, faint
  ctx.lineWidth = 1;
  for (const t of hero.trails) {
    ctx.strokeStyle = t.ok ? c.blue : c.red;
    ctx.globalAlpha = 0.18;
    path(ctx, t.pts.map(([x, y]) => toPx(box, w, h, x, y)));
  }
  ctx.globalAlpha = 1;
  // draws
  ctx.fillStyle = c.blue;
  for (const [x, y] of hero.draws) {
    const [px, py] = toPx(box, w, h, x, y);
    ctx.beginPath(); ctx.arc(px, py, 2.2, 0, 2 * Math.PI); ctx.fill();
  }
  // the last flick, kept until the next one
  if (hero.flick && !extra.live) {
    const pts = hero.flick.map(([x, y]) => toPx(box, w, h, x, y));
    ctx.strokeStyle = c.blue;
    ctx.lineWidth = 2;
    path(ctx, pts);
    const [px, py] = pts[pts.length - 1];
    ctx.fillStyle = c.graphite;
    ctx.beginPath(); ctx.arc(px, py, 6, 0, 2 * Math.PI); ctx.fill();
  }
  // the trajectory being animated
  if (extra.live) {
    const pts = extra.live.pts.map(([x, y]) => toPx(box, w, h, x, y));
    ctx.strokeStyle = extra.live.ok === false ? c.red : c.blue;
    ctx.lineWidth = 2;
    path(ctx, pts);
    const [px, py] = pts[pts.length - 1];
    ctx.fillStyle = c.graphite;
    ctx.beginPath(); ctx.arc(px, py, 6, 0, 2 * Math.PI); ctx.fill();
    ctx.fillStyle = c.sheet;
    ctx.beginPath(); ctx.arc(px, py, 2.5, 0, 2 * Math.PI); ctx.fill();
  }
  if (extra.reject) {
    const [px, py] = toPx(box, w, h, ...extra.reject);
    ctx.strokeStyle = c.red;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px - 6, py - 6); ctx.lineTo(px + 6, py + 6); ctx.moveTo(px + 6, py - 6); ctx.lineTo(px - 6, py + 6); ctx.stroke();
  }
  if (hero.drag) {
    const { x0, y0, x1, y1 } = hero.drag;
    ctx.strokeStyle = c.graphite;
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
    const a = Math.atan2(y1 - y0, x1 - x0);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - 10 * Math.cos(a - 0.4), y1 - 10 * Math.sin(a - 0.4));
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - 10 * Math.cos(a + 0.4), y1 - 10 * Math.sin(a + 0.4));
    ctx.stroke();
    ctx.fillStyle = c.graphite;
    ctx.beginPath(); ctx.arc(x0, y0, 6, 0, 2 * Math.PI); ctx.fill();
  }
}

function path(ctx, pts) {
  if (pts.length < 2) return;
  ctx.beginPath();
  ctx.moveTo(...pts[0]);
  for (const p of pts.slice(1)) ctx.lineTo(...p);
  ctx.stroke();
}

function setEnergy(U, K, note) {
  const total = Math.max(U + K, 1e-9);
  const scale = Math.max(total, hero.energyScale || 0);
  hero.energyScale = scale;
  $("bar-u").style.width = `${(100 * U) / scale}%`;
  $("bar-k").style.width = `${(100 * K) / scale}%`;
  $("energy-bar").setAttribute("aria-label", `Potential ${fmt(U)}, kinetic ${fmt(K)}`);
  if (note !== undefined) $("energy-note").innerHTML = note;
}

async function loadTarget(name) {
  stopAnim();
  hero.flick = null;
  hero.target = name;
  hero.trails = [];
  hero.draws = [];
  hero.density = await runtime.call("density", { name, n: 120 });
  hero.contours = contourSegments(hero.density);
  drawPlane();
  tally($("tally"), []);
}

function stopAnim() {
  if (hero.anim) cancelAnimationFrame(hero.anim);
  hero.anim = null;
}

/** Animate a list of jobs: each is {pts, ok, onDone}; the first few slowly, then faster. */
function animate(jobs, done) {
  stopAnim();
  if (reduced || document.hidden) {
    // nothing to watch (or no animation frames in a background tab): apply every step at once
    for (const job of jobs) { job.onFrame?.(job.pts.length - 1); job.onDone?.(); }
    drawPlane();
    done?.();
    return;
  }
  let k = 0, t0 = performance.now();
  const frame = (now) => {
    if (k >= jobs.length) { hero.anim = null; drawPlane(); done?.(); return; }
    const job = jobs[k];
    const dur = k < 6 ? 900 : k < 20 ? 300 : 60;
    const f = dur === 0 ? 1 : Math.min(1, (now - t0) / dur);
    const m = Math.max(1, Math.ceil(f * job.pts.length));
    job.onFrame?.(m - 1);
    drawPlane({ live: { pts: job.pts.slice(0, m), ok: f < 1 ? undefined : job.ok }, reject: f >= 1 ? job.reject : null });
    if (f >= 1) {
      job.onDone?.();
      k += 1;
      t0 = now;
    }
    hero.anim = requestAnimationFrame(frame);
  };
  hero.anim = requestAnimationFrame(frame);
}

async function runChain() {
  const method = radio("method");
  const btn = $("run");
  btn.disabled = true;
  stopAnim();
  hero.flick = null;
  try {
    const out = await runtime.call("chain2d", { name: hero.target, method, n_draws: 150, seed: seed(), n_steps: Number($("steps").value), warmup: 1000 });
    let prev = hero.draws.length ? hero.draws[hero.draws.length - 1] : out.draws[0];
    let accepted = 0, shown = 0, divs = 0;
    const jobs = out.draws.map((q, i) => {
      const moved = out.moved[i];
      const pts = out.paths ? out.paths[i] : [prev, q];
      const from = prev;
      prev = q;
      return {
        pts: moved ? pts : out.paths ? pts : [from, from],
        ok: moved,
        reject: moved ? null : from,
        onDone: () => {
          shown += 1;
          accepted += out.accept[i];
          divs += out.divergent[i] ? 1 : 0;
          hero.trails.push({ pts, ok: moved });
          if (hero.trails.length > 60) hero.trails.shift();
          hero.draws.push(q);
          const a = out.accept[i];
          $("energy-note").innerHTML = method === "rwm"
            ? `Proposal ${moved ? "accepted" : '<span class="bad">rejected</span>'}: the walk ${moved ? "stepped" : "stayed put"}.`
            : out.divergent[i]
              ? '<span class="bad">Divergent: the energy error passed 1000 and the trajectory was thrown away.</span>'
              : `Acceptance probability ${fmt(a, 2)}${moved ? "" : ': <span class="bad">rejected, the puck stays</span>'}.`;
          tally($("tally"), [
            ["Draws", shown.toLocaleString()],
            ["Mean acceptance", fmt(accepted / shown, 2)],
            ...(method === "rwm" ? [] : [["Step size ε", fmt(out.step_size, 3)]]),
            ...(method === "rwm" ? [] : [["Divergences", String(divs), divs > 0]]),
            ...(shown === out.draws.length
              ? [["Gradient evaluations", out.grads.toLocaleString()],
                 ["Effective samples (q₁, q₂)", out.ess.map((e) => Math.round(e)).join(", ")],
                 ["Python time", `${fmt(out.ms, 3)} ms`]]
              : []),
          ]);
        },
      };
    });
    animate(jobs, () => { btn.disabled = false; });
  } catch (err) {
    $("energy-note").textContent = String(err.message || err);
    btn.disabled = false;
  }
}

async function flick(q, p) {
  stopAnim();
  const out = await runtime.call("flick", { name: hero.target, q, p, step_size: STEP[hero.target], n_steps: 120 });
  hero.energyScale = 0;
  hero.flick = null;
  const H0 = out.U[0] + out.K[0];
  animate([{
    pts: out.path,
    ok: true,
    onDone: () => { hero.flick = out.path; },
    onFrame: (i) => {
      const dH = out.U[i] + out.K[i] - H0;
      setEnergy(out.U[i], out.K[i], `Total energy ${fmt(out.U[i] + out.K[i], 3)}, error ΔH = ${fmt(dH, 2)}. Accept with probability ${fmt(Math.min(1, Math.exp(-dH)), 2)}.`);
    },
  }]);
}

plane.addEventListener("pointerdown", (e) => {
  if (!hero.density) return;
  plane.setPointerCapture(e.pointerId);
  const r = plane.getBoundingClientRect();
  hero.drag = { x0: e.clientX - r.left, y0: e.clientY - r.top, x1: e.clientX - r.left, y1: e.clientY - r.top };
  drawPlane();
});
plane.addEventListener("pointermove", (e) => {
  if (!hero.drag) return;
  const r = plane.getBoundingClientRect();
  hero.drag.x1 = e.clientX - r.left;
  hero.drag.y1 = e.clientY - r.top;
  drawPlane();
});
plane.addEventListener("pointerup", () => {
  if (!hero.drag) return;
  const { x0, y0, x1, y1 } = hero.drag;
  hero.drag = null;
  const r = plane.getBoundingClientRect();
  const box = hero.density.box;
  const q = fromPx(box, r.width, r.height, x0, y0);
  const q1 = fromPx(box, r.width, r.height, x1, y1);
  // A drag across a fifth of the map is a momentum of about 2: a typical kick from N(0, I).
  const scale = 2 / (0.2 * (box[1] - box[0]));
  flick(q, [(q1[0] - q[0]) * scale, (q1[1] - q[1]) * scale]);
});
plane.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  e.preventDefault();
  const a = Math.random() * 2 * Math.PI;
  const box = hero.density.box;
  flick([(box[0] + box[1]) / 2, (box[2] + box[3]) / 2], [1.8 * Math.cos(a), 1.8 * Math.sin(a)]);
});

document.querySelectorAll('input[name="target"]').forEach((el) => el.addEventListener("change", () => loadTarget(radio("target"))));
document.querySelectorAll('input[name="method"]').forEach((el) => el.addEventListener("change", () => {
  $("steps-field").hidden = radio("method") !== "hmc";
}));
$("steps").addEventListener("input", () => { $("steps-out").textContent = $("steps").value; });
$("steps-out").textContent = $("steps").value;
$("run").addEventListener("click", runChain);
$("clear").addEventListener("click", () => {
  stopAnim();
  hero.flick = null;
  hero.trails = [];
  hero.draws = [];
  tally($("tally"), []);
  drawPlane();
});

/* ---------------------------------------------------------------------------
 * Phase space: a disc of pendulum states under leapfrog and Euler.
 * ------------------------------------------------------------------------- */

const PBOX = [-3.6, 3.6, -3.0, 3.0];

function drawPhase(canvas, out, note, name) {
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  const c = colours();
  ctx.fillStyle = c.sheet;
  ctx.fillRect(0, 0, w, h);
  // level sets of H = ½p² − cos q: the paths the true flow follows
  ctx.strokeStyle = c.rule;
  ctx.lineWidth = 1;
  for (const E of [-0.9, -0.6, -0.3, 0, 0.3, 0.6, 1, 1.5, 2.2]) {
    for (const sign of [1, -1]) {
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= 200; i++) {
        const q = PBOX[0] + (i / 200) * (PBOX[1] - PBOX[0]);
        const p2 = 2 * (E + Math.cos(q));
        if (p2 < 0) { started = false; continue; }
        const [px, py] = toPx(PBOX, w, h, q, sign * Math.sqrt(p2));
        if (started) ctx.lineTo(px, py); else ctx.moveTo(px, py);
        started = true;
      }
      ctx.stroke();
    }
  }
  ctx.strokeStyle = c.ruleStrong;
  const [ox, oy] = toPx(PBOX, w, h, 0, 0);
  ctx.beginPath(); ctx.moveTo(0, oy); ctx.lineTo(w, oy); ctx.moveTo(ox, 0); ctx.lineTo(ox, h); ctx.stroke();
  ctx.fillStyle = c.soft;
  ctx.font = "12px 'Sofia Sans', sans-serif";
  ctx.fillText("q", w - 12, oy - 6);
  ctx.fillText("p", ox + 6, 14);
  if (!out) return;
  const poly = (f) => {
    ctx.beginPath();
    f.forEach(([q, p], i) => {
      const [x, y] = toPx(PBOX, w, h, q, p);
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.closePath();
  };
  const frames = out.frames;
  const every = Math.max(1, Math.round(frames.length / 8));
  ctx.strokeStyle = c.soft;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  for (let i = 0; i < frames.length - 1; i += every) { poly(frames[i]); ctx.stroke(); }
  ctx.setLineDash([]);
  const last = frames[frames.length - 1];
  const grow = out.area[out.area.length - 1] / out.area[0];
  const bad = Math.abs(grow - 1) > 0.02;
  ctx.fillStyle = bad ? c.red : c.blue;
  ctx.globalAlpha = 0.25;
  poly(last); ctx.fill();
  ctx.globalAlpha = 1;
  ctx.strokeStyle = bad ? c.red : c.blue;
  ctx.lineWidth = 2;
  poly(last); ctx.stroke();
  note.textContent = `Area × ${grow.toFixed(grow > 100 ? 0 : 3)} after ${frames.length - 1} steps`;
  canvas.setAttribute("aria-label", `The disc of states moved by ${name}; its area is ${grow.toFixed(3)} times the start`);
}

const phaseData = { leapfrog: null, euler: null };
const updatePhase = debounce(async () => {
  const step_size = Number($("phase-eps").value), n_steps = Number($("phase-n").value);
  $("phase-eps-out").textContent = step_size.toFixed(2);
  $("phase-n-out").textContent = n_steps;
  const [lf, eu] = await Promise.all(["leapfrog", "euler"].map((method) => runtime.call("phase", { method, step_size, n_steps, n_points: 160 })));
  phaseData.leapfrog = lf;
  phaseData.euler = eu;
  redrawPhase();
}, 60);
const redrawPhase = () => {
  drawPhase($("phase-leapfrog"), phaseData.leapfrog, $("phase-leapfrog-note"), "leapfrog");
  drawPhase($("phase-euler"), phaseData.euler, $("phase-euler-note"), "Euler");
};
["phase-eps", "phase-n"].forEach((id) => $(id).addEventListener("input", () => {
  $("phase-eps-out").textContent = Number($("phase-eps").value).toFixed(2);
  $("phase-n-out").textContent = $("phase-n").value;
  updatePhase();
}));
$("reverse").addEventListener("click", async () => {
  const out = await runtime.call("reverse", { name: "banana", step_size: 0.1, n_steps: 200, seed: seed() });
  $("reverse-out").textContent = `200 steps out on the banana, 200 back: it lands ${sci(out.error)} from where it started, which is rounding error.`;
});

/* ---------------------------------------------------------------------------
 * The credit posterior: traces and a forest of intervals.
 * ------------------------------------------------------------------------- */

const credit = { rows: null, trace: null, source: "" };

function drawTraces() {
  const canvas = $("traces");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  const c = colours();
  ctx.fillStyle = c.sheet;
  ctx.fillRect(0, 0, w, h);
  if (!credit.trace) return;
  const names = Object.keys(credit.trace);
  const band = h / names.length;
  ctx.font = "600 13px 'Sofia Sans', sans-serif";
  names.forEach((name, k) => {
    const chains = credit.trace[name];
    const all = chains.flat();
    let lo = Math.min(...all), hi = Math.max(...all);
    const pad = (hi - lo) * 0.08 || 1;
    lo -= pad; hi += pad;
    const top = k * band + 22, bottom = (k + 1) * band - 10;
    ctx.fillStyle = c.graphite;
    ctx.fillText(name, 4, k * band + 15);
    ctx.strokeStyle = c.rule;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, bottom); ctx.lineTo(w, bottom); ctx.stroke();
    chains.forEach((xs, j) => {
      ctx.strokeStyle = c.chains[j % 4];
      ctx.globalAlpha = 0.75;
      ctx.lineWidth = 1;
      ctx.beginPath();
      xs.forEach((x, i) => {
        const px = (i / (xs.length - 1)) * w;
        const py = bottom - ((x - lo) / (hi - lo)) * (bottom - top);
        if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
      });
      ctx.stroke();
    });
    ctx.globalAlpha = 1;
  });
  const n = credit.trace[names[0]][0].length;
  $("traces-caption").textContent = `Trace plots, one colour per chain, ${credit.source}. Four chains that overlap like this, with no trend, are what convergence looks like. ${n.toLocaleString()} points per chain are drawn.`;
}

function drawForest() {
  const canvas = $("forest");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  const c = colours();
  ctx.fillStyle = c.sheet;
  ctx.fillRect(0, 0, w, h);
  if (!credit.rows) return;
  const rows = credit.rows.slice(1).sort((a, b) => b.median - a.median);
  const labelW = Math.min(250, w * 0.52);
  const lo = Math.min(...rows.map((r) => r.q05)), hi = Math.max(...rows.map((r) => r.q95));
  const X = (x) => labelW + 8 + ((x - lo) / (hi - lo)) * (w - labelW - 16);
  const rowH = (h - 30) / rows.length;
  ctx.strokeStyle = c.ruleStrong;
  ctx.lineWidth = 1;
  for (let t = Math.ceil(lo); t <= Math.floor(hi); t++) {
    ctx.beginPath(); ctx.moveTo(X(t), 0); ctx.lineTo(X(t), h - 24); ctx.stroke();
    ctx.fillStyle = c.soft;
    ctx.font = "11px 'Sofia Sans', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(String(t).replace("-", "−"), X(t), h - 8);
  }
  ctx.strokeStyle = c.graphite;
  ctx.beginPath(); ctx.moveTo(X(0), 0); ctx.lineTo(X(0), h - 24); ctx.stroke();
  ctx.font = "12px 'Sofia Sans', sans-serif";
  rows.forEach((r, i) => {
    const y = i * rowH + rowH / 2 + 2;
    ctx.textAlign = "right";
    ctx.fillStyle = c.graphite;
    let label = r.label;
    while (ctx.measureText(label).width > labelW - 4 && label.length > 4) label = `${label.slice(0, -2)}…`;
    ctx.fillText(label, labelW, y + 4);
    const clear = r.q05 > 0 || r.q95 < 0;
    ctx.strokeStyle = clear ? (r.median > 0 ? c.red : c.blue) : c.soft;
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(X(r.q05), y); ctx.lineTo(X(r.q95), y); ctx.stroke();
    ctx.fillStyle = c.graphite;
    ctx.beginPath(); ctx.arc(X(r.median), y, 3, 0, 2 * Math.PI); ctx.fill();
  });
  ctx.textAlign = "left";
  $("forest-source").textContent = credit.source;
}

async function runCredit() {
  const method = radio("credit-method"), gradient = radio("credit-grad");
  const btn = $("credit-run");
  btn.disabled = true;
  const n = method === "nuts" ? 500 : 4000;
  const status = $("credit-status");
  status.textContent = pool.ready.length ? "Running four chains…" : "Starting Python workers…";
  let done = 0;
  const t0 = performance.now();
  try {
    const seeds = [seed(), seed(), seed(), seed()];
    const chains = await Promise.all(seeds.map((s) =>
      pool.call("credit_chain", { method, n_draws: n, n_warmup: n, seed: s, gradient }).then((out) => {
        done += 1;
        status.textContent = `${done} of 4 chains done (${((performance.now() - t0) / 1000).toFixed(1)} s)`;
        return out;
      })));
    const summary = await runtime.call("summarize", { chains: chains.map((c) => c.draws) });
    const wall = (performance.now() - t0) / 1000;
    credit.rows = summary.rows;
    const thin = Math.max(1, Math.floor(n / 500));
    const idx = [0, 1, 10];
    credit.trace = Object.fromEntries(idx.map((j) => [summary.rows[j].label, chains.map((c) => c.draws.filter((_, i) => i % thin === 0).map((d) => d[j]))]));
    credit.source = `${n.toLocaleString()} draws per chain from ${method === "nuts" ? "NUTS" : "the random walk"} just now`;
    drawTraces();
    drawForest();
    const divs = chains.reduce((a, c) => a + c.divergences, 0);
    const grads = chains.reduce((a, c) => a + c.grads, 0);
    const bad = summary.rhat_max > 1.01;
    status.innerHTML = `Done in ${wall.toFixed(1)} s. Largest R̂ ${fmt(summary.rhat_max, 4)}${bad ? ' <span class="bad">(above 1.01: the chains disagree, so these intervals can\'t be trusted)</span>' : ""}; smallest effective sample size ${Math.round(summary.ess_min).toLocaleString()} of ${(4 * n).toLocaleString()} draws; ${method === "nuts" ? `${divs} divergences, ${Math.round(grads / (4 * n))} gradients per draw.` : "no gradients used."}`;
  } catch (err) {
    status.textContent = String(err.message || err);
  }
  btn.disabled = false;
}
$("credit-run").addEventListener("click", runCredit);

/* ---------------------------------------------------------------------------
 * Effective samples per second, from scripts/analyze.py.
 * ------------------------------------------------------------------------- */

let comparison = null;

function drawBars() {
  const canvas = $("bars");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  const c = colours();
  ctx.fillStyle = c.sheet;
  ctx.fillRect(0, 0, w, h);
  if (!comparison) return;
  const targets = [...new Set(comparison.map((r) => r.target))];
  const methods = [["rwm", "Random walk", c.soft], ["hmc", "HMC", c.red], ["nuts", "NUTS", c.blue]];
  const narrow = w < 560;
  const labelW = narrow ? 0 : 170;
  const top = 28, left = labelW + 10, right = w - 130;
  const vals = comparison.map((r) => r.ess_per_s);
  const lo = Math.floor(Math.log10(Math.min(...vals))), hi = Math.ceil(Math.log10(Math.max(...vals)));
  const X = (v) => left + ((Math.log10(v) - lo) / (hi - lo)) * (right - left);
  const groupH = (h - top - 10) / targets.length;
  ctx.font = "11px 'Sofia Sans', sans-serif";
  ctx.textAlign = "center";
  for (let e = lo; e <= hi; e++) {
    ctx.strokeStyle = c.rule;
    ctx.beginPath(); ctx.moveTo(X(10 ** e), top - 6); ctx.lineTo(X(10 ** e), h - 6); ctx.stroke();
    ctx.fillStyle = c.soft;
    ctx.fillText(e >= 3 ? `${10 ** (e - 3)}k`.replace("1k", "1,000").replace("10k", "10,000").replace("100k", "100,000") : String(10 ** e), X(10 ** e), 14);
  }
  targets.forEach((t, g) => {
    const y0 = top + g * groupH;
    ctx.textAlign = "left";
    ctx.fillStyle = c.graphite;
    ctx.font = "600 13px 'Sofia Sans', sans-serif";
    if (narrow) ctx.fillText(t, left, y0 + 12);
    else ctx.fillText(t, 4, y0 + groupH / 2 + 4);
    const bh = Math.min(16, (groupH - (narrow ? 26 : 12)) / 3);
    methods.forEach(([key, name, col], m) => {
      const r = comparison.find((x) => x.target === t && x.key === key);
      if (!r) return;
      const y = y0 + (narrow ? 18 : (groupH - 3 * bh - 8) / 2) + m * (bh + 3);
      ctx.fillStyle = col;
      ctx.fillRect(left, y, Math.max(2, X(r.ess_per_s) - left), bh);
      ctx.fillStyle = c.graphite;
      ctx.font = "12px 'Sofia Sans', sans-serif";
      ctx.fillText(`${name} ${Math.round(r.ess_per_s).toLocaleString()}`, X(r.ess_per_s) + 5, y + bh - 3);
    });
  });
  ctx.textAlign = "left";
  const get = (t, k) => comparison.find((r) => r.target === t && r.key === k);
  const cr = targets.find((t) => t.startsWith("German"));
  const big = targets.find((t) => t.startsWith("100"));
  const g2 = targets[0];
  const ratio = (t) => Math.round(get(t, "nuts").ess_per_s / get(t, "rwm").ess_per_s);
  const ban = targets.find((t) => t.startsWith("Banana"));
  const hmcRidge = get(g2, "hmc");
  $("bars-caption").textContent =
    `Log scale. For each sampler, the smallest effective sample size over all coordinates, divided by the time four chains took. ` +
    `In 49 and 100 dimensions NUTS gets ${ratio(cr)} and ${ratio(big)} times as much per second as the random walk, which on the credit ` +
    `posterior still hadn't converged after ${get(cr, "rwm").draws.toLocaleString()} draws (R̂ ${fmt(get(cr, "rwm").rhat_max, 3)}). ` +
    `In two dimensions a random-walk step costs microseconds and it wins the banana outright. ` +
    `HMC's ${Math.round(hmcRidge.ess_per_s).toLocaleString()} on the ridge is partly luck: 20 steps happen to carry each draw to the far side, so ` +
    `neighbouring draws are negatively correlated and the effective size (${Math.round(hmcRidge.min_ess).toLocaleString()}) exceeds the ` +
    `${hmcRidge.draws.toLocaleString()} draws. NUTS builds its tree in Python, which makes it the slowest per second in 2-D.`;
}

/* ---------------------------------------------------------------------------
 * Neal's funnel.
 * ------------------------------------------------------------------------- */

const funnel = { saved: null, live: {}, param: "centred" };
const NOTES = {
  centred: "The sampler moves v and the x's directly. Near the neck the x's can only move in steps of about e<sup>v/2</sup>, which at v = −6 is a twentieth of the step that works at the top.",
  noncentred: "Same model, rewritten: sample ṽ and z₁…z₉ from standard normals, then set v = 3ṽ and x<sub>i</sub> = e<sup>v/2</sup> z<sub>i</sub>. The landscape the sampler sees is a round bowl; the funnel only appears afterwards.",
};

function drawFunnel() {
  const canvas = $("funnel");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  const c = colours();
  ctx.fillStyle = c.sheet;
  ctx.fillRect(0, 0, w, h);
  const box = [-20, 20, -10, 10];
  ctx.strokeStyle = c.rule;
  ctx.lineWidth = 1;
  for (let v = -10; v <= 10; v += 2) { const [, y] = toPx(box, w, h, 0, v); ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
  for (let x = -20; x <= 20; x += 5) { const [px] = toPx(box, w, h, x, 0); ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke(); }
  // the funnel's walls: x = ±2 e^{v/2}, two standard deviations
  ctx.strokeStyle = c.graphite;
  ctx.setLineDash([5, 4]);
  for (const s of [1, -1]) {
    ctx.beginPath();
    for (let i = 0; i <= 200; i++) {
      const v = -10 + (i / 200) * 20;
      const [px, py] = toPx(box, w, h, s * 2 * Math.exp(v / 2), v);
      if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);
  // the true 1% quantile of v
  const [, q1] = toPx(box, w, h, 0, -7.0);
  ctx.strokeStyle = c.graphite;
  ctx.beginPath(); ctx.moveTo(0, q1); ctx.lineTo(w, q1); ctx.stroke();
  ctx.fillStyle = c.graphite;
  ctx.font = "12px 'Sofia Sans', sans-serif";
  ctx.fillText("1% of the true mass lies below this line", 6, q1 - 5);
  ctx.fillStyle = c.soft;
  ctx.fillText("x₁", w - 16, h - 8);
  ctx.fillText("v", 6, 14);
  const pts = currentFunnel()?.points || [];
  ctx.fillStyle = c.blue;
  ctx.globalAlpha = 0.4;
  for (const [v, x, d] of pts) {
    if (d) continue;
    const [px, py] = toPx(box, w, h, x, v);
    ctx.fillRect(px - 1.2, py - 1.2, 2.4, 2.4);
  }
  ctx.globalAlpha = 1;
  ctx.fillStyle = c.red;
  for (const [v, x, d] of pts) {
    if (!d) continue;
    const [px, py] = toPx(box, w, h, x, v);
    ctx.beginPath(); ctx.arc(px, py, 3.5, 0, 2 * Math.PI); ctx.fill();
  }
}

function currentFunnel() {
  return funnel.live[funnel.param] || funnel.saved?.[funnel.param];
}

function funnelText() {
  const f = currentFunnel();
  $("param-note").innerHTML = NOTES[funnel.param];
  if (!f) return;
  const ex = funnel.saved?.exact || { v_q01: -7.0, v_sd: 3.0 };
  tally($("funnel-tally"), [
    ["Divergences", `${f.divergences} (per chain ${f.per_chain_divergences.join(", ")})`, f.divergences > 0],
    ["1% quantile of v", `${fmt(f.v_q01, 3)}, truth ${fmt(ex.v_q01, 3)}`, Math.abs(f.v_q01 - ex.v_q01) > 1],
    ["Standard deviation of v", `${fmt(f.v_sd, 3)}, truth ${fmt(ex.v_sd, 2)}`, Math.abs(f.v_sd - ex.v_sd) > 0.3],
    ["R̂ for v", fmt(f.rhat_v, 4), f.rhat_v > 1.01],
  ]);
  const n = f.points.length;
  $("funnel-caption").textContent = `${n.toLocaleString()} draws of (x₁, v) from four NUTS chains, ${f.live ? "run just now" : "from scripts/analyze.py"}. Dashed: two standard deviations of x₁ at each height. Red: draws whose trajectory diverged.`;
}

async function runFunnel() {
  const btn = $("funnel-run");
  btn.disabled = true;
  const param = funnel.param;
  try {
    const outs = await pool.map("funnel_chain", [0, 1, 2, 3].map(() => ({ param, seed: seed(), n_draws: 1000, n_warmup: 600 })));
    const r = await runtime.call("funnel_rhat", { vs: outs.map((o) => o.v) });
    funnel.live[param] = {
      live: true,
      divergences: outs.reduce((a, o) => a + o.divergences, 0),
      per_chain_divergences: outs.map((o) => o.divergences),
      v_q01: r.q01, v_sd: r.sd, rhat_v: r.rhat,
      points: outs.flatMap((o) => o.v.map((v, i) => [v, o.x[i], o.divergent[i] ? 1 : 0])),
    };
    if (funnel.param === param) { drawFunnel(); funnelText(); }
  } catch (err) {
    $("funnel-caption").textContent = String(err.message || err);
  }
  btn.disabled = false;
}
document.querySelectorAll('input[name="param"]').forEach((el) => el.addEventListener("change", () => {
  funnel.param = radio("param");
  drawFunnel();
  funnelText();
}));
$("funnel-run").addEventListener("click", runFunnel);

/* ---------------------------------------------------------------------------
 * Start up.
 * ------------------------------------------------------------------------- */

function redrawAll() {
  drawPlane();
  redrawPhase();
  drawTraces();
  drawForest();
  drawBars();
  drawFunnel();
}

saved.then((data) => {
  comparison = data.comparison;
  credit.rows = data.credit.rows;
  credit.trace = data.credit.trace;
  credit.source = "four NUTS chains of 1,000 draws run by scripts/analyze.py";
  funnel.saved = data.funnel;
  drawTraces();
  drawForest();
  drawBars();
  drawFunnel();
  funnelText();
});
funnelText();
drawFunnel();
redrawPhase();
drawPlane();
runtime.ready.then(() => {
  loadTarget("gaussian");
  updatePhase();
}, () => {});

window.addEventListener("resize", debounce(redrawAll, 120));
onThemeChange(redrawAll);
