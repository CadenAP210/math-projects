import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, hexToRgb, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const own = ["flow/__init__.py", "flow/lbm.py", "flow/stable.py", "web/__init__.py", "web/bridge.py", "data/web/metrics.json"].map(
  (path) => ({ url: `../${path}`, path }),
);

const $ = (id) => document.getElementById(id);

// Two workers, so the tank and the tunnel run side by side instead of taking turns.
let onStatus = () => {};
const tankRT = new PyRuntime({ files: own, entry: "web.bridge", onStatus: (t) => onStatus(t) });
const tunnelRT = new PyRuntime({ files: own, entry: "web.bridge" });
onStatus = trackRuntime(tankRT, $("runtime"), "Python is running in this tab: both solvers, every frame.");
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());

/* ================================================================ formatting */

const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const sci = (v, d = 1) => {
  if (v === 0) return "0";
  const [m, e] = Number(v).toExponential(d).split("e");
  const exp = e.replace("+", "");
  return `${m} × 10${exp.startsWith("-") ? "⁻" : ""}${exp.replace("-", "").split("").map((c) => SUP[c]).join("")}`;
};
const fix = (v, d = 3) => (v === null || v === undefined ? "–" : Number(v).toFixed(d).replace("-", "−"));
const pct = (v, d = 1) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(d)}%`;
const small = (v) => (Math.abs(v) < 1e-3 ? sci(v) : fix(v, 4));

/* ================================================================ colours */

function palette() {
  const rgb = (name) => hexToRgb(cssColor(name));
  return {
    plate: rgb("--plate"),
    silver: rgb("--silver"),
    inks: [rgb("--fluorescein"), rgb("--rhodamine"), rgb("--methylene")],
    ink: cssColor("--ink"),
    soft: cssColor("--ink-soft"),
    rule: cssColor("--rule"),
    paper: cssColor("--paper-deep"),
    accent: cssColor("--accent"),
    accent2: cssColor("--accent-2"),
  };
}
let P = palette();

function decode(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/* Lookup tables, so a frame is one pass over the bytes. */
function lutDiverging() {
  // 0..255 with 128 = 0: blue (clockwise) through the plate's black to rose (anticlockwise)
  const t = new Uint8ClampedArray(256 * 3);
  const [neg, pos, base] = [P.inks[2], P.inks[1], P.plate];
  for (let i = 0; i < 256; i++) {
    const s = (i - 128) / 127;
    const a = Math.pow(Math.min(1, Math.abs(s)), 0.7);
    const c = s < 0 ? neg : pos;
    for (let k = 0; k < 3; k++) t[i * 3 + k] = base[k] + (c[k] - base[k]) * a;
  }
  return t;
}
function lutSilver() {
  const t = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const a = Math.pow(i / 255, 0.8);
    for (let k = 0; k < 3; k++) t[i * 3 + k] = P.plate[k] + (P.silver[k] - P.plate[k]) * a;
  }
  return t;
}
let LUT = { div: lutDiverging(), silver: lutSilver() };

onThemeChange(() => {
  P = palette();
  LUT = { div: lutDiverging(), silver: lutSilver() };
  drawCharts();
});

/* An offscreen canvas at the grid's own size, scaled up smoothly onto the plate. */
class Plate {
  constructor(canvas) {
    this.canvas = canvas;
    this.off = document.createElement("canvas");
    this.octx = this.off.getContext("2d");
  }
  image(w, h) {
    if (this.off.width !== w || this.off.height !== h) {
      this.off.width = w;
      this.off.height = h;
      this.img = this.octx.createImageData(w, h);
    }
    return this.img;
  }
  show() {
    this.octx.putImageData(this.img, 0, 0);
    const { ctx, width, height } = fitCanvas(this.canvas);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(this.off, 0, 0, width, height);
  }
}

/* ================================================================ plate 1: the ink tank */

const tank = {
  plate: new Plate($("tank")),
  view: "dye",
  ink: 0,
  preset: "still",
  paused: false,
  busy: false,
  ready: false,
  visible: true,
  splats: [],
  rebuild: null,
  settings: null,
};

function tankOptions() {
  return {
    n: Number($("grid").value),
    box: $("walls").checked,
    scheme: $("scheme").value,
    nu: Number($("nu").value),
    confinement: $("confine").checked ? 6 : 0,
    preset: tank.preset,
  };
}

const PRESET_CAPTIONS = {
  still: "Ink in still water, stirred by hand.",
  shear: "A band of water sliding through water moving the other way: both edges roll up into Kelvin–Helmholtz billows.",
  vortices: "Two vortices turning the same way orbit and merge; a third, opposite, drifts off.",
  taylor_green: "The Taylor–Green vortex: a lattice of eddies that should never move, only fade.",
};

function tankCaption(n) {
  const scheme = $("scheme").value === "linear" ? "semi-Lagrangian" : "MacCormack";
  $("tank-caption").textContent = `${PRESET_CAPTIONS[tank.preset]} Stable fluids on a ${n} × ${n} grid, ${scheme} advection.`;
}

function drawTank(r) {
  const n = r.n;
  const img = tank.plate.image(n, n);
  const px = img.data;
  const bytes = decode(r.img);
  if (r.channels === 3) {
    // dyes glow on the dark plate: add their colours, then compress so overlaps saturate gently
    const [a, b, c] = P.inks;
    const base = P.plate;
    for (let i = 0, j = 0; i < n * n; i++, j += 3) {
      const d0 = bytes[j] / 255;
      const d1 = bytes[j + 1] / 255;
      const d2 = bytes[j + 2] / 255;
      for (let k = 0; k < 3; k++) {
        const e = (d0 * a[k] + d1 * b[k] + d2 * c[k]) / 255;
        px[i * 4 + k] = base[k] + (255 - base[k]) * (1 - Math.exp(-1.7 * e));
      }
      px[i * 4 + 3] = 255;
    }
  } else {
    const lut = r.view === "vorticity" ? LUT.div : LUT.silver;
    for (let i = 0; i < n * n; i++) {
      const v = bytes[i] * 3;
      px[i * 4] = lut[v];
      px[i * 4 + 1] = lut[v + 1];
      px[i * 4 + 2] = lut[v + 2];
      px[i * 4 + 3] = 255;
    }
  }
  tank.plate.show();
  $("t-div").textContent = r.div === 0 ? "0" : sci(r.div);
  $("t-energy").textContent = fix(r.energy, 4);
  $("t-cfl").textContent = fix((r.speed * DT * n), 2);
  if (r.ms !== undefined) $("t-ms").textContent = `${r.ms.toFixed(1)} ms`;
}

const DT = 0.01;

async function tankNew() {
  tank.busy = true;
  const opts = tankOptions();
  const r = await tankRT.call("tank_new", opts);
  tank.splats = [];
  tankCaption(opts.n);
  drawTank(r);
  tank.busy = false;
  tank.ready = true;
}

async function tankTick() {
  if (tank.ready && !tank.busy && tank.visible) {
    if (tank.rebuild) {
      tank.rebuild = null;
      await tankNew();
    } else if (tank.settings) {
      const s = tank.settings;
      tank.settings = null;
      tank.busy = true;
      await tankRT.call("tank_set", s);
      tank.busy = false;
    } else if (!tank.paused || tank.splats.length) {
      tank.busy = true;
      const splats = tank.splats.splice(0);
      try {
        const r = await tankRT.call("tank_step", { steps: tank.paused ? 0 : 1, dt: DT, splats, view: tank.view });
        drawTank(r);
      } finally {
        tank.busy = false;
      }
    }
  }
  requestAnimationFrame(tankTick);
}

/* stirring */
{
  const cv = $("tank");
  let last = null;
  const at = (e) => {
    const b = cv.getBoundingClientRect();
    return { x: (e.clientX - b.left) / b.width, y: 1 - (e.clientY - b.top) / b.height, t: e.timeStamp };
  };
  cv.addEventListener("pointerdown", (e) => {
    cv.setPointerCapture(e.pointerId);
    last = at(e);
    tank.splats.push({ x: last.x, y: last.y, fx: 0, fy: 0, dye: tank.ink, r: 0.03, amount: 0.9 });
    $("tank-hint").classList.add("gone");
  });
  cv.addEventListener("pointermove", (e) => {
    if (!last) return;
    const p = at(e);
    const dx = p.x - last.x;
    const dy = p.y - last.y;
    if (Math.hypot(dx, dy) < 0.004) return;
    // an impulse proportional to how far the pointer moved, capped so a flick can't fling the ink off the plate
    const g = 14;
    const cap = 1.2;
    const fx = Math.max(-cap, Math.min(cap, dx * g));
    const fy = Math.max(-cap, Math.min(cap, dy * g));
    tank.splats.push({ x: p.x, y: p.y, fx, fy, dye: tank.ink, r: 0.028, amount: 0.55 });
    last = p;
  });
  const end = () => (last = null);
  cv.addEventListener("pointerup", end);
  cv.addEventListener("pointercancel", end);
}

/* ================================================================ plate 2: the wind tunnel */

const tunnel = {
  plate: new Plate($("tunnel")),
  view: "smoke",
  shape: "cylinder",
  paused: false,
  busy: false,
  ready: false,
  visible: true,
  paint: [],
  erase: false,
  re: 100,
  reChange: null,
  rebuild: null,
  info: null,
};

const SHAPE_CAPTIONS = {
  cylinder: "Flow past a circular cylinder.",
  square: "Flow past a square cylinder: the sharp corners fix where the flow separates.",
  plate: "Flow past a flat plate held across the stream.",
  airfoil: "A NACA 0012 airfoil at 12° incidence.",
  none: "An empty tunnel. Paint your own obstacles.",
};

function williamson(re) {
  return -3.3265 / re + 0.1816 + 1.6e-4 * re;
}

function drawTunnel(r) {
  const { nx, ny } = r;
  const img = tunnel.plate.image(nx, ny);
  const px = img.data;
  const field = decode(r.field);
  const smoke = decode(r.smoke);
  const solid = decode(r.solid);
  const obstacle = [118, 112, 100];
  const dl = LUT.div;
  const sl = LUT.silver;
  const view = tunnel.view;
  for (let i = 0; i < nx * ny; i++) {
    let c0, c1, c2;
    if (solid[i]) {
      [c0, c1, c2] = obstacle;
    } else if (view === "smoke") {
      // silver smoke over a faint wash of vorticity, as if lit from the side
      const s = smoke[i] * 3;
      const v = field[i] * 3;
      const w = 0.22;
      c0 = sl[s] + (dl[v] - P.plate[0]) * w;
      c1 = sl[s + 1] + (dl[v + 1] - P.plate[1]) * w;
      c2 = sl[s + 2] + (dl[v + 2] - P.plate[2]) * w;
    } else {
      const lut = view === "vorticity" ? dl : sl;
      const v = field[i] * 3;
      c0 = lut[v];
      c1 = lut[v + 1];
      c2 = lut[v + 2];
    }
    px[i * 4] = c0;
    px[i * 4 + 1] = c1;
    px[i * 4 + 2] = c2;
    px[i * 4 + 3] = 255;
  }
  tunnel.plate.show();

  $("w-steps").textContent = r.time.toLocaleString("en-US");
  $("w-tau").textContent = fix(r.tau, 4);
  const isCyl = tunnel.shape === "cylinder";
  $("w-ref").textContent = isCyl && r.re >= 49 && r.re <= 178 ? fix(williamson(r.re), 4) : isCyl ? "outside its range" : "cylinders only";
  if (r.st) {
    const diff = isCyl && r.re >= 49 ? ` (${pct(r.st / williamson(r.re) - 1)})` : "";
    $("w-st").textContent = `${fix(r.st, 4)}${diff}`;
  } else {
    $("w-st").textContent = r.re < 47 && isCyl ? "steady wake, no shedding" : "waiting for shedding";
  }
  drawProbe(r.probe);
}

function drawProbe(series) {
  const { ctx, width, height } = fitCanvas($("probe"));
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = P.rule;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();
  if (!series || series.length < 2) return;
  const peak = Math.max(0.05, ...series.map(Math.abs));
  ctx.strokeStyle = P.accent;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  series.forEach((v, i) => {
    const x = (i / 199) * width;
    const y = height / 2 - (v / peak) * (height / 2 - 6);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
}

async function tunnelNew() {
  tunnel.busy = true;
  tunnel.info = await tunnelRT.call("tunnel_new", { shape: tunnel.shape, re: tunnel.re });
  $("tunnel-caption").textContent = `${SHAPE_CAPTIONS[tunnel.shape]} Lattice Boltzmann, 256 × 96 nodes, Re = ${tunnel.re}.`;
  tunnel.busy = false;
  tunnel.ready = true;
}

async function tunnelTick() {
  if (tunnel.ready && !tunnel.busy && tunnel.visible) {
    tunnel.busy = true;
    try {
      if (tunnel.rebuild) {
        tunnel.rebuild = null;
        tunnel.busy = false;
        await tunnelNew();
        tunnel.busy = true;
      }
      if (tunnel.reChange !== null) {
        const re = tunnel.reChange;
        tunnel.reChange = null;
        await tunnelRT.call("tunnel_set_re", { re });
        $("tunnel-caption").textContent = `${SHAPE_CAPTIONS[tunnel.shape]} Lattice Boltzmann, 256 × 96 nodes, Re = ${re}.`;
      }
      if (tunnel.paint.length) {
        const cells = tunnel.paint.splice(0);
        await tunnelRT.call("tunnel_paint", { cells, solid: !tunnel.erase, radius: 2.5 });
      }
      const steps = tunnel.paused ? 0 : 12;
      const r = await tunnelRT.call("tunnel_step", { steps, view: tunnel.view === "speed" ? "speed" : "vorticity" });
      if (r.blown) {
        $("tunnel-caption").textContent = "The lattice went unstable at this Reynolds number and was restarted.";
        tunnel.busy = false;
        await tunnelNew();
      } else {
        drawTunnel(r);
      }
    } finally {
      tunnel.busy = false;
    }
  }
  requestAnimationFrame(tunnelTick);
}

/* painting obstacles */
{
  const cv = $("tunnel");
  let down = false;
  const add = (e) => {
    if (!tunnel.info) return;
    const b = cv.getBoundingClientRect();
    const x = ((e.clientX - b.left) / b.width) * tunnel.info.nx;
    const y = tunnel.info.ny - 1 - ((e.clientY - b.top) / b.height) * tunnel.info.ny;
    tunnel.erase = e.shiftKey;
    tunnel.paint.push([x, y]);
  };
  cv.addEventListener("pointerdown", (e) => {
    if (tunnel.shape !== "none") return;
    down = true;
    cv.setPointerCapture(e.pointerId);
    add(e);
    $("tunnel-hint").classList.add("gone");
  });
  cv.addEventListener("pointermove", (e) => down && add(e));
  cv.addEventListener("pointerup", () => (down = false));
  cv.addEventListener("pointercancel", () => (down = false));
}

/* ================================================================ controls */

function segmented(id, onPick) {
  const box = $(id);
  box.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-v]");
    if (!b) return;
    box.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    onPick(b.dataset.v);
  });
}

segmented("ink", (v) => (tank.ink = Number(v)));
segmented("preset", (v) => {
  tank.preset = v;
  // the two layers have to keep sliding, so side walls would stop them: the shear layer lives on a torus
  if (v === "shear") $("walls").checked = false;
  tank.rebuild = true;
});
segmented("tank-view", (v) => (tank.view = v));
$("grid").addEventListener("change", () => (tank.rebuild = true));
$("walls").addEventListener("change", () => (tank.rebuild = true));
$("scheme").addEventListener("change", () => {
  tank.settings = { ...(tank.settings || {}), scheme: $("scheme").value };
  tankCaption(Number($("grid").value));
});
$("nu").addEventListener("change", () => (tank.settings = { ...(tank.settings || {}), nu: Number($("nu").value) }));
$("confine").addEventListener("change", () => (tank.settings = { ...(tank.settings || {}), confinement: $("confine").checked ? 6 : 0 }));
$("tank-reset").addEventListener("click", () => {
  tank.preset = "still";
  $("preset").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.v === "still")));
  tank.rebuild = true;
});
$("tank-pause").addEventListener("click", (e) => {
  tank.paused = !tank.paused;
  e.currentTarget.setAttribute("aria-pressed", String(tank.paused));
  e.currentTarget.textContent = tank.paused ? "Resume" : "Pause";
});

segmented("shape", (v) => {
  tunnel.shape = v;
  $("tunnel-hint").hidden = v !== "none";
  $("tunnel-hint").classList.remove("gone");
  tunnel.rebuild = true;
});
segmented("tunnel-view", (v) => (tunnel.view = v));
$("re").addEventListener("input", () => ($("re-out").textContent = $("re").value));
$("re").addEventListener(
  "change",
  () => {
    tunnel.re = Number($("re").value);
    tunnel.reChange = tunnel.re;
  },
);
$("tunnel-pause").addEventListener("click", (e) => {
  tunnel.paused = !tunnel.paused;
  e.currentTarget.setAttribute("aria-pressed", String(tunnel.paused));
  e.currentTarget.textContent = tunnel.paused ? "Resume" : "Pause";
});

/* Run each plate only while it is on screen. */
const io = new IntersectionObserver(
  (entries) => {
    for (const e of entries) {
      if (e.target.id === "tank") tank.visible = e.isIntersecting;
      if (e.target.id === "tunnel") tunnel.visible = e.isIntersecting;
    }
  },
  { rootMargin: "100px" },
);
io.observe($("tank"));
io.observe($("tunnel"));

if (prefersReducedMotion()) {
  // start paused; one click on Resume sets things moving
  for (const [obj, id] of [[tank, "tank-pause"], [tunnel, "tunnel-pause"]]) {
    obj.paused = true;
    $(id).setAttribute("aria-pressed", "true");
    $(id).textContent = "Resume";
  }
}

tankRT.ready.then(async () => {
  await tankNew();
  requestAnimationFrame(tankTick);
});
tunnelRT.ready.then(async () => {
  await tunnelNew();
  requestAnimationFrame(tunnelTick);
});

/* ================================================================ figures from the analysis */

let M = null;

function chart(canvas, { x, y, logX = false, logY = false, xLabel, yLabel, xTicks, yTicks, yFormat = null }) {
  const { ctx, width, height } = fitCanvas(canvas);
  const pad = { l: 74, r: 16, t: 16, b: 44 };
  ctx.fillStyle = P.paper;
  ctx.fillRect(0, 0, width, height);
  const tx = (v) => (logX ? Math.log10(v) : v);
  const ty = (v) => (logY ? Math.log10(v) : v);
  const [x0, x1] = x.map(tx);
  const [y0, y1] = y.map(ty);
  const X = (v) => pad.l + ((tx(v) - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const Y = (v) => height - pad.b - ((ty(v) - y0) / (y1 - y0)) * (height - pad.t - pad.b);
  ctx.font = `11px ui-monospace, Menlo, monospace`;
  ctx.strokeStyle = P.rule;
  ctx.fillStyle = P.soft;
  ctx.lineWidth = 1;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const v of xTicks) {
    ctx.beginPath();
    ctx.moveTo(X(v), pad.t);
    ctx.lineTo(X(v), height - pad.b);
    ctx.stroke();
    ctx.fillText(String(v).replace("-", "−"), X(v), height - pad.b + 6);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of yTicks) {
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(width - pad.r, Y(v));
    ctx.stroke();
    ctx.fillText(yFormat ? yFormat(v) : String(v).replace("-", "−"), pad.l - 8, Y(v));
  }
  ctx.fillStyle = P.ink;
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText(xLabel, pad.l + (width - pad.l - pad.r) / 2, height - 4);
  ctx.save();
  ctx.translate(13, pad.t + (height - pad.t - pad.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textBaseline = "middle";
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
  return {
    ctx,
    X,
    Y,
    line(pts, color, w = 1.5, dash = []) {
      ctx.strokeStyle = color;
      ctx.lineWidth = w;
      ctx.setLineDash(dash);
      ctx.beginPath();
      pts.forEach(([a, b], i) => (i ? ctx.lineTo(X(a), Y(b)) : ctx.moveTo(X(a), Y(b))));
      ctx.stroke();
      ctx.setLineDash([]);
    },
    dots(pts, color, r = 3.5, ring = false) {
      for (const [a, b] of pts) {
        ctx.beginPath();
        ctx.arc(X(a), Y(b), r, 0, 2 * Math.PI);
        if (ring) {
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.4;
          ctx.stroke();
        } else {
          ctx.fillStyle = color;
          ctx.fill();
        }
      }
    },
    legend(items, where = "top") {
      ctx.font = `12px Newsreader, Georgia, serif`;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const top = where === "top" ? pad.t + 12 : height - pad.b - 12 - (items.length - 1) * 18;
      items.forEach(([label, color], i) => {
        const yy = top + i * 18;
        ctx.fillStyle = color;
        ctx.fillRect(pad.l + 12, yy - 1.5, 16, 3);
        ctx.fillStyle = P.ink;
        ctx.fillText(label, pad.l + 34, yy);
      });
    },
  };
}

function drawCharts() {
  if (!M) return;
  // Fig. 3: slip relative to the centre-line speed, (16τ² − 16τ + 1)/(3H²), independent of ν
  {
    const H = M.poiseuille.ny;
    const c = chart($("c-slip"), {
      x: [0.5, 1.7], y: [-0.006, 0.024], xLabel: "relaxation time τ", yLabel: "slip / centre-line speed",
      xTicks: [0.6, 0.8, 1.0, 1.2, 1.4, 1.6], yTicks: [-0.005, 0, 0.005, 0.01, 0.015, 0.02],
    });
    const curve = [];
    for (let t = 0.5; t <= 1.7; t += 0.01) curve.push([t, (16 * t * t - 16 * t + 1) / (3 * H * H)]);
    c.line(curve, P.accent2, 1.6);
    const centre = (tau) => (M.poiseuille.force * H * H) / (8 * ((tau - 0.5) / 3)); // F H² / (8ν)
    c.dots(M.poiseuille.rows.map((r) => [r.tau, r.slip / centre(r.tau)]), P.accent);
    const tm = M.poiseuille.tau_exact;
    c.ctx.fillStyle = P.soft;
    c.ctx.font = `11px ui-monospace, Menlo, monospace`;
    c.ctx.textAlign = "left";
    c.ctx.fillText("τ = ½ + √(3/16): no slip", c.X(tm) + 4, c.Y(0) + 16);
  }
  // Fig. 4: numerical viscosity against n
  {
    const g = M.numerical_viscosity.grid;
    const c = chart($("c-visc"), {
      x: [28, 146], y: [3e-4, 8e-3], logX: true, logY: true, xLabel: "grid size n", yLabel: "numerical viscosity",
      xTicks: [32, 64, 128], yTicks: [5e-4, 1e-3, 2e-3, 5e-3], yFormat: (v) => String(v),
    });
    const series = [
      ["linear", "Semi-Lagrangian", P.accent],
      ["maccormack", "MacCormack, limited", P.soft],
      ["maccormack_unlimited", "MacCormack, unlimited", P.accent2],
    ];
    for (const [k, , col] of series) {
      const pts = g.filter((r) => r.scheme === k).map((r) => [r.n, r.nu_num]);
      c.line(pts, col, 1.5, k === "maccormack" ? [4, 3] : []);
      c.dots(pts, col);
    }
    c.legend(series.map(([, l, col]) => [l, col]), "bottom");
  }
  // Fig. 5: cavity centre line
  {
    const c = chart($("c-cavity"), {
      x: [-0.3, 1.0], y: [0, 1], xLabel: "u / lid speed", yLabel: "height y",
      xTicks: [-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0], yTicks: [0, 0.25, 0.5, 0.75, 1],
    });
    const cols = [P.soft, P.accent2];
    M.cavity.forEach((cv, i) => {
      const pts = [[0, 0], ...cv.y.map((y, j) => [cv.u[j], y]), [1, 1]];
      c.line(pts, cols[i], i ? 1.8 : 1.2, i ? [] : [4, 3]);
    });
    c.dots(M.ghia.u.map((u, i) => [u, M.ghia.y[i]]), P.accent, 4, true);
    c.legend([
      [`lattice, ${M.cavity[0].n} × ${M.cavity[0].n}`, cols[0]],
      [`lattice, ${M.cavity[1].n} × ${M.cavity[1].n}`, cols[1]],
      ["Ghia, Ghia & Shin (1982)", P.accent],
    ]);
  }
  // Fig. 6: Strouhal against Re
  {
    const c = chart($("c-st"), {
      x: [45, 170], y: [0.11, 0.21], xLabel: "Reynolds number", yLabel: "Strouhal number fD/U",
      xTicks: [50, 75, 100, 125, 150], yTicks: [0.12, 0.14, 0.16, 0.18, 0.2],
    });
    const curve = [];
    for (let re = 49; re <= 170; re += 1) curve.push([re, williamson(re)]);
    c.line(curve, P.accent2, 1.6);
    const base = M.cylinder.filter((r) => r.diameter === 12 && r.width === 16 && r.upstream === 12);
    c.dots(base.map((r) => [r.re, r.st]), P.accent, 4.5);
    const crowded = M.cylinder.filter((r) => r.re === 100 && (r.width !== 16 || r.upstream !== 12));
    c.dots(crowded.map((r) => [r.re, r.st]), P.soft, 3.5, true);
    c.legend([
      ["Williamson (1988)", P.accent2],
      ["lattice, 16 D wide, 12 D upstream", P.accent],
      ["lattice, crowded set-ups", P.soft],
    ]);
  }
}

function fillText() {
  const ps = M.poiseuille.rows.filter((r) => r.slip_pred !== 0 && Math.abs(r.slip_pred) > 1e-12);
  const worstSlip = Math.max(...ps.map((r) => Math.abs(r.slip / r.slip_pred - 1)));
  const magic = M.poiseuille.rows.find((r) => Math.abs(r.tau - M.poiseuille.tau_exact) < 1e-9);
  const tg128 = M.lbm_taylor_green.rows.filter((r) => r.n === 128);
  const worst128 = Math.max(...tg128.map((r) => Math.abs(r.rel)));
  const base = M.cylinder.find((r) => r.diameter === 12 && r.re === 100 && r.width === 16 && r.upstream === 12);
  const values = {
    "poiseuille.slipMatch": `1 part in ${sci(1 / worstSlip, 0).replace(/^1(\.0)? × /, "")}`,
    "poiseuille.magic": sci(magic.rel_err),
    "tg.worst128": `${(worst128 * 100).toFixed(2)}%`,
    "nv.linH": fix(M.numerical_viscosity.order_h.linear, 2),
    "nv.macDt": fix(M.numerical_viscosity.order_dt.maccormack_unlimited, 2),
    "cavity.err128": `${fix(M.cavity[1].max_err, 4)} of the lid speed`,
    "cavity.err64": fix(M.cavity[0].max_err, 4),
    "cyl.base": `St = ${fix(base.st, 4)}, ${pct(base.st / base.st_ref - 1)} from Williamson’s ${fix(base.st_ref, 4)}`,
    "cyl.res": M.cylinder
      .filter((r) => r.re === 100 && r.width === 16 && r.upstream === 12)
      .sort((a, b) => a.diameter - b.diameter)
      .map((r) => `${fix(r.st, 3)} at ${r.diameter} nodes across`)
      .join(", "),
    "adv.mac": fix(M.advection.order.maccormack_unlimited, 2),
  };
  document.querySelectorAll("[data-m]").forEach((el) => {
    if (values[el.dataset.m] !== undefined) el.textContent = values[el.dataset.m];
  });

  const tb = $("t-cyl").querySelector("tbody");
  tb.innerHTML = "";
  for (const r of M.cylinder) {
    const tr = document.createElement("tr");
    if (r === base) tr.className = "base";
    tr.innerHTML = `<td>${r.diameter}</td><td>${r.re}</td><td>${r.width} D</td><td>${r.upstream} D</td><td>${fix(r.tau, 4)}</td>
      <td>${fix(r.st, 4)}</td><td>${fix(r.st_ref, 4)}</td><td>${pct(r.st / r.st_ref - 1)}</td>`;
    tb.appendChild(tr);
  }
  const pb = $("t-proj").querySelector("tbody");
  pb.innerHTML = "";
  for (const [k, name] of [["periodic", "Periodic"], ["box", "Box with walls"]]) {
    const r = M.projection[k];
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${name}</td><td>${fix(r.div_before, 1)}</td><td>${sci(r.div_after)}</td><td>${sci(r.idempotent)}</td>
      <td>${((r.energy_after / r.energy_before) * 100).toFixed(1)}%</td>`;
    pb.appendChild(tr);
  }
}

metricsP.then((m) => {
  M = m;
  fillText();
  drawCharts();
});
window.addEventListener("resize", debounce(drawCharts, 150));
