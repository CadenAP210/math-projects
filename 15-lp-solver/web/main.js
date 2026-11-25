import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = [
  "lp/__init__.py", "lp/model.py", "lp/certify.py", "lp/simplex.py", "lp/linalg.py", "lp/ipm.py", "lp/solve.py",
  "lp/problems.py", "lp/transport.py", "lp/svm.py", "lp/geometry.py", "lp/parse.py", "web/__init__.py", "web/bridge.py",
  "data/stigler.json", "data/web/digits.json",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every answer on this page is solved and checked in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});

const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const digitsP = fetch("../data/web/digits.json").then((r) => r.json());
const reducedMotion = prefersReducedMotion();
const minus = (s) => String(s).replace(/-/g, "−");
const money = (x) => `$${x.toFixed(2)}`;
const sci = (x) => (x === 0 ? "0" : Math.abs(x) < 1e-3 || Math.abs(x) >= 1e5 ? minus(x.toExponential(1)) : formatNumber(x, 3));

const theme = () => ({
  paper: cssColor("--paper"), surface: cssColor("--surface"), ink: cssColor("--ink"), soft: cssColor("--ink-soft"),
  faint: cssColor("--ink-faint"), rule: cssColor("--rule"), face: cssColor("--face"), mal: cssColor("--malachite"),
  malSoft: cssColor("--malachite-soft"), az: cssColor("--azurite"), azSoft: cssColor("--azurite-soft"),
  gar: cssColor("--garnet"), garSoft: cssColor("--garnet-soft"),
});
let T = theme();
const FONT = (size = 12, weight = 500) => `${weight} ${size}px "Schibsted Grotesk", "Helvetica Neue", Arial, sans-serif`;
const DISPLAY = (size = 13) => `italic 500 ${size}px "Bodoni Moda", Didot, Georgia, serif`;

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

// ---------------------------------------------------------------------------------------------- chart axes

function niceTicks(a, b, n = 5) {
  const step0 = (b - a) / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
  const out = [];
  for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(+v.toPrecision(10));
  return out;
}

function logTicks(a, b) {
  const out = [];
  for (let e = Math.ceil(Math.log10(a) - 1e-9); e <= Math.floor(Math.log10(b) + 1e-9); e++) out.push(10 ** e);
  return out;
}

const tickText = (v) => {
  if (v === 0) return "0";
  const e = Math.log10(Math.abs(v));
  if (Number.isInteger(Math.round(e * 1e6) / 1e6) && (Math.abs(v) >= 1e4 || Math.abs(v) < 1e-2)) {
    const sup = "⁰¹²³⁴⁵⁶⁷⁸⁹";
    const k = Math.round(e);
    return `10${k < 0 ? "⁻" : ""}${String(Math.abs(k)).split("").map((d) => sup[d]).join("")}`;
  }
  return minus(formatNumber(v, 3));
};

/** Axes inside a canvas. Returns maps from data to pixels. */
function axes(ctx, w, h, o) {
  const pad = { l: o.padL ?? 54, r: o.padR ?? 14, t: o.padT ?? 14, b: o.padB ?? 40 };
  const tx = (v) => (o.xlog ? Math.log10(v) : v);
  const ty = (v) => (o.ylog ? Math.log10(v) : v);
  const [x0, x1] = o.x.map(tx);
  const [y0, y1] = o.y.map(ty);
  const X = (v) => pad.l + ((tx(v) - x0) / (x1 - x0)) * (w - pad.l - pad.r);
  const Y = (v) => h - pad.b - ((ty(v) - y0) / (y1 - y0)) * (h - pad.t - pad.b);
  ctx.font = FONT(11);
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
    ctx.fillText(tickText(v), X(v), h - pad.b + 7);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of o.yticks) {
    ctx.strokeStyle = T.rule;
    ctx.globalAlpha = 0.6;
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(v));
    ctx.lineTo(w - pad.r, Y(v));
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillText(tickText(v), pad.l - 6, Y(v));
  }
  ctx.strokeStyle = T.ink;
  ctx.beginPath();
  ctx.moveTo(pad.l, pad.t);
  ctx.lineTo(pad.l, h - pad.b);
  ctx.lineTo(w - pad.r, h - pad.b);
  ctx.stroke();
  if (o.xlabel) {
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillStyle = T.soft;
    ctx.fillText(o.xlabel, pad.l + (w - pad.l - pad.r) / 2, h - 2);
  }
  return { X, Y, pad };
}

function line(ctx, pts, color, { width = 1.6, dash = [], dots = false, square = false } = {}) {
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
  ctx.setLineDash([]);
  if (dots) {
    for (const [x, y] of pts) {
      ctx.beginPath();
      if (square) ctx.rect(x - 2.6, y - 2.6, 5.2, 5.2);
      else ctx.arc(x, y, 2.8, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

/** A key drawn inside the chart, top-left by default. */
function chartKey(ctx, items, x, y) {
  ctx.font = FONT(11);
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  items.forEach(({ label, color, dash = [] }, i) => {
    const yy = y + i * 17;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(x, yy);
    ctx.lineTo(x + 18, yy);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = T.soft;
    ctx.fillText(label, x + 24, yy);
  });
}

function certificateHTML(cert, title) {
  if (!cert) return "";
  const rows = cert.checks
    .map((c) => {
      const value = cert.exact ? (c.value === 0 ? "exactly 0" : minus(String(c.value))) : sci(c.value);
      return `<li class="${c.ok ? "" : "fail"}"><b>${c.name}</b><span>${c.detail ?? ""}${c.detail ? ": " : ""}${value}</span></li>`;
    })
    .join("");
  const verdict = cert.valid
    ? cert.exact ? "Checked in exact arithmetic: every condition holds with equality." : "Every condition holds to within the tolerance."
    : "The certificate does not check out.";
  return `<h3>${title}</h3><p class="note">${verdict}</p><ul class="checks">${rows}</ul>`;
}

// ---------------------------------------------------------------------------------------------- the plate

const plate = {
  data: null,
  key: "crystal",
  rule: "dantzig",
  yaw: -0.65,
  pitch: 0.42,
  steps: Infinity, // how much of each path to draw
  ipmSteps: Infinity,
  timer: null,
  hover: null,
  objective: null,
  geom: null,
};

const FIG = { crystal: "Fig. 1.", "klee-minty": "Fig. 2.", workshop: "Fig. 3." };

function prepare(d) {
  // Display coordinates: scaled per axis, centred, fitted into a unit ball.
  const sc = d.scale;
  const P = d.vertices.map((v) => v.map((x, i) => x * sc[i]));
  const lo = [0, 1, 2].map((i) => Math.min(...P.map((p) => p[i])));
  const hi = [0, 1, 2].map((i) => Math.max(...P.map((p) => p[i])));
  const centre = lo.map((l, i) => (l + hi[i]) / 2);
  const radius = Math.max(...P.map((p) => Math.hypot(...p.map((x, i) => x - centre[i]))));
  const toUnit = (v) => v.map((x, i) => (x * sc[i] - centre[i]) / radius);
  // Each edge borders two faces; remember which, so hidden edges can be dashed.
  const edgeFaces = new Map();
  d.faces.forEach((f, fi) => {
    f.verts.forEach((a, k) => {
      const b = f.verts[(k + 1) % f.verts.length];
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      if (!edgeFaces.has(key)) edgeFaces.set(key, []);
      edgeFaces.get(key).push(fi);
    });
  });
  // Outward normals in display coordinates (a normal transforms by the inverse of the scaling).
  const normals = d.faces.map((f) => {
    const n = f.normal.map((x, i) => x / sc[i]);
    const len = Math.hypot(...n);
    return n.map((x) => x / len);
  });
  const c = d.objective.map((x, i) => x / sc[i]);
  const cl = Math.hypot(...c);
  return { U: d.vertices.map(toUnit), toUnit, edgeFaces, normals, objective: c.map((x) => x / cl) };
}

function rotate(p) {
  const [x, y, z] = p;
  const cy = Math.cos(plate.yaw), sy = Math.sin(plate.yaw);
  const cp = Math.cos(plate.pitch), sp = Math.sin(plate.pitch);
  // Mathematicians' axes: z up. Yaw about z, then tilt toward the viewer.
  const x1 = cy * x - sy * y;
  const y1 = sy * x + cy * y;
  return [x1, cp * z - sp * y1, sp * z + cp * y1]; // screen x, screen y (up), depth (toward viewer)
}

function drawPlate() {
  const d = plate.data;
  const canvas = $("crystal");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  if (!d) return;
  const g = plate.geom;
  const R = Math.min(w, h) * 0.43;
  const cx = w / 2, cy = h / 2 + 4;
  const scr = (u) => {
    const r = rotate(u);
    return [cx + r[0] * R, cy - r[1] * R, r[2]];
  };
  const V = g.U.map(scr);
  const visible = g.normals.map((n) => rotate(n)[2] > 1e-9);

  // Hidden edges first, faint and dashed, the way crystal drawings show the back of the solid.
  ctx.lineCap = "round";
  for (const [key, fs] of g.edgeFaces) {
    if (fs.some((f) => visible[f])) continue;
    const [a, b] = key.split(",").map(Number);
    ctx.strokeStyle = T.faint;
    ctx.lineWidth = 0.8;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(V[a][0], V[a][1]);
    ctx.lineTo(V[b][0], V[b][1]);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Interior paths go behind the front faces: the faces are drawn translucent over them.
  drawInterior(ctx, scr);

  // Front faces, lightly shaded by their tilt to an upper-left light.
  const light = [-0.45, 0.55, 0.7];
  d.faces.forEach((f, fi) => {
    if (!visible[fi]) return;
    const n = rotate(g.normals[fi]);
    const shade = Math.max(0, n[0] * light[0] + n[1] * light[1] + n[2] * light[2]);
    ctx.fillStyle = T.face;
    ctx.globalAlpha = 0.18 + 0.32 * (1 - shade);
    ctx.beginPath();
    f.verts.forEach((v, k) => (k ? ctx.lineTo(V[v][0], V[v][1]) : ctx.moveTo(V[v][0], V[v][1])));
    ctx.closePath();
    ctx.fill();
    if (plate.hover === fi) {
      ctx.globalAlpha = 0.55;
      ctx.fillStyle = T.garSoft;
      ctx.fill();
    }
  });
  ctx.globalAlpha = 1;

  for (const [key, fs] of g.edgeFaces) {
    if (!fs.some((f) => visible[f])) continue;
    const [a, b] = key.split(",").map(Number);
    ctx.strokeStyle = T.ink;
    ctx.lineWidth = 1.15;
    ctx.beginPath();
    ctx.moveTo(V[a][0], V[a][1]);
    ctx.lineTo(V[b][0], V[b][1]);
    ctx.stroke();
  }

  // Face names on the larger front faces, as in an atlas.
  ctx.font = DISPLAY(Math.max(10, Math.min(13, R / 18)));
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  d.faces.forEach((f, fi) => {
    if (!visible[fi] || plate.key !== "crystal") return;
    const pts = f.verts.map((v) => V[v]);
    const area = Math.abs(pts.reduce((s, p, k) => { const q = pts[(k + 1) % pts.length]; return s + p[0] * q[1] - q[0] * p[1]; }, 0)) / 2;
    if (area < R * R * 0.035) return;
    const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
    const my = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    ctx.fillStyle = T.soft;
    ctx.fillText(f.label, mx, my);
  });

  drawSimplex(ctx, scr);
  drawObjective(ctx, scr, R);
}

function drawInterior(ctx, scr) {
  const d = plate.data;
  const g = plate.geom;
  const cp = d.central.map((p) => scr(g.toUnit(p)));
  ctx.strokeStyle = T.az;
  ctx.globalAlpha = 0.55;
  ctx.lineWidth = 1;
  ctx.setLineDash([1, 3]);
  ctx.beginPath();
  cp.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.globalAlpha = 1;
  const n = Math.min(d.ipm.points.length, plate.ipmSteps + 1);
  const pts = d.ipm.points.slice(0, n).map((p) => scr(g.toUnit(p)));
  ctx.strokeStyle = T.az;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
  for (const [x, y] of pts) {
    ctx.fillStyle = T.surface;
    ctx.strokeStyle = T.az;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(x, y, 3.2, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}

function drawSimplex(ctx, scr) {
  const d = plate.data;
  const g = plate.geom;
  const path = d.simplex[plate.rule];
  const n = Math.min(path.points.length, plate.steps + 1);
  const pts = path.points.slice(0, n).map((p) => scr(g.toUnit(p)));
  ctx.strokeStyle = T.mal;
  ctx.lineWidth = 3;
  ctx.lineJoin = "round";
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
  ctx.font = FONT(10, 700);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  pts.forEach(([x, y], i) => {
    ctx.fillStyle = i === n - 1 && n === path.points.length ? T.mal : T.surface;
    ctx.strokeStyle = T.mal;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(x, y, 8, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = i === n - 1 && n === path.points.length ? T.surface : T.mal;
    ctx.fillText(String(i), x, y + 0.5);
  });
}

function drawObjective(ctx, scr, R) {
  // The objective as an arrow from the middle of the solid toward increasing value.
  const g = plate.geom;
  const o = scr([0, 0, 0]);
  const tip = scr(g.objective.map((v) => v * 1.18));
  const [x0, y0] = o, [x1, y1] = tip;
  const ang = Math.atan2(y1 - y0, x1 - x0);
  const len = Math.hypot(x1 - x0, y1 - y0);
  ctx.strokeStyle = T.gar;
  ctx.fillStyle = T.gar;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([6, 3]);
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  ctx.setLineDash([]);
  if (len > 8) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - 11 * Math.cos(ang - 0.35), y1 - 11 * Math.sin(ang - 0.35));
    ctx.lineTo(x1 - 11 * Math.cos(ang + 0.35), y1 - 11 * Math.sin(ang + 0.35));
    ctx.closePath();
    ctx.fill();
  }
  ctx.font = DISPLAY(14);
  ctx.textAlign = "left";
  ctx.fillText("c", x1 + 8, y1 - 6);
}

function faceAt(mx, my) {
  const d = plate.data;
  if (!d) return null;
  const canvas = $("crystal");
  const { width: w, height: h } = canvas.getBoundingClientRect();
  const R = Math.min(w, h) * 0.43;
  const cx = w / 2, cy = h / 2 + 4;
  const g = plate.geom;
  const V = g.U.map((u) => { const r = rotate(u); return [cx + r[0] * R, cy - r[1] * R]; });
  for (let fi = 0; fi < d.faces.length; fi++) {
    if (rotate(g.normals[fi])[2] <= 1e-9) continue;
    const pts = d.faces[fi].verts.map((v) => V[v]);
    let inside = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i], [xj, yj] = pts[j];
      if (yi > my !== yj > my && mx < ((xj - xi) * (my - yi)) / (yj - yi) + xi) inside = !inside;
    }
    if (inside) return fi;
  }
  return null;
}

function readout() {
  const d = plate.data;
  if (!d) return;
  const s = d.simplex[plate.rule];
  const objText = (v) => formatNumber(v, 6);
  const phase1 = s.phase1 ? ` after ${s.phase1} pivots of phase I to find a first corner` : " from the origin";
  $("read-simplex").textContent = `${s.pivots} ${s.pivots === 1 ? "pivot" : "pivots"} along the edges${phase1}. Best value ${objText(s.objective)}.`;
  $("read-ipm").textContent = `${d.ipm.iterations} iterations from the analytic centre, ending at ${objText(d.ipm.objective)}. The dotted curve is the central path.`;
  const list = $("pivot-list");
  list.replaceChildren(
    ...s.steps.map((st, i) => {
      const li = document.createElement("li");
      const off = st.off ? `off ${st.off}` : `${st.enter} enters`;
      const onto = st.onto ? `onto ${st.onto}` : `${st.leave} leaves`;
      li.textContent = `${off}, ${onto}`;
      if (i + 1 === plate.steps) li.classList.add("now");
      return li;
    }),
  );
}

const loadSpecimen = latest("specimen", (d, args) => {
  plate.data = d;
  plate.geom = prepare(d);
  plate.objective = args.objective ?? null;
  plate.steps = Infinity;
  plate.ipmSteps = Infinity;
  $("fig-no").textContent = FIG[plate.key];
  $("fig-title").textContent = `${d.title}.`;
  $("fig-note").textContent = d.note;
  $("play").disabled = false;
  $("tilt").disabled = false;
  readout();
  drawPlate();
});

function play() {
  const d = plate.data;
  if (!d) return;
  clearInterval(plate.timer);
  const sN = d.simplex[plate.rule].points.length - 1;
  const iN = d.ipm.points.length - 1;
  if (reducedMotion) {
    plate.steps = plate.ipmSteps = Infinity;
    readout();
    drawPlate();
    return;
  }
  // One clock: both methods start together and each moves one step per tick.
  let tick = 0;
  plate.steps = 0;
  plate.ipmSteps = 0;
  readout();
  drawPlate();
  plate.timer = setInterval(() => {
    tick++;
    plate.steps = Math.min(tick, sN);
    plate.ipmSteps = Math.min(tick, iN);
    readout();
    drawPlate();
    if (tick >= Math.max(sN, iN)) {
      clearInterval(plate.timer);
      plate.steps = plate.ipmSteps = Infinity;
    }
  }, 650);
}

function initPlate() {
  const canvas = $("crystal");
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    drag = { x: e.clientX, y: e.clientY, yaw: plate.yaw, pitch: plate.pitch };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    const r = canvas.getBoundingClientRect();
    if (drag) {
      plate.yaw = drag.yaw + (e.clientX - drag.x) * 0.01;
      plate.pitch = Math.max(-1.4, Math.min(1.4, drag.pitch + (e.clientY - drag.y) * 0.01));
      $("face-tip").hidden = true;
      drawPlate();
      return;
    }
    const fi = faceAt(e.clientX - r.left, e.clientY - r.top);
    if (fi !== plate.hover) {
      plate.hover = fi;
      drawPlate();
    }
    const tip = $("face-tip");
    if (fi === null) {
      tip.hidden = true;
      return;
    }
    const f = plate.data.faces[fi];
    tip.hidden = false;
    tip.textContent = plate.key === "crystal" ? `${f.label}: ${normalText(f.normal)}` : f.label;
    const pr = $("plate").getBoundingClientRect();
    tip.style.left = `${e.clientX - pr.left}px`;
    tip.style.top = `${e.clientY - pr.top}px`;
  });
  const end = () => (drag = null);
  canvas.addEventListener("pointerup", end);
  canvas.addEventListener("pointercancel", end);
  canvas.addEventListener("pointerleave", () => {
    $("face-tip").hidden = true;
    if (plate.hover !== null) {
      plate.hover = null;
      drawPlate();
    }
  });
  // Keyboard: arrow keys turn the solid.
  canvas.tabIndex = 0;
  canvas.addEventListener("keydown", (e) => {
    const k = { ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, -0.15], ArrowDown: [0, 0.15] }[e.key];
    if (!k) return;
    e.preventDefault();
    plate.yaw += k[0];
    plate.pitch = Math.max(-1.4, Math.min(1.4, plate.pitch + k[1]));
    drawPlate();
  });

  for (const input of document.querySelectorAll('input[name="spec"]')) {
    input.addEventListener("change", () => {
      plate.key = input.value;
      clearInterval(plate.timer);
      loadSpecimen({ key: plate.key });
    });
  }
  $("rule").addEventListener("change", () => {
    plate.rule = $("rule").value;
    clearInterval(plate.timer);
    plate.steps = plate.ipmSteps = Infinity;
    readout();
    drawPlate();
  });
  $("play").addEventListener("click", play);
  $("tilt").addEventListener("click", () => {
    // A random objective direction, kept away from the axes so it is generic.
    const v = [0, 0, 0].map(() => Math.round((Math.random() * 2 - 1) * 100) / 100);
    if (plate.key !== "crystal") v.forEach((x, i) => (v[i] = Math.abs(x) + 0.05));
    clearInterval(plate.timer);
    loadSpecimen({ key: plate.key, objective: v.map((x, i) => x * plate.data.scale[i]) });
  });
}

const normalText = (n) => {
  const terms = n.map((a, i) => (a ? `${a < 0 ? "−" : "+"}${Math.abs(a) === 1 ? "" : Math.abs(a)}${"xyz"[i]}` : "")).filter(Boolean).join(" ");
  return `${terms.replace(/^\+/, "")} ≤ d`;
};

// ---------------------------------------------------------------------------------------------- diet

const diet = { exclude: [], names: [] };

const solveDiet = latest("diet", (d) => {
  const removed = $("diet-removed");
  removed.replaceChildren();
  if (diet.exclude.length) {
    removed.append(`Left out: ${diet.exclude.map((i) => diet.names[i]).join(", ")}.`);
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = "Put them back";
    b.addEventListener("click", () => {
      diet.exclude = [];
      solveDiet({ exclude: [] });
    });
    removed.append(b);
  }
  if (d.status !== "optimal") {
    $("diet-cost").textContent = "No diet";
    $("diet-sub").textContent = "Without those foods no combination meets every minimum. The certificate below proves it.";
    $("diet-foods").tBodies[0].replaceChildren();
    $("diet-cert").innerHTML = certificateHTML(d.certificate, "Why no diet exists (Farkas)");
    return;
  }
  $("diet-cost").textContent = money(d.cost_year);
  $("diet-sub").textContent = `${money(d.cost_day)} a day. Found in ${d.pivots} exact simplex pivots; the interior-point method agrees to ${sci(Math.abs(d.ipm.objective - d.cost_day) / d.cost_day)} after ${d.ipm.iterations} iterations.`;
  $("diet-foods").tBodies[0].replaceChildren(
    ...d.foods.map((f) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${f.name}</td><td class="num">${money(f.per_year)}</td><td class="num"></td>`;
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = "Remove";
      b.setAttribute("aria-label", `Remove ${f.name} and solve again`);
      b.addEventListener("click", () => {
        diet.exclude.push(f.index);
        solveDiet({ exclude: diet.exclude });
      });
      tr.lastChild.append(b);
      return tr;
    }),
  );
  $("diet-nutrients").tBodies[0].replaceChildren(
    ...d.nutrients.map((n) => {
      const tr = document.createElement("tr");
      const zero = n.price === 0;
      // Dual price: dollars per day per unit of the minimum; shown per year for readability.
      tr.innerHTML = `<td>${n.name.replace("Calories (kcal)", "Calories (thousands)")}</td><td class="num">${formatNumber(n.min, 3)}</td><td class="num">${formatNumber(n.got, 4)}</td>
        <td class="num ${zero ? "zero" : ""}">${zero ? "0 (in surplus)" : `$${formatNumber(n.price * 365, 3)}/yr per unit`}</td>`;
      return tr;
    }),
  );
  $("diet-cert").innerHTML = certificateHTML(d.certificate, "The certificate");
  if (!diet.exclude.length) drawGap(d.ipm.history);
});

// ---------------------------------------------------------------------------------------------- the gap

let gapHistory = null;

function drawGap(hist) {
  gapHistory = hist;
  const canvas = $("gap-chart");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const floor = 1e-16;
  const val = (v) => Math.max(v, floor);
  const all = hist.flatMap((r) => [r.gap, r.pres, r.dres].map(val));
  const ymax = 10 ** Math.ceil(Math.log10(Math.max(...all)));
  const a = axes(ctx, w, h, {
    x: [0, hist.length - 1], y: [floor, ymax], ylog: true,
    xticks: niceTicks(0, hist.length - 1, 6).filter(Number.isInteger), yticks: logTicks(floor, ymax).filter((_, i) => i % 4 === 0),
    xlabel: "iteration",
  });
  line(ctx, hist.map((r) => [a.X(r.k), a.Y(val(r.gap))]), T.az, { width: 2.2, dots: true });
  line(ctx, hist.map((r) => [a.X(r.k), a.Y(val(r.pres))]), T.mal, { width: 1.4, dots: true, square: true });
  line(ctx, hist.map((r) => [a.X(r.k), a.Y(val(r.dres))]), T.gar, { width: 1.4, dash: [4, 3] });
  chartKey(ctx, [
    { label: "relative duality gap", color: T.az },
    { label: "primal residual", color: T.mal },
    { label: "dual residual", color: T.gar, dash: [4, 3] },
  ], a.pad.l + 14, h - a.pad.b - 50);
  $("gap-table").tBodies[0].replaceChildren(
    ...hist.map((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="num">${r.k}</td><td class="num">${formatNumber(r.pobj * 365, 8)}</td><td class="num">${formatNumber(r.dobj * 365, 8)}</td>
        <td class="num">${sci(r.gap)}</td><td class="num">${sci(r.pres)}</td><td class="num">${sci(r.dres)}</td><td class="num">${sci(r.mu)}</td>`;
      return tr;
    }),
  );
  const last = hist[hist.length - 1];
  $("gap-note").textContent = `Costs are shown in dollars a year. After ${last.k} iterations the primal cost and the dual value agree to ${sci(last.gap)} relative, and the residuals are at rounding level, so the dual vector is a certificate.`;
}

// ---------------------------------------------------------------------------------------------- your own LP

const PRESETS = {
  "Dantzig's shipping problem": `minimize 0.225 sn + 0.153 sc + 0.162 st + 0.225 dn + 0.162 dc + 0.126 dt
subject to
  sn + sc + st <= 350      # Seattle's capacity, cases
  dn + dc + dt <= 600      # San Diego's
  sn + dn >= 325           # New York's demand
  sc + dc >= 300           # Chicago's
  st + dt >= 275           # Topeka's`,
  "Furniture workshop": `maximize 60 desks + 30 tables + 20 chairs
subject to
  8 desks + 6 tables + chairs <= 48         # lumber, board feet
  4 desks + 2 tables + 1.5 chairs <= 20     # finishing hours
  2 desks + 1.5 tables + 0.5 chairs <= 8    # carpentry hours
  tables <= 5`,
  "Beale's cycle": `minimize -3/4 a + 20 b - 1/2 c + 6 d
subject to
  1/4 a - 8 b - c + 9 d <= 0
  1/2 a - 12 b - 1/2 c + 3 d <= 0
  c <= 1
# Try the largest-coefficient rule: it returns to its starting basis.`,
  "No solution": `maximize x + 2y
subject to
  x + y <= 3
  x - y >= 4       # forces x ≥ 4, but then x + y > 3`,
  Unbounded: `maximize x + y
subject to
  x - y <= 1
  -x + y <= 2      # a strip that runs off to infinity`,
};

const solveText = latest("solve_text", renderVerdict, (e) => ($("lp-error").textContent = String(e.message || e)));

function renderVerdict(r) {
  const out = $("lp-out");
  $("lp-error").textContent = r.error ?? "";
  if (r.error) return;
  const statusText = {
    optimal: "Optimal, and proved so",
    infeasible: "No point satisfies every constraint",
    unbounded: "The objective improves without limit",
    cycling: "The pivots went round in a circle",
    pivot_limit: "Stopped after 2,000 pivots",
  }[r.status] ?? r.status;
  let html = `<p class="status ${r.status === "optimal" ? "" : "bad"}">${statusText}</p>`;
  if (r.status === "optimal") {
    html += `<p>${r.maximize ? "Largest" : "Smallest"} value <b>${r.objective}</b> at ${r.variables.map((v, i) => `${v} = ${r.x[i]}`).join(", ")}.</p>`;
    html += `<div class="table-wrap flush"><table class="ledger"><thead><tr><th scope="col">Constraint</th><th scope="col" class="num">Slack</th><th scope="col" class="num">Dual price</th></tr></thead><tbody>${r.rows
      .map((row, i) => `<tr><td>${row}</td><td class="num ${r.slack[i] === "0" ? "zero" : ""}">${r.slack[i]}</td><td class="num ${r.duals[i] === "0" ? "zero" : ""}">${r.duals[i]}</td></tr>`)
      .join("")}</tbody></table></div>`;
    html += `<p class="note">Complementary slackness in one look: every row has a zero slack or a zero price.</p>`;
  } else if (r.status === "unbounded" && r.ray) {
    html += `<p>Start at ${r.variables.map((v, i) => `${v} = ${r.x[i]}`).join(", ")} and move in the direction (${r.ray.join(", ")}): every constraint stays satisfied and the objective keeps improving.</p>`;
  } else if (r.status === "infeasible") {
    html += `<p>Combining the standard-form rows with the weights (${r.farkas.join(", ")}) gives an inequality that no x ≥ 0 can satisfy (Farkas' lemma).</p>`;
  } else if (r.status === "cycling") {
    html += `<p>Every pivot was degenerate (a ratio of zero), so the objective never moved, and the basis came back to one already visited. Choose Bland's rule and solve again.</p>`;
  }
  html += certificateHTML(r.certificate, "The certificate");
  const ipmLine = r.ipm.status === r.status || (r.status === "cycling" && r.ipm.status === "optimal")
    ? `The interior-point method agrees${r.ipm.objective !== null ? ` (${formatNumber(r.ipm.objective, 9)})` : ""} in ${r.ipm.iterations} iterations.`
    : `The interior-point method reports ${r.ipm.status} after ${r.ipm.iterations} iterations.`;
  html += `<p class="note">${r.pivots} ${r.pivots === 1 ? "pivot" : "pivots"} on a ${r.std_shape[0]} × ${r.std_shape[1]} standard-form tableau, exact fractions throughout. ${ipmLine}</p>`;
  if (r.trace.length) {
    html += `<details><summary>Every pivot</summary><div class="table-wrap flush"><table class="ledger"><thead><tr><th scope="col">Phase</th><th scope="col">Enters</th><th scope="col">Leaves</th><th scope="col" class="num">Step length</th><th scope="col" class="num">Objective</th></tr></thead><tbody>${r.trace
      .map((p) => `<tr><td>${p.phase === 1 ? "I" : "II"}</td><td>${p.enter}</td><td>${p.leave}</td><td class="num">${p.ratio}</td><td class="num">${p.objective ?? "—"}</td></tr>`)
      .join("")}</tbody></table></div></details>`;
  }
  out.innerHTML = html;
}

function initEditor() {
  const presets = $("presets");
  for (const [name, text] of Object.entries(PRESETS)) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = name;
    b.addEventListener("click", () => {
      $("lp-text").value = text;
      if (name === "Beale's cycle") $("lp-rule").value = "dantzig";
      solveText({ text, rule: $("lp-rule").value });
    });
    presets.append(b);
  }
  $("lp-text").value = PRESETS["Furniture workshop"];
  $("editor").addEventListener("submit", (e) => {
    e.preventDefault();
    solveText({ text: $("lp-text").value, rule: $("lp-rule").value });
  });
}

// ---------------------------------------------------------------------------------------------- Klee–Minty

let kmLive = null;
let kmScale = null;

const runKM = latest("kleeminty", (d) => {
  kmLive = d;
  drawKM();
  $("km-live").textContent = `n = ${d.n}: ${d.rules.dantzig.pivots} pivots for the largest-coefficient rule (2ⁿ − 1 = ${2 ** d.n - 1}), ${d.rules.bland.pivots} for Bland's rule, ${d.rules.steepest.pivots} for steepest edge, and ${d.ipm.iterations} interior-point iterations.`;
});

function drawKM() {
  if (kmLive) {
    const d = kmLive;
    const canvas = $("km-chart");
    const { ctx, width: w, height: h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const N = d.rules.dantzig.objective.length - 1;
    const a = axes(ctx, w, h, {
      x: [0, Math.max(N, 1)], y: [0, d.optimum * 1.05],
      xticks: niceTicks(0, Math.max(N, 1), 6).filter(Number.isInteger), yticks: niceTicks(0, d.optimum, 4),
      xlabel: "pivot", padL: 62,
    });
    const step = (vals) => vals.flatMap((v, i) => (i ? [[a.X(i), a.Y(vals[i - 1])], [a.X(i), a.Y(v)]] : [[a.X(0), a.Y(v)]]));
    line(ctx, step(d.rules.dantzig.objective), T.gar, { width: 1.6 });
    line(ctx, step(d.rules.bland.objective), T.mal, { width: 2 });
    line(ctx, step(d.rules.steepest.objective), T.soft, { width: 1.4, dash: [4, 3] });
    chartKey(ctx, [
      { label: `largest coefficient: ${d.rules.dantzig.pivots} pivots`, color: T.gar },
      { label: `Bland: ${d.rules.bland.pivots}`, color: T.mal },
      { label: `steepest edge: ${d.rules.steepest.pivots}`, color: T.soft, dash: [4, 3] },
    ], Math.max(a.pad.l + 12, w - 230), h - a.pad.b - 50);
  }
  if (kmScale) {
    const rows = kmScale;
    const canvas = $("km-scale");
    const { ctx, width: w, height: h } = fitCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    const nmax = rows[rows.length - 1].n;
    const a = axes(ctx, w, h, {
      x: [1, nmax], y: [1, 1e5], ylog: true, xticks: niceTicks(1, nmax, 8).filter(Number.isInteger),
      yticks: [1, 10, 100, 1e3, 1e4, 1e5], xlabel: "dimension n", padL: 62,
    });
    line(ctx, rows.map((r) => [a.X(r.n), a.Y(r.dantzig)]), T.gar, { width: 1.6, dots: true });
    line(ctx, rows.filter((r) => r.bland).map((r) => [a.X(r.n), a.Y(r.bland)]), T.mal, { width: 1.6, dots: true, square: true });
    line(ctx, rows.map((r) => [a.X(r.n), a.Y(r.ipm)]), T.az, { width: 2, dots: true });
    chartKey(ctx, [
      { label: "largest-coefficient pivots, exactly 2ⁿ − 1", color: T.gar },
      { label: "Bland pivots", color: T.mal },
      { label: "interior-point iterations", color: T.az },
    ], a.pad.l + 12, a.pad.t + 10);
  }
}

// ---------------------------------------------------------------------------------------------- random LPs

let randRows = null;

function drawRandom() {
  if (!randRows) return;
  const rows = randRows;
  const canvas = $("rand-chart");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const a = axes(ctx, w, h, {
    x: [rows[0].m, rows[rows.length - 1].m], y: [1, 1e5], xlog: true, ylog: true,
    xticks: rows.map((r) => r.m), yticks: [1, 10, 100, 1e3, 1e4, 1e5], xlabel: "constraints m (variables 2m)", padL: 62,
  });
  const series = [
    ["bland", T.mal, [], "Bland"],
    ["dantzig", T.gar, [], "largest coefficient"],
    ["steepest", T.soft, [4, 3], "steepest edge"],
    ["ipm", T.az, [], "interior point"],
  ];
  for (const [k, color, dash] of series) {
    const rs = rows.filter((r) => r[k]);
    // A band for ± one standard deviation over the seeds.
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.12;
    ctx.beginPath();
    rs.forEach((r, i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, a.X(r.m), a.Y(Math.max(1, r[k].mean + r[k].sd))));
    [...rs].reverse().forEach((r) => ctx.lineTo(a.X(r.m), a.Y(Math.max(1, r[k].mean - r[k].sd))));
    ctx.closePath();
    ctx.fill();
    ctx.globalAlpha = 1;
    line(ctx, rs.map((r) => [a.X(r.m), a.Y(r[k].mean)]), color, { width: 1.8, dash, dots: true });
  }
  chartKey(ctx, series.map(([, color, dash, label]) => ({ label, color, dash })), a.pad.l + 12, a.pad.t + 10);
}

function randomTable(rows) {
  const ms = (r, k) => (r[k] ? `${formatNumber(r[k].mean, 4)} ± ${formatNumber(r[k].sd, 2)}` : "—");
  $("rand-table").tBodies[0].replaceChildren(
    ...rows.map((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td class="num">${r.m} × ${r.n}</td><td class="num">${ms(r, "bland")}</td><td class="num">${ms(r, "dantzig")}</td><td class="num">${ms(r, "steepest")}</td>
        <td class="num">${ms(r, "ipm")}</td><td class="num">${sci(r.max_rel_diff_vs_highs)}</td><td class="num">${r.ipm_certified} of ${r.seeds}</td>`;
      return tr;
    }),
  );
}

// ---------------------------------------------------------------------------------------------- transport

const ot = { digits: [], src: 9, dst: 24, data: null, t: 0.5 };

function digitThumb(pixels, size = 28) {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(size, size);
  const ink = hexRgb(T.ink), paper = hexRgb(T.surface);
  for (let i = 0; i < 784; i++) {
    const v = pixels[i] / 255;
    for (let k = 0; k < 3; k++) img.data[4 * i + k] = paper[k] + (ink[k] - paper[k]) * v;
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function hexRgb(hex) {
  const n = parseInt(hex.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function buildPickers() {
  for (const [gridId, which] of [["src-grid", "src"], ["dst-grid", "dst"]]) {
    const grid = $(gridId);
    grid.replaceChildren(
      ...ot.digits.map((d, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.setAttribute("role", "radio");
        b.setAttribute("aria-checked", String(ot[which] === i));
        b.setAttribute("aria-label", `Handwritten ${d.label}, test image ${d.test_index}`);
        b.append(digitThumb(d.pixels));
        b.addEventListener("click", () => {
          ot[which] = i;
          for (const el of grid.children) el.setAttribute("aria-checked", "false");
          b.setAttribute("aria-checked", "true");
          runOT();
        });
        return b;
      }),
    );
  }
}

const solveOT = latest("transport", (d) => {
  ot.data = d;
  drawOT();
  drawPotentials();
  const [m, n, vars, rows] = d.sizes;
  $("ot-stats").textContent = `${m} inked pixels to ${n}: ${vars.toLocaleString()} variables and ${rows} equations. ${d.iterations} interior-point iterations, ${d.seconds.toFixed(2)} s. Squared-distance cost ${formatNumber(d.cost, 6)} pixels², so the Wasserstein-2 distance is ${formatNumber(d.w2, 4)} pixels. Ink travels on ${d.routes.toLocaleString()} routes.`;
  $("ot-cert").innerHTML = certificateHTML({ ...d.certificate, exact: false }, "The certificate: two potentials");
});

function runOT() {
  $("ot-stats").textContent = "Solving…";
  solveOT({ src: ot.src, dst: ot.dst });
}

function drawOT() {
  const d = ot.data;
  if (!d) return;
  // Displacement interpolation: each unit of ink moves in a straight line from its pixel to its destination.
  const S = 4;
  const N = 28 * S;
  const acc = new Float32Array(N * N);
  const t = ot.t;
  for (const [r0, c0, r1, c1, mass] of d.moves) {
    const r = ((1 - t) * r0 + t * r1) * S + S / 2 - 0.5;
    const c = ((1 - t) * c0 + t * c1) * S + S / 2 - 0.5;
    // Splat the mass over an S × S footprint so it looks like a pixel of ink.
    for (let dr = -S / 2; dr < S / 2; dr++) {
      for (let dc = -S / 2; dc < S / 2; dc++) {
        const rr = r + dr + 0.5, cc = c + dc + 0.5;
        const i0 = Math.floor(rr), j0 = Math.floor(cc);
        const fr = rr - i0, fc = cc - j0;
        const put = (i, j, wgt) => { if (i >= 0 && j >= 0 && i < N && j < N) acc[i * N + j] += mass * wgt; };
        put(i0, j0, (1 - fr) * (1 - fc));
        put(i0 + 1, j0, fr * (1 - fc));
        put(i0, j0 + 1, (1 - fr) * fc);
        put(i0 + 1, j0 + 1, fr * fc);
      }
    }
  }
  // A light blur hides the seams between splats, and a high percentile instead of the maximum keeps a few
  // crowded pixels from washing out the rest.
  const blur = new Float32Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      let s = 0, n = 0;
      for (let di = -2; di <= 2; di++) {
        for (let dj = -2; dj <= 2; dj++) {
          const ii = i + di, jj = j + dj;
          if (ii >= 0 && jj >= 0 && ii < N && jj < N) { s += acc[ii * N + jj]; n++; }
        }
      }
      blur[i * N + j] = s / n;
    }
  }
  acc.set(blur);
  const sorted = Array.from(acc).filter((v) => v > 0).sort((a, b) => a - b);
  const max = sorted[Math.floor(sorted.length * 0.97)] || 1;
  const canvas = $("ot-canvas");
  canvas.width = canvas.height = N;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(N, N);
  const ink = hexRgb(T.ink), paper = hexRgb(T.surface);
  for (let i = 0; i < N * N; i++) {
    const v = Math.min(1, (acc[i] / max) * 1.15);
    for (let k = 0; k < 3; k++) img.data[4 * i + k] = paper[k] + (ink[k] - paper[k]) * v;
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawPotentials() {
  const d = ot.data;
  const vals = [...d.phi, ...d.psi].filter((v) => v !== null);
  const lo = Math.min(...vals), hi = Math.max(...vals);
  const az = hexRgb(T.az), gar = hexRgb(T.gar), paper = hexRgb(T.surface);
  for (const [id, arr] of [["phi", d.phi], ["psi", d.psi]]) {
    const canvas = $(id);
    canvas.width = canvas.height = 28;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(28, 28);
    arr.forEach((v, i) => {
      let col = paper;
      if (v !== null) {
        // Diverging: garnet for low potential, azurite for high, through the paper colour.
        const s = (v - lo) / (hi - lo || 1);
        const tgt = s < 0.5 ? gar : az;
        const amt = Math.abs(s - 0.5) * 2 * 0.9 + 0.1;
        col = paper.map((p, k) => p + (tgt[k] - p) * amt);
      }
      for (let k = 0; k < 3; k++) img.data[4 * i + k] = col[k];
      img.data[4 * i + 3] = 255;
    });
    ctx.putImageData(img, 0, 0);
  }
}

// ---------------------------------------------------------------------------------------------- SVM

const sv = { points: [], labels: [], data: null };

function seedPoints() {
  // Two interleaved crescents, so a straight line can't separate them but a Gaussian kernel can.
  sv.points = [];
  sv.labels = [];
  const rnd = () => (Math.random() + Math.random() + Math.random() - 1.5) * 0.06;
  for (let i = 0; i < 22; i++) {
    const a = Math.PI * (i / 21);
    sv.points.push([0.36 + 0.24 * Math.cos(a) + rnd(), 0.42 + 0.22 * Math.sin(a) + rnd()]);
    sv.labels.push(1);
    sv.points.push([0.6 - 0.24 * Math.cos(a) + rnd(), 0.6 - 0.22 * Math.sin(a) + rnd()]);
    sv.labels.push(-1);
  }
}

const svmC = () => 10 ** Number($("svm-c").value);
const svmG = () => 10 ** Number($("svm-g").value);

const solveSVM = latest("svm", (d) => {
  sv.data = d;
  drawSVM();
  if (d.error) {
    $("svm-stats").textContent = `To train, ${d.error}.`;
    return;
  }
  $("svm-stats").textContent = `${d.iterations} interior-point iterations (${(d.seconds * 1000).toFixed(0)} ms). ${d.support.length} of ${sv.points.length} points are support vectors, ${d.margin.length} of them exactly on the margin. Offset ${formatNumber(d.bias, 4)}, read off the dual price of yᵀα = 0. Training accuracy ${(d.train_accuracy * 100).toFixed(0)}%.`;
});

function trainSVM() {
  $("svm-c-out").textContent = formatNumber(svmC(), 3);
  $("svm-g-out").textContent = formatNumber(svmG(), 3);
  $("gamma-row").hidden = $("svm-kernel").value !== "rbf";
  solveSVM({ points: sv.points, labels: sv.labels, kind: $("svm-kernel").value, C: svmC(), gamma: svmG() });
}
const trainSoon = debounce(trainSVM, 60);

function drawSVM() {
  const canvas = $("svm-canvas");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const d = sv.data;
  const X = (x) => x * w, Y = (y) => (1 - y) * h;
  if (d && !d.error) {
    const g = d.grid;
    const cw = w / (g - 1), ch = h / (g - 1);
    // Tint each cell by the side of the boundary it is on.
    for (let i = 0; i < g; i++) {
      for (let j = 0; j < g; j++) {
        const v = d.values[i * g + j];
        ctx.fillStyle = v >= 0 ? T.azSoft : T.garSoft;
        ctx.globalAlpha = Math.min(0.85, 0.25 + Math.abs(v) * 0.35);
        ctx.fillRect(X(j / (g - 1)) - cw / 2, Y(i / (g - 1)) - ch / 2, cw + 1, ch + 1);
      }
    }
    ctx.globalAlpha = 1;
    contour(ctx, d, 0, T.ink, [], 2, X, Y);
    contour(ctx, d, 1, T.az, [5, 4], 1.2, X, Y);
    contour(ctx, d, -1, T.gar, [5, 4], 1.2, X, Y);
  }
  const support = new Set(d && !d.error ? d.support : []);
  const margin = new Set(d && !d.error ? d.margin : []);
  sv.points.forEach(([x, y], i) => {
    const blue = sv.labels[i] > 0;
    ctx.fillStyle = blue ? T.az : T.gar;
    ctx.beginPath();
    if (blue) ctx.arc(X(x), Y(y), 4.5, 0, 2 * Math.PI);
    else ctx.rect(X(x) - 4, Y(y) - 4, 8, 8);
    ctx.fill();
    if (support.has(i)) {
      ctx.strokeStyle = T.ink;
      ctx.lineWidth = margin.has(i) ? 2 : 1;
      ctx.beginPath();
      ctx.arc(X(x), Y(y), 9, 0, 2 * Math.PI);
      ctx.stroke();
    }
  });
}

/** Marching squares on the decision grid for the level f = level. */
function contour(ctx, d, level, color, dash, width, X, Y) {
  const g = d.grid;
  const v = (i, j) => d.values[i * g + j] - level;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  const at = (i0, j0, i1, j1) => {
    const a = v(i0, j0), b = v(i1, j1);
    const t = a / (a - b);
    const ii = i0 + (i1 - i0) * t, jj = j0 + (j1 - j0) * t;
    return [X(jj / (g - 1)), Y(ii / (g - 1))];
  };
  for (let i = 0; i < g - 1; i++) {
    for (let j = 0; j < g - 1; j++) {
      const pts = [];
      const edges = [[i, j, i, j + 1], [i, j + 1, i + 1, j + 1], [i + 1, j + 1, i + 1, j], [i + 1, j, i, j]];
      for (const [a, b, c, e] of edges) if ((v(a, b) > 0) !== (v(c, e) > 0)) pts.push(at(a, b, c, e));
      for (let k = 0; k + 1 < pts.length; k += 2) {
        ctx.moveTo(...pts[k]);
        ctx.lineTo(...pts[k + 1]);
      }
    }
  }
  ctx.stroke();
  ctx.setLineDash([]);
}

function initSVM() {
  seedPoints();
  const canvas = $("svm-canvas");
  canvas.addEventListener("click", (e) => {
    const r = canvas.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width, y = 1 - (e.clientY - r.top) / r.height;
    const chosen = Number(document.querySelector('input[name="cls"]:checked').value);
    sv.points.push([x, y]);
    sv.labels.push(e.shiftKey ? -chosen : chosen);
    drawSVM();
    trainSoon();
  });
  for (const id of ["svm-kernel", "svm-c", "svm-g"]) $(id).addEventListener("input", trainSoon);
  $("svm-reset").addEventListener("click", () => {
    seedPoints();
    trainSVM();
  });
  $("svm-clear").addEventListener("click", () => {
    sv.points = [];
    sv.labels = [];
    sv.data = null;
    drawSVM();
    $("svm-stats").textContent = "Click to place points of both colours.";
  });
}

function svmTable(m) {
  $("svm-caption").textContent = `Against libsvm (scikit-learn's SVC) on the Wisconsin breast-cancer data: ${m.train} training and ${m.test} test patients, 30 features each`;
  $("svm-table").tBodies[0].replaceChildren(
    ...m.rows.map((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${r.kernel === "rbf" ? "Gaussian" : "linear"}, C = ${r.C}</td><td class="num">${r.iterations}</td><td class="num">${r.dual.toFixed(6)}</td><td class="num">${r.libsvm_dual.toFixed(6)}</td>
        <td class="num">${sci(r.max_decision_diff)}</td><td class="num">${(r.accuracy * 100).toFixed(1)}% (libsvm ${(r.libsvm_accuracy * 100).toFixed(1)}%)</td><td class="num">${r.support} (libsvm ${r.libsvm_support})</td>`;
      return tr;
    }),
  );
}

// ---------------------------------------------------------------------------------------------- start

initPlate();
initEditor();
initSVM();
$("km-n").addEventListener("input", () => {
  $("km-n-out").textContent = $("km-n").value;
  runKM({ n: Number($("km-n").value) });
});
$("ot-t").addEventListener("input", () => {
  ot.t = Number($("ot-t").value);
  $("ot-t-out").textContent = ot.t.toFixed(2);
  drawOT();
});

metricsP.then((m) => {
  kmScale = m.klee_minty;
  randRows = m.random;
  drawKM();
  drawRandom();
  randomTable(m.random);
  svmTable(m.svm);
  const big = m.random[m.random.length - 1];
  $("rand-text").textContent += ` Bland's rule never cycles but is slow: it already needs about ${formatNumber(m.random.find((r) => r.m === 160)?.bland?.mean ?? 0, 2)} pivots at 160 × 320, so it was left out above that. At ${big.m} × ${big.n} the largest-coefficient rule takes ${formatNumber(big.dantzig.mean, 4)}, steepest edge ${formatNumber(big.steepest.mean, 4)}, and the interior-point method ${formatNumber(big.ipm.mean, 3)} iterations. Its iteration count barely moves while the problem grows 64-fold.`;
  if (!gapHistory) drawGap(m.diet.ipm.history);
}).catch((e) => console.error(e));

digitsP.then((d) => {
  ot.digits = d.digits;
  buildPickers();
}).catch((e) => console.error(e));

ready.then(async () => {
  $("lp-run").disabled = false;
  loadSpecimen({ key: plate.key });
  const f = await runtime.call("foods");
  diet.names = f.foods.map((x) => x.name);
  solveDiet({ exclude: [] });
  solveText({ text: $("lp-text").value, rule: $("lp-rule").value });
  runKM({ n: Number($("km-n").value) });
  await digitsP;
  runOT();
  trainSVM();
}).catch((e) => console.error(e));

const redraw = debounce(() => {
  drawPlate();
  if (gapHistory) drawGap(gapHistory);
  drawKM();
  drawRandom();
  drawSVM();
}, 120);
window.addEventListener("resize", redraw);
onThemeChange(() => {
  T = theme();
  redraw();
  drawOT();
  if (ot.data) drawPotentials();
  if (ot.digits.length) buildPickers();
});
