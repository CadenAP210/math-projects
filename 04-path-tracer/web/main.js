import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, fitCanvas, formatNumber, onThemeChange } from "../../shared/ui.js";

const MODULES = ["__init__.py", "bvh.py", "camera.py", "geometry.py", "image.py", "render.py", "sampling.py", "scene.py", "scenes.py"];
const files = [
  ...MODULES.map((m) => ({ url: `../tracer/${m}`, path: `tracer/${m}` })),
  { url: "./__init__.py", path: "web/__init__.py" },
  { url: "./bridge.py", path: "web/bridge.py" },
];

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (text) => onStatus(text) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab, with the path tracer loaded.");

const SCENES = {
  cornell: {
    title: "Cornell box",
    note:
      "The standard test scene of rendering: white blocks between a red and a green wall, lit by one small panel in the ceiling. Every bit of red on the left block arrived by bouncing off the red wall. Try uniform sampling first, then cosine-weighted, then aiming at the light, and watch each new line on the chart land lower.",
  },
  panel: {
    title: "Light panel",
    note:
      "The same room, but the whole ceiling glows. Now aiming at the light is the worst choice: points near the ceiling see it up close, and the 1/r² in the light-sampling weight throws bright speckles. Cosine-weighted sampling is better here. MIS weights each path toward whichever strategy is good for it, and beats both.",
  },
  glass: {
    title: "Glass and mirror",
    note:
      "A glass sphere and a mirror sphere. At the glass, each path reflects with the probability the Fresnel equations give, and otherwise bends by Snell's law. The bright spot on the floor is a caustic: light focused by the sphere. Caustics are found only by paths that happen to pass through the glass to the light, so they clear up last.",
  },
  focus: {
    title: "Depth of field",
    focusable: true,
    note:
      "The glass scene through a thin lens. Each ray leaves from a random point on the lens and aims at where the pinhole ray would cross the plane of focus, so things on that plane stay sharp and everything else blurs. Click anything in the picture to focus on it.",
  },
  furnace: {
    title: "White furnace",
    meanLabel: "Average radiance (should be 1)",
    note:
      "Shapes that absorb nothing, inside a sky of radiance 1 in every direction. Whatever light comes in must go out, so the whole picture should be exactly as bright as the sky and the shapes should vanish. Turn off Russian roulette and it is exactly 1 at every pixel. A missing cosine or pdf factor would show at once.",
  },
};

const ESTIMATOR_NAMES = {
  uniform: "Uniform",
  cosine: "Cosine-weighted",
  light: "Aiming at the light",
  mis: "MIS",
};
const ESTIMATOR_COLORS = { uniform: "--stone", cosine: "--red", light: "--blue", mis: "--green" };

const state = {
  scene: "cornell",
  estimator: "mis",
  size: 96,
  roulette: true,
  running: true,
  token: 0,
  history: {}, // scene -> estimator -> [[N, variance of the mean]]
};

/* Rendering loop: one pass per call so the tab stays responsive and the picture sharpens visibly. */

async function start() {
  const token = ++state.token;
  const cfg = SCENES[state.scene];
  $("scene-title").textContent = cfg.title;
  $("note").textContent = cfg.note;
  $("hint").hidden = !cfg.focusable;
  $("render").classList.toggle("focusable", Boolean(cfg.focusable));
  $("mean-label").textContent = cfg.meanLabel || "Average radiance";
  for (const tab of document.querySelectorAll("[data-scene]")) {
    tab.setAttribute("aria-selected", String(tab.dataset.scene === state.scene));
  }
  resetReadout();
  const sceneHistory = (state.history[state.scene] ||= {});
  sceneHistory[state.estimator] = [];
  drawChart();
  await runtime.call("load", {
    scene: state.scene,
    size: state.size,
    estimator: state.estimator,
    roulette: state.roulette,
  });
  if (token !== state.token) return;
  loop(token);
}

async function loop(token) {
  while (token === state.token) {
    if (!state.running) {
      await new Promise((resolve) => (state.resume = resolve));
      continue;
    }
    const out = await runtime.call("sample", { passes: 1 });
    if (token !== state.token) return;
    show(out);
  }
}

function show(out) {
  const canvas = $("render");
  if (canvas.width !== state.size) {
    canvas.width = state.size;
    canvas.height = state.size;
  }
  const bytes = Uint8ClampedArray.from(atob(out.image), (c) => c.charCodeAt(0));
  canvas.getContext("2d").putImageData(new ImageData(bytes, state.size, state.size), 0, 0);
  $("count").textContent = out.samples.toLocaleString();
  const mean = out.mean.reduce((a, b) => a + b, 0) / 3;
  $("mean").textContent = formatNumber(mean, 5);
  if (out.variance_of_mean !== null) {
    $("noise").textContent = `± ${formatNumber(Math.sqrt(out.variance_of_mean), 3)}`;
    $("per-sample").textContent = formatNumber(out.per_sample_variance, 3);
    const line = state.history[state.scene][state.estimator];
    line.push([out.samples, out.variance_of_mean]);
    drawChart();
  }
}

function resetReadout() {
  $("count").textContent = "0";
  for (const id of ["noise", "per-sample", "mean"]) $(id).textContent = "—";
}

/* The chart: variance of the image against N, log-log, one line per estimator tried on this scene. */

function drawChart() {
  const canvas = $("chart");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const lines = Object.entries(state.history[state.scene] || {}).filter(([, pts]) => pts.length > 0);
  const pad = { left: 64, right: 16, top: 14, bottom: 40 };
  const ink = cssColor("--ink");
  const soft = cssColor("--ink-soft");
  const rule = cssColor("--rule");
  ctx.font = `13px ${cssColor("--font-label")}`;
  const all = lines.flatMap(([, pts]) => pts);
  const maxN = Math.max(64, ...all.map((p) => p[0]));
  const ys = all.map((p) => p[1]).filter((v) => v > 0);
  let yMax = ys.length ? Math.max(...ys) : 1;
  let yMin = ys.length ? Math.min(...ys) : 1e-3;
  yMax = 10 ** Math.ceil(Math.log10(yMax));
  yMin = 10 ** Math.floor(Math.log10(Math.min(yMin, yMax / 100)));
  const X = (n) => pad.left + (Math.log10(n) / Math.log10(maxN)) * (width - pad.left - pad.right);
  const Y = (v) =>
    pad.top + ((Math.log10(yMax) - Math.log10(v)) / (Math.log10(yMax) - Math.log10(yMin))) * (height - pad.top - pad.bottom);

  // Axes and decade grid.
  ctx.strokeStyle = rule;
  ctx.fillStyle = soft;
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let e = Math.log10(yMin); e <= Math.log10(yMax) + 1e-9; e++) {
    const y = Y(10 ** e);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(`10${superscript(Math.round(e))}`, pad.left - 8, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let n = 1; n <= maxN; n *= 4) ctx.fillText(String(n), X(n), height - pad.bottom + 8);
  ctx.fillText("samples per pixel, N", (pad.left + width - pad.right) / 2, height - 18);

  if (!lines.length) return;
  // The 1/N guide, through the first point of the highest line.
  const first = lines.map(([, pts]) => pts[0]).sort((a, b) => b[1] * b[0] - a[1] * a[0])[0];
  const c = first[0] * first[1];
  ctx.setLineDash([2, 4]);
  ctx.strokeStyle = ink;
  ctx.beginPath();
  ctx.moveTo(X(1), Y(c));
  ctx.lineTo(X(maxN), Y(c / maxN));
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  const labels = [];
  for (const [name, pts] of lines) {
    const colour = cssColor(ESTIMATOR_COLORS[name]);
    ctx.strokeStyle = colour;
    ctx.lineWidth = name === state.estimator ? 2.4 : 1.5;
    ctx.beginPath();
    pts.forEach(([n, v], i) => (i ? ctx.lineTo(X(n), Y(v)) : ctx.moveTo(X(n), Y(v))));
    ctx.stroke();
    const [n, v] = pts[pts.length - 1];
    const label = ESTIMATOR_NAMES[name];
    labels.push({ label, colour, x: Math.min(X(n) + 6, width - pad.right - ctx.measureText(label).width), y: Y(v) - 4 });
  }
  // Lines that end close together would print their names on top of each other: push them apart.
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 16);
  for (const { label, colour, x, y } of labels) {
    ctx.fillStyle = colour;
    ctx.fillText(label, x, y);
  }
}

function superscript(n) {
  const map = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  return String(n)
    .split("")
    .map((ch) => map[ch])
    .join("");
}

/* Controls */

for (const tab of document.querySelectorAll("[data-scene]")) {
  tab.addEventListener("click", () => {
    state.scene = tab.dataset.scene;
    start();
  });
}

for (const radio of document.querySelectorAll("input[name=estimator]")) {
  radio.addEventListener("change", () => {
    state.estimator = radio.value;
    start();
  });
}

$("roulette").addEventListener("change", (e) => {
  state.roulette = e.target.checked;
  state.history[state.scene] = {};
  start();
});

$("size").addEventListener("change", (e) => {
  state.size = Number(e.target.value);
  state.history = {};
  start();
});

$("restart").addEventListener("click", start);

$("pause").addEventListener("click", () => {
  state.running = !state.running;
  $("pause").textContent = state.running ? "Pause" : "Resume";
  if (state.running && state.resume) state.resume();
});

$("render").addEventListener("click", async (e) => {
  if (!SCENES[state.scene].focusable) return;
  const box = e.currentTarget.getBoundingClientRect();
  const token = ++state.token; // stop the running loop while the lens refocuses
  const out = await runtime.call("focus", {
    x: (e.clientX - box.left) / box.width,
    y: (e.clientY - box.top) / box.height,
  });
  if (token !== state.token) return;
  $("hint").textContent = `Focused ${formatNumber(out.focus_distance, 3)} m from the lens. Click elsewhere to refocus.`;
  resetReadout();
  state.history[state.scene][state.estimator] = [];
  loop(token);
});

window.addEventListener("resize", drawChart);
onThemeChange(drawChart);
start();
