import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, fitCanvas, formatNumber, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";
import { Camera, drawPlate, pick, pose } from "./render.js";

const MODULES = ["__init__.py", "body.py", "collision.py", "convex.py", "gjk.py", "integrators.py", "joints.py", "quat.py", "scenes.py", "world.py"];
const files = [
  ...MODULES.map((m) => ({ url: `../rigid/${m}`, path: `rigid/${m}` })),
  { url: "./__init__.py", path: "web/__init__.py" },
  { url: "./bridge.py", path: "web/bridge.py" },
];

const $ = (id) => document.getElementById(id);
const status = $("runtime");
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (text) => onStatus(text) });
onStatus = trackRuntime(runtime, status, "Python is running in this tab, with the physics engine loaded.");

/* The browser runs the engine at 60 steps a second where the analysis uses 120: Python in
 * WebAssembly is about twice as slow, and every scene here stays stable at 1/60 s. The
 * cradle needs short steps (a bounce must not overshoot the gap between balls) and the
 * tumbling box keeps its 1/240 s. */
const SCENES = {
  pyramid: {
    title: "Pyramid of ten blocks",
    options: { levels: 4, dt: 1 / 60 },
    camera: { center: [0, 1.9, 0], height: 5.2 },
    note:
      "Ten blocks at rest, held up by nearly ninety contact points. Nothing should move, and nothing does, because every step the solver finds the impulses that cancel gravity at each contact. Drop the solver iterations to 1 or 2 and it can't finish that job: the pile softens and creeps.",
  },
  tower: {
    title: "Tower of eight blocks",
    options: { height: 8, dt: 1 / 60, iterations: 30 },
    camera: { center: [0, 4.1, 0], height: 9.6 },
    note:
      "A single column is the hardest stack for an iterative solver: the weight of every block above has to be passed down, contact by contact, before the bottom one knows how hard to push. Turn off warm starting and the tower trembles. Lower the iterations too and it falls.",
  },
  cradle: {
    title: "Newton's cradle",
    options: { dt: 1 / 240, gap: 0.01 },
    stepsPerFrame: 4,
    camera: { center: [0.42, 0.4, 0], height: 1.75, pitch: 0.12 },
    note:
      "Five steel-like balls (restitution 1) hung from pairs of strings, which are distance joints. The first ball's momentum crosses the row one contact per time step and leaves by the last ball. Over many swings the balls drift toward moving together, as a real cradle does.",
  },
  dominoes: {
    title: "Twelve dominoes",
    options: { count: 12, dt: 1 / 60 },
    camera: { center: [3.4, 1.25, 0], height: 4.4 },
    note:
      "The first domino starts turning about its front edge, as if nudged. Each falls onto the next through a corner-to-face contact with friction. Fling one sideways out of the line and watch the chain stop there.",
  },
  bridge: {
    title: "Rope bridge",
    options: { dt: 1 / 60 },
    camera: { center: [0, 2.0, 0], height: 6.2 },
    note:
      "Twelve planks joined end to end by hinges, each hinge five constraint rows: three that pin a shared point and two that keep the axes lined up. Three crates land on it. Throw more and the deck sags further but holds.",
  },
  polyhedra: {
    title: "A heap of polyhedra",
    options: { count: 12, dt: 1 / 60 },
    camera: { center: [0, 1.4, 0], height: 4.2, pitch: 0.3 },
    throwsPolyhedra: true,
    note:
      "Tetrahedra, octahedra, icosahedra and prisms, given only as lists of corner points. None of them has a hand-written collision routine: GJK finds the gap between any two convex shapes, EPA finds how deep they overlap, and the faces they meet on are clipped against each other so each shape can come to rest flat on a face.",
  },
  spin: {
    title: "Tumbling box in zero gravity",
    options: {},
    stepsPerFrame: 4,
    camera: { center: [0, 2, 0], height: 3.2, pitch: 0.3, yaw: 0.5 },
    noThrow: true,
    note:
      "A box spun about its middle axis, with a tiny wobble. It turns over again and again: the tennis-racket theorem. The spin term ω × Iω is integrated with the implicit midpoint rule, which keeps the energy exact. Switch to explicit Euler to watch it gain energy, or backward Euler to watch it lose it.",
  },
};

const HINT_THROW = "Drag a body to fling it. Click empty space to throw a ball at that spot.";
const HINT_FLING = "Drag the box to give it a spin.";
const HINT_POLY = "Drag a shape to fling it. Click empty space to throw another polyhedron.";
const FRAMES_PER_CALL = 6;
const BUFFER_TARGET = 10;
const SNAPSHOT_EVERY = 0.12; // seconds of simulated time between exposures
const EXPOSURES = 8;
const GHOSTS = 6;
const FLING_GAIN = 3.5; // m/s of velocity change per metre dragged
const FLING_MAX = 14;
const THROW_SPEED = 11;

const plate = $("plate");
const filmstrip = $("filmstrip");
const film = [];
for (let i = 0; i < EXPOSURES; i++) {
  const li = document.createElement("li");
  const canvas = document.createElement("canvas");
  const label = document.createElement("span");
  label.textContent = String(i + 1);
  li.append(canvas, label);
  filmstrip.append(li);
  film.push(canvas);
}

const state = {
  name: null,
  scene: null, // {bodies, joints, dt}
  camera: null,
  generation: 0,
  buffer: [],
  frame: null,
  time: 0,
  playing: !prefersReducedMotion(),
  inflight: false,
  accumulator: 0,
  last: 0,
  exposures: [],
  lastExposure: -Infinity,
  energy0: null,
  speed: 1,
  spin: [],
  drag: null,
};

function config() {
  return SCENES[state.name];
}

function frameTime() {
  return state.scene.dt * (config().stepsPerFrame || 1);
}

/* Loading and stepping */

async function load(name) {
  const generation = ++state.generation;
  state.name = name;
  for (const tab of document.querySelectorAll("[data-scene]")) {
    tab.setAttribute("aria-selected", String(tab.dataset.scene === name));
    tab.tabIndex = tab.dataset.scene === name ? 0 : -1;
  }
  const cfg = config();
  $("scene-title").textContent = cfg.title;
  $("scene-note").textContent = cfg.note;
  $("hint").textContent = cfg.noThrow ? HINT_FLING : cfg.throwsPolyhedra ? HINT_POLY : HINT_THROW;
  for (const el of document.querySelectorAll(".gyro-only")) el.hidden = name !== "spin";
  try {
    const result = await runtime.call("load", { scene: name, options: cfg.options });
    if (generation !== state.generation) return;
    state.scene = { bodies: result.bodies, joints: result.joints, dt: result.dt };
    state.camera = new Camera(cfg.camera);
    state.buffer = [];
    state.frame = result.frame;
    state.time = 0;
    state.exposures = [];
    state.lastExposure = -Infinity;
    state.energy0 = result.stats.kinetic + result.stats.potential;
    state.spin = [];
    state.accumulator = 0;
    $("iterations").value = result.iterations;
    $("iterations-out").textContent = result.iterations;
    $("warm").checked = result.warm_start;
    if (name === "spin") await runtime.call("settings", { gyro: $("gyro").value });
    showStats(result.stats, null);
    draw();
    pump();
  } catch (err) {
    status.dataset.state = "failed";
    status.textContent = `The scene didn't load: ${err.message}`;
  }
}

async function pump() {
  if (state.inflight || !state.scene || state.buffer.length >= BUFFER_TARGET) return;
  if (!state.playing && state.buffer.length > 0) return;
  state.inflight = true;
  const generation = state.generation;
  try {
    const batch = state.playing ? FRAMES_PER_CALL : 1;
    const result = await runtime.call("advance", { frames: batch, steps_per_frame: config().stepsPerFrame || 1 });
    if (generation === state.generation) {
      const t0 = result.stats.time - (result.frames.length - 1) * frameTime();
      result.frames.forEach((frame, k) => state.buffer.push({ frame, time: t0 + k * frameTime() }));
      if (result.stats.spin) state.spin.push([result.stats.time, ...result.stats.spin]);
      showStats(result.stats, result.ms_per_step);
    }
  } catch (err) {
    status.dataset.state = "failed";
    status.textContent = `The engine stopped: ${err.message}`;
    state.playing = false;
  } finally {
    state.inflight = false;
  }
  if (state.playing) pump();
}

function advanceTo(entry) {
  state.frame = entry.frame;
  state.time = entry.time;
  if (state.time - state.lastExposure >= SNAPSHOT_EVERY - 1e-9) {
    state.exposures.push(entry.frame);
    if (state.exposures.length > EXPOSURES) state.exposures.shift();
    state.lastExposure = state.time;
    drawFilm();
  }
}

function tick(now) {
  const elapsed = Math.min(0.1, (now - (state.last || now)) / 1000);
  state.last = now;
  if (state.playing && state.scene) {
    const h = frameTime();
    state.accumulator += elapsed;
    let simulated = 0;
    while (state.accumulator >= h && state.buffer.length) {
      advanceTo(state.buffer.shift());
      state.accumulator -= h;
      simulated += h;
    }
    // When the engine can't keep up, slow down rather than build a debt to catch up on.
    if (!state.buffer.length) state.accumulator = Math.min(state.accumulator, h);
    if (elapsed > 0) state.speed = 0.95 * state.speed + 0.05 * (simulated / elapsed);
    pump();
    draw();
  }
  requestAnimationFrame(tick);
}

/* Drawing */

function draw() {
  if (!state.scene) return;
  const { ctx, width, height } = fitCanvas(plate);
  state.camera.resize(width, height);
  const ghosts = $("strobe").checked ? state.exposures.slice(-GHOSTS - 1, -1) : [];
  drawPlate(ctx, state.camera, state.scene, state.frame, { ghosts, drag: state.drag && dragArrow() });
  $("clock").textContent = `${state.time.toFixed(2)} s`;
  if (state.name === "spin") drawSpin();
}

function drawFilm() {
  const thumbs = film.slice(EXPOSURES - state.exposures.length);
  thumbs.forEach((canvas, k) => {
    const { ctx, width, height } = fitCanvas(canvas);
    const camera = new Camera(config().camera);
    camera.resize(width, height);
    drawPlate(ctx, camera, state.scene, state.exposures[k], { labels: false });
  });
  for (const canvas of film.slice(0, EXPOSURES - state.exposures.length)) {
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.clearRect(0, 0, width, height);
  }
}

function drawSpin() {
  const canvas = $("spin");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const data = state.spin;
  const ink = cssColor("--ink");
  const soft = cssColor("--ink-soft");
  const rule = cssColor("--rule");
  const pad = { l: 36, r: 12, t: 12, b: 24 };
  const span = 20;
  const tEnd = Math.max(span, state.time);
  const tStart = tEnd - span;
  const limit = 6;
  const x = (t) => pad.l + ((t - tStart) / span) * (width - pad.l - pad.r);
  const y = (w) => pad.t + ((limit - w) / (2 * limit)) * (height - pad.t - pad.b);
  ctx.strokeStyle = rule;
  ctx.lineWidth = 1;
  ctx.font = "500 12px 'Barlow Condensed', sans-serif";
  ctx.fillStyle = soft;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const w of [-5, 0, 5]) {
    ctx.beginPath();
    ctx.moveTo(pad.l, y(w));
    ctx.lineTo(width - pad.r, y(w));
    ctx.stroke();
    ctx.fillText(String(w).replace("-", "−"), pad.l - 6, y(w));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let t = Math.ceil(tStart / 5) * 5; t <= tEnd; t += 5) ctx.fillText(`${t} s`, x(t), height - pad.b + 6);
  const visible = data.filter((d) => d[0] <= state.time && d[0] >= tStart);
  [1, 3, 2].forEach((axis) => {
    ctx.strokeStyle = axis === 2 ? ink : soft;
    ctx.lineWidth = axis === 2 ? 2 : 1;
    ctx.setLineDash(axis === 3 ? [4, 3] : []);
    ctx.beginPath();
    visible.forEach((d, i) => (i ? ctx.lineTo(x(d[0]), y(d[axis])) : ctx.moveTo(x(d[0]), y(d[axis]))));
    ctx.stroke();
  });
  ctx.setLineDash([]);
}

function showStats(stats, msPerStep) {
  const energy = stats.kinetic + stats.potential;
  if (state.energy0 === null) state.energy0 = energy; // a poke starts a new baseline
  const scale = Math.max(Math.abs(state.energy0), stats.kinetic, 1e-9);
  const change = (100 * (energy - state.energy0)) / scale;
  // Below 0.001% the change is rounding error; show it as zero rather than as 3e−13%.
  const size = Math.abs(change);
  $("r-energy").textContent =
    size < 1e-3 ? "0.000%" : `${change > 0 ? "+" : "−"}${size < 10 ? size.toFixed(3) : formatNumber(size, 3)}%`;
  $("r-momentum").textContent = `${formatNumber(Math.hypot(...stats.momentum), 3)} kg·m/s`;
  $("r-contacts").textContent = String(stats.contacts);
  if (msPerStep !== null) $("r-cost").textContent = `${msPerStep.toFixed(1)} ms`;
  const speed = $("r-speed");
  if (!state.playing) {
    speed.textContent = "Paused";
    speed.classList.remove("slow");
  } else {
    const s = Math.min(1, state.speed);
    speed.textContent = s > 0.97 ? "Real time" : `${s.toFixed(2)}× real time`;
    speed.classList.toggle("slow", s <= 0.97);
  }
}

/* Interaction: fling a body, or throw a ball */

function pointer(event) {
  const rect = plate.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

function dragArrow() {
  const { body } = state.drag;
  const p = pose(state.frame, body).p;
  const anchor = state.camera.project(p.map((v, i) => v + state.drag.offset[i]));
  return { from: [anchor[0], anchor[1]], to: state.drag.to };
}

plate.addEventListener("pointerdown", (event) => {
  if (!state.scene) return;
  const [x, y] = pointer(event);
  const body = pick(state.camera, state.scene, state.frame, x, y);
  if (body < 0) {
    if (!config().noThrow) throwBall(x, y);
    return;
  }
  const p = pose(state.frame, body).p;
  const grab = state.camera.unproject(x, y, p[2]);
  state.drag = { body, offset: grab.map((v, i) => v - p[i]), to: [x, y] };
  plate.setPointerCapture(event.pointerId);
  plate.classList.add("grabbing");
  draw();
});

plate.addEventListener("pointermove", (event) => {
  if (!state.drag) return;
  state.drag.to = pointer(event);
  if (!state.playing) draw();
});

plate.addEventListener("pointerup", async (event) => {
  if (!state.drag) return;
  const { body, offset } = state.drag;
  state.drag = null;
  plate.classList.remove("grabbing");
  const p = pose(state.frame, body).p;
  const from = p.map((v, i) => v + offset[i]);
  const [x, y] = pointer(event);
  const to = state.camera.unproject(x, y, from[2]);
  let dv = [to[0] - from[0], to[1] - from[1], 0].map((v) => v * FLING_GAIN);
  const size = Math.hypot(...dv);
  if (size < 0.05) return draw();
  if (size > FLING_MAX) dv = dv.map((v) => (v * FLING_MAX) / size);
  const mass = state.scene.bodies[body].mass;
  await poke("fling", { index: body, point: from, impulse: dv.map((v) => v * mass) });
});

plate.addEventListener("pointercancel", () => {
  state.drag = null;
  plate.classList.remove("grabbing");
});

async function throwBall(x, y) {
  const target = state.camera.unproject(x, y, 0);
  const left = state.camera.unproject(0, state.camera.heightPx * 0.3, 0);
  const origin = [left[0] - 0.5, Math.max(target[1], 0.5) + 1.2, 0];
  const dx = target.map((v, i) => v - origin[i]);
  const time = Math.hypot(...dx) / THROW_SPEED;
  // Aim so that gravity bends the throw onto the target: v = dx/T + g T / 2 upward.
  const velocity = [dx[0] / time, dx[1] / time + 0.5 * 9.81 * time, 0];
  const result = await poke("throw", { origin, velocity, polyhedron: Boolean(config().throwsPolyhedra) });
  if (result) state.scene.bodies[result.index] = result.body;
}

async function poke(fn, args) {
  const generation = state.generation;
  // The engine is a few frames ahead of the picture. Act on the latest state and drop the
  // frames computed without the poke, so the result shows straight away.
  const result = await runtime.call(fn, args);
  if (generation !== state.generation) return null;
  state.buffer = [];
  state.energy0 = null;
  if (!state.playing) {
    await stepOnce();
  }
  return result;
}

async function stepOnce() {
  if (state.buffer.length) {
    // Frames the engine already computed come first, so the picture never skips.
    advanceTo(state.buffer.shift());
    return draw();
  }
  const generation = state.generation;
  const result = await runtime.call("advance", { frames: 1, steps_per_frame: config().stepsPerFrame || 1 });
  if (generation !== state.generation) return;
  advanceTo({ frame: result.frames[0], time: result.stats.time });
  if (state.energy0 === null) state.energy0 = result.stats.kinetic + result.stats.potential;
  if (result.stats.spin) state.spin.push([result.stats.time, ...result.stats.spin]);
  showStats(result.stats, result.ms_per_step);
  draw();
}

/* Controls */

function setPlaying(playing) {
  state.playing = playing;
  $("play").textContent = playing ? "Pause" : "Play";
  $("step").disabled = playing;
  state.last = 0;
  if (playing) {
    pump();
  } else {
    $("r-speed").textContent = "Paused";
    $("r-speed").classList.remove("slow");
  }
}

$("play").addEventListener("click", () => setPlaying(!state.playing));

$("step").addEventListener("click", () => stepOnce());
$("reset").addEventListener("click", () => load(state.name));

$("iterations").addEventListener("input", (event) => {
  $("iterations-out").textContent = event.target.value;
  runtime.call("settings", { iterations: Number(event.target.value) });
});
$("warm").addEventListener("change", (event) => runtime.call("settings", { warm_start: event.target.checked }));
$("strobe").addEventListener("change", () => draw());
$("gyro").addEventListener("change", (event) => {
  runtime.call("settings", { gyro: event.target.value });
  state.energy0 = null;
});

const tabs = [...document.querySelectorAll("[data-scene]")];
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => load(tab.dataset.scene));
  tab.addEventListener("keydown", (event) => {
    const move = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!move) return;
    const next = tabs[(i + move + tabs.length) % tabs.length];
    next.focus();
    load(next.dataset.scene);
  });
});

window.addEventListener("resize", () => {
  draw();
  if (state.exposures.length) drawFilm();
});
onThemeChange(() => draw());

setPlaying(state.playing);
requestAnimationFrame(tick);
runtime.ready.then(() => load("pyramid"));
