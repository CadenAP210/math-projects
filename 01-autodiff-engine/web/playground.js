import { cssColor, fitCanvas, formatNumber, hexToRgb, mix, onThemeChange } from "../../shared/ui.js";

const STEPS_PER_CALL = 10;
const SHARPNESS_EVERY = 100;
const MAX_STEPS = 3000;

export function initPlayground(runtime) {
  const canvas = document.getElementById("boundary");
  const lossCanvas = document.getElementById("loss-chart");
  const sharpCanvas = document.getElementById("sharp-chart");
  const toggle = document.getElementById("train-toggle");
  const resetButton = document.getElementById("train-reset");
  const message = document.getElementById("train-message");
  const controls = [...document.querySelectorAll('#dataset input, #hidden, #optimizer, #lr')];
  const stats = {
    step: document.getElementById("stat-step"),
    loss: document.getElementById("stat-loss"),
    acc: document.getElementById("stat-acc"),
    sharp: document.getElementById("stat-sharp"),
  };

  let data = null; // { points, labels }
  let latest = null;
  let history = { loss: [], sharp: [] };
  let running = false;
  let generation = 0; // bumps on reset so answers from an older run are dropped

  const config = () => ({
    dataset: document.querySelector('#dataset input:checked').value,
    hidden: Number(document.getElementById("hidden").value),
    optimizer: document.getElementById("optimizer").value,
    lr: Number(document.getElementById("lr").value),
  });

  async function reset() {
    const gen = ++generation;
    setRunning(false);
    message.textContent = "";
    const state = await runtime.call("playground_reset", config());
    if (gen !== generation) return;
    data = { points: state.points, labels: state.labels };
    history = { loss: [], sharp: [] };
    record(state);
  }

  async function loop() {
    while (running) {
      const gen = generation;
      const nextStep = (latest?.step ?? 0) + STEPS_PER_CALL;
      const sharpness = Math.floor(nextStep / SHARPNESS_EVERY) > Math.floor((latest?.step ?? 0) / SHARPNESS_EVERY);
      const state = await runtime.call("playground_step", { steps: STEPS_PER_CALL, sharpness });
      if (gen !== generation) return;
      record(state);
      if (state.loss === null) {
        message.textContent = "The loss blew up to infinity. Pick a smaller learning rate and reset.";
        setRunning(false);
      } else if (state.step >= MAX_STEPS) {
        message.textContent = `Paused at ${MAX_STEPS.toLocaleString()} steps. Reset to train again.`;
        setRunning(false);
      }
      // A timeout rather than requestAnimationFrame, which browsers pause for windows they consider hidden.
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  function record(state) {
    latest = state;
    if (state.loss !== null) history.loss.push([state.step, state.loss]);
    if (state.sharpness !== undefined && state.sharpness !== null) history.sharp.push([state.step, state.sharpness]);
    draw();
  }

  function setRunning(on) {
    running = on;
    toggle.textContent = on ? "Pause" : "Train";
    if (on) loop();
  }

  function draw() {
    if (!latest) return;
    drawBoundary(canvas, latest, data);
    drawChart(lossCanvas, history.loss, { log: true, color: cssColor("--ink") });
    drawChart(sharpCanvas, history.sharp, { log: false, color: cssColor("--backward") });
    stats.step.textContent = latest.step.toLocaleString();
    stats.loss.textContent = formatNumber(latest.loss);
    stats.acc.textContent = `${(latest.accuracy * 100).toFixed(1)}%`;
    const lastSharp = history.sharp.at(-1);
    stats.sharp.textContent = lastSharp ? formatNumber(lastSharp[1], 3) : "—";
  }

  toggle.addEventListener("click", () => {
    if (latest?.step >= MAX_STEPS || latest?.loss === null) return;
    message.textContent = "";
    setRunning(!running);
  });
  resetButton.addEventListener("click", reset);
  controls.forEach((c) => c.addEventListener("change", reset));
  new ResizeObserver(draw).observe(canvas);
  onThemeChange(draw);

  runtime.ready.then(() => {
    toggle.disabled = false;
    resetButton.disabled = false;
    reset();
  });
}

function drawBoundary(canvas, state, data) {
  const { ctx, width: size } = fitCanvas(canvas);
  const paper = hexToRgb(cssColor("--surface"));
  const blue = hexToRgb(cssColor("--forward"));
  const amber = hexToRgb(cssColor("--backward"));

  // Paint the 64×64 grid of predictions into a tiny image and let the browser smooth it up.
  const n = state.grid_size;
  const image = new ImageData(n, n);
  state.grid.forEach((p, k) => {
    const strength = Math.abs(p - 0.5) * 2 * 0.42;
    const [r, g, b] = mix(paper, p > 0.5 ? amber : blue, strength);
    image.data.set([r, g, b, 255], k * 4);
  });
  const small = new OffscreenCanvas(n, n);
  small.getContext("2d").putImageData(image, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(small, 0, 0, size, size);

  const extent = state.extent;
  const toPx = (v) => ((v + extent) / (2 * extent)) * size;
  const ink = cssColor("--surface");
  const r = Math.max(3, size / 110);
  data.points.forEach(([x, y], i) => {
    const px = toPx(x);
    const py = size - toPx(y);
    ctx.beginPath();
    if (data.labels[i] === 0) {
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = `rgb(${blue})`;
    } else {
      ctx.moveTo(px, py - r * 1.25);
      ctx.lineTo(px + r * 1.15, py + r * 0.85);
      ctx.lineTo(px - r * 1.15, py + r * 0.85);
      ctx.closePath();
      ctx.fillStyle = `rgb(${amber})`;
    }
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = ink;
    ctx.stroke();
  });
}

function drawChart(canvas, series, { log, color }) {
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  if (series.length < 2) return;
  const tf = log ? Math.log10 : (v) => v;
  const ys = series.map(([, v]) => tf(Math.max(v, 1e-12)));
  const lo = Math.min(...ys);
  const hi = Math.max(...ys);
  const span = hi - lo || 1;
  const x0 = series[0][0];
  const x1 = series.at(-1)[0];
  const pad = 6;
  const gutter = 64; // the min and max labels live to the right of the plot, never on it

  ctx.beginPath();
  series.forEach(([step], k) => {
    const px = ((step - x0) / (x1 - x0 || 1)) * (width - gutter - 2) + 1;
    const py = pad + (1 - (ys[k] - lo) / span) * (height - 2 * pad);
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = cssColor("--ink-soft");
  ctx.font = `11px ${cssColor("--font-math")}`;
  const fmt = (v) => formatNumber(log ? 10 ** v : v, 3);
  ctx.textAlign = "right";
  ctx.fillText(fmt(hi), width - 2, pad + 4);
  ctx.fillText(fmt(lo), width - 2, height - pad + 4);
}
