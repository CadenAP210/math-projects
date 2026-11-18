import { cssColor, formatNumber, hexToRgb, mix, onThemeChange } from "../../shared/ui.js";

const PAD = 560; // drawing canvas resolution
const STROKE = 44;
const SIDE = 28;
const BOX = 20; // MNIST digits fit a 20×20 box inside the 28×28 frame

export function initDigits(runtime) {
  const pad = document.getElementById("pad");
  const empty = document.getElementById("pad-empty");
  const clearButton = document.getElementById("pad-clear");
  const verdict = document.getElementById("verdict");
  const probsList = document.getElementById("probs");
  const seen = document.getElementById("seen");
  const saliencyCanvas = document.getElementById("saliency");
  const ctx = pad.getContext("2d", { willReadFrequently: true });

  let drawing = false;
  let last = null;
  let hasInk = false;
  let inFlight = false;
  let queued = false;
  let latest = null; // { pixels, result }

  renderProbs(probsList, null);

  const point = (e) => {
    const rect = pad.getBoundingClientRect();
    return [((e.clientX - rect.left) / rect.width) * PAD, ((e.clientY - rect.top) / rect.height) * PAD];
  };

  pad.addEventListener("pointerdown", (e) => {
    drawing = true;
    pad.setPointerCapture(e.pointerId);
    last = point(e);
    stroke(last, last);
  });
  pad.addEventListener("pointermove", (e) => {
    if (!drawing) return;
    const p = point(e);
    stroke(last, p);
    last = p;
    predict();
  });
  const finish = () => {
    if (!drawing) return;
    drawing = false;
    predict();
  };
  pad.addEventListener("pointerup", finish);
  pad.addEventListener("pointercancel", finish);

  clearButton.addEventListener("click", () => {
    ctx.clearRect(0, 0, PAD, PAD);
    hasInk = false;
    latest = null;
    empty.hidden = false;
    verdict.textContent = "The prediction appears here as you draw.";
    renderProbs(probsList, null);
    clearSmall(seen);
    clearSmall(saliencyCanvas);
  });

  function stroke(a, b) {
    ctx.strokeStyle = cssColor("--ink");
    ctx.lineWidth = STROKE;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(...a);
    ctx.lineTo(...b);
    ctx.stroke();
    hasInk = true;
    empty.hidden = true;
  }

  // Ask Python while drawing, but never queue more than one request behind the current one.
  async function predict() {
    if (!hasInk) return;
    if (inFlight) {
      queued = true;
      return;
    }
    inFlight = true;
    try {
      const pixels = toMnist(pad);
      if (pixels) {
        const result = await runtime.call("digits_predict", { pixels: Array.from(pixels) });
        if (hasInk) {
          latest = { pixels, result };
          show();
        }
      }
    } catch (err) {
      verdict.textContent = `The network couldn't run: ${err.message}`;
    } finally {
      inFlight = false;
      if (queued) {
        queued = false;
        predict();
      }
    }
  }

  function show() {
    if (!latest) return;
    const { pixels, result } = latest;
    const p = result.probs[result.top];
    verdict.textContent = `Reads as ${result.top}, with ${(p * 100).toFixed(1)}% probability.`;
    renderProbs(probsList, result);
    renderSeen(seen, pixels);
    renderSaliency(saliencyCanvas, pixels, result.saliency);
  }

  onThemeChange(show);
  runtime.ready.then(
    () => {
      if (!hasInk) verdict.textContent = "The prediction appears here as you draw.";
      else predict();
    },
    () => {
      verdict.textContent = "The network needs Python, which didn't load.";
    },
  );
}

/** Crop, scale into a 20×20 box, and center by mass in 28×28, the way MNIST itself was prepared. */
function toMnist(pad) {
  const alpha = alphaChannel(pad);
  let minX = PAD, minY = PAD, maxX = -1, maxY = -1;
  for (let y = 0; y < PAD; y++) {
    for (let x = 0; x < PAD; x++) {
      if (alpha[y * PAD + x] > 16) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  if (maxX < 0) return null;

  const w = maxX - minX + 1;
  const h = maxY - minY + 1;
  const scale = BOX / Math.max(w, h);
  const boxed = new OffscreenCanvas(SIDE, SIDE);
  const bctx = boxed.getContext("2d", { willReadFrequently: true });
  bctx.imageSmoothingQuality = "high";
  bctx.drawImage(pad, minX, minY, w, h, (SIDE - w * scale) / 2, (SIDE - h * scale) / 2, w * scale, h * scale);
  const small = bctx.getImageData(0, 0, SIDE, SIDE).data;

  let mass = 0, cx = 0, cy = 0;
  for (let i = 0; i < SIDE * SIDE; i++) {
    const a = small[i * 4 + 3];
    mass += a;
    cx += a * (i % SIDE);
    cy += a * Math.floor(i / SIDE);
  }
  const dx = Math.round((SIDE - 1) / 2 - cx / mass);
  const dy = Math.round((SIDE - 1) / 2 - cy / mass);

  const out = new Float32Array(SIDE * SIDE);
  for (let y = 0; y < SIDE; y++) {
    for (let x = 0; x < SIDE; x++) {
      const sx = x - dx;
      const sy = y - dy;
      if (sx >= 0 && sx < SIDE && sy >= 0 && sy < SIDE) out[y * SIDE + x] = small[(sy * SIDE + sx) * 4 + 3] / 255;
    }
  }
  return out;
}

function alphaChannel(canvas) {
  const rgba = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
  const alpha = new Uint8ClampedArray(rgba.length / 4);
  for (let i = 0; i < alpha.length; i++) alpha[i] = rgba[i * 4 + 3];
  return alpha;
}

function renderProbs(list, result) {
  list.replaceChildren(
    ...Array.from({ length: 10 }, (_, d) => {
      const p = result ? result.probs[d] : 0;
      const li = document.createElement("li");
      if (result && d === result.top) li.classList.add("is-top");
      li.innerHTML = `
        <span class="digit">${d}</span>
        <span class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></span>
        <span class="pct">${result ? `${formatNumber(p * 100, 3)}%` : "—"}</span>`;
      return li;
    }),
  );
}

function renderSeen(canvas, pixels) {
  const surface = hexToRgb(cssColor("--surface"));
  const ink = hexToRgb(cssColor("--ink"));
  paint(canvas, (i) => mix(surface, ink, pixels[i]));
}

// Pixel × ∂score/∂pixel is each pixel's first-order share of the score: summed over
// all pixels it is the Taylor estimate of the score's change from a blank image.
// The raw gradient alone is accurate but reads as noise on blank pixels.
function renderSaliency(canvas, pixels, saliency) {
  const surface = hexToRgb(cssColor("--surface"));
  const ink = hexToRgb(cssColor("--ink"));
  const up = hexToRgb(cssColor("--backward"));
  const down = hexToRgb(cssColor("--forward"));
  const share = saliency.map((g, i) => g * pixels[i]);
  const peak = Math.max(...share.map(Math.abs)) || 1;
  paint(canvas, (i) => {
    const base = mix(surface, ink, pixels[i] * 0.12);
    const s = share[i] / peak;
    return mix(base, s > 0 ? up : down, Math.min(1, Math.abs(s) * 1.6));
  });
}

function paint(canvas, colorAt) {
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(SIDE, SIDE);
  for (let i = 0; i < SIDE * SIDE; i++) image.data.set([...colorAt(i), 255], i * 4);
  ctx.putImageData(image, 0, 0);
}

function clearSmall(canvas) {
  canvas.getContext("2d").clearRect(0, 0, SIDE, SIDE);
}
