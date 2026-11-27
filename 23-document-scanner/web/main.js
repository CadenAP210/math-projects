import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, hexToRgb, onThemeChange } from "../../shared/ui.js";

const files = [
  "scanner/__init__.py", "scanner/filters.py", "scanner/warp.py", "scanner/homography.py", "scanner/lines.py",
  "scanner/detect.py", "scanner/threshold.py", "scanner/pdf.py", "scanner/pipeline.py", "scanner/features.py",
  "scanner/stitch.py", "web/__init__.py", "web/bridge.py",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every number on the page is computed in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());

const MAX_PHOTO = 1600; // long side of the copy sent to Python
const minus = (s) => String(s).replace(/-/g, "−");
const fixed = (x, d = 2) => minus(Number(x).toFixed(d));
const ms = (x) => (x == null ? "–" : x < 10 ? `${x.toFixed(1)} ms` : `${Math.round(x).toLocaleString("en-US")} ms`);
const thousands = (n) => Math.round(n).toLocaleString("en-US");
const sci = (x) => {
  if (x === 0) return "0";
  if (Math.abs(x) >= 1e4 || Math.abs(x) < 1e-3) {
    const [m, e] = x.toExponential(1).split("e");
    return `${minus(m)}×10${String(Number(e)).replace(/-/g, "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d])}`;
  }
  return minus(Number(x.toPrecision(3)));
};

const theme = () => ({
  paper: cssColor("--paper"), surface: cssColor("--surface"), sheet: cssColor("--sheet"), ink: cssColor("--ink"),
  soft: cssColor("--ink-soft"), faint: cssColor("--ink-faint"), rule: cssColor("--rule"), chalk: cssColor("--chalk"),
  lapis: cssColor("--lapis"), ochre: cssColor("--ochre"), verdigris: cssColor("--verdigris"),
});
let T = theme();
const MONO = (size = 10) => `${size}px "Spline Sans Mono", ui-monospace, Menlo, monospace`;
const rgba = (hex, a) => {
  const [r, g, b] = hexToRgb(hex);
  return `rgba(${r},${g},${b},${a})`;
};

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

// ---------------------------------------------------------------------------------------------- images

function bytesToB64(u8) {
  let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode.apply(null, u8.subarray(i, i + 0x8000));
  return btoa(s);
}

function b64ToBytes(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/** Draw any image source into a canvas no larger than maxSide on its long side. */
function toCanvas(source, maxSide = MAX_PHOTO) {
  const w0 = source.width;
  const h0 = source.height;
  const s = Math.min(1, maxSide / Math.max(w0, h0));
  const c = document.createElement("canvas");
  c.width = Math.round(w0 * s);
  c.height = Math.round(h0 * s);
  const ctx = c.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, 0, 0, c.width, c.height);
  return c;
}

function payload(canvas) {
  const { data } = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
  return { width: canvas.width, height: canvas.height, data: bytesToB64(new Uint8Array(data.buffer)) };
}

/** A grey or RGB image from Python as a canvas. `tint` maps grey through two colours (paper -> ink). */
function fromPython(img, tint = null) {
  const bytes = b64ToBytes(img.data);
  const c = document.createElement("canvas");
  c.width = img.width;
  c.height = img.height;
  const ctx = c.getContext("2d");
  const out = ctx.createImageData(img.width, img.height);
  const d = out.data;
  const n = img.width * img.height;
  if (img.channels === 4) {
    d.set(bytes);
  } else if (img.channels === 3) {
    for (let i = 0; i < n; i++) {
      d[4 * i] = bytes[3 * i];
      d[4 * i + 1] = bytes[3 * i + 1];
      d[4 * i + 2] = bytes[3 * i + 2];
      d[4 * i + 3] = 255;
    }
  } else if (tint) {
    const [lo, hi] = tint.map(hexToRgb); // lo for 0, hi for 255
    for (let i = 0; i < n; i++) {
      const t = bytes[i] / 255;
      d[4 * i] = lo[0] + (hi[0] - lo[0]) * t;
      d[4 * i + 1] = lo[1] + (hi[1] - lo[1]) * t;
      d[4 * i + 2] = lo[2] + (hi[2] - lo[2]) * t;
      d[4 * i + 3] = 255;
    }
  } else {
    for (let i = 0; i < n; i++) {
      d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = bytes[i];
      d[4 * i + 3] = 255;
    }
  }
  ctx.putImageData(out, 0, 0);
  return c;
}

async function loadImage(src) {
  if (src instanceof Blob) return createImageBitmap(src, { imageOrientation: "from-image" });
  const img = new Image();
  img.decoding = "async";
  img.src = src;
  await img.decode();
  return img;
}

/** Where an image of size w x h sits when fitted (letterboxed) into a box. */
function fit(w, h, W, H, pad = 0) {
  const s = Math.min((W - 2 * pad) / w, (H - 2 * pad) / h);
  return { s, ox: (W - w * s) / 2, oy: (H - h * s) / 2 };
}

// ------------------------------------------------------------------------------------------------ state

const state = {
  photo: null, // canvas of the photo as sent to Python
  name: "",
  corners: null,
  detection: null,
  scan: null, // last scan reply
  scanCanvas: null,
  mode: "bw",
  selected: 0,
  dragging: -1,
  pages: [],
  stages: null,
  stage: "blur",
  dlt: null,
  coords: "raw",
  probe: null,
  method: "sauvola",
  browserTimes: {},
};

// --------------------------------------------------------------------------------------------- the bench

const photoCanvas = $("photo");
const scanCanvas = $("scan");
let view = null;

function drawPhoto() {
  const { ctx, width, height } = fitCanvas(photoCanvas);
  ctx.clearRect(0, 0, width, height);
  if (!state.photo) {
    ctx.fillStyle = T.faint;
    ctx.font = "italic 20px 'Cormorant Garamond', Georgia, serif";
    ctx.textAlign = "center";
    ctx.fillText("Waiting for Python…", width / 2, height / 2);
    return;
  }
  view = fit(state.photo.width, state.photo.height, width, height, 6);
  const { s, ox, oy } = view;
  ctx.drawImage(state.photo, ox, oy, state.photo.width * s, state.photo.height * s);
  const P = (p) => [ox + p[0] * s, oy + p[1] * s];
  // Construction lines: the Hough candidates, extended across the photo, faint.
  if (state.detection) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(ox, oy, state.photo.width * s, state.photo.height * s);
    ctx.clip();
    ctx.setLineDash([4, 5]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = rgba(T.chalk, 0.45);
    for (const [rho, t] of state.detection.lines) drawLine(ctx, rho, t, P, state.photo.width, state.photo.height);
    ctx.restore();
  }
  if (!state.corners) return;
  const q = state.corners.map(P);
  ctx.beginPath();
  q.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
  ctx.fillStyle = rgba(T.lapis, 0.12);
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = T.chalk;
  ctx.stroke();
  const names = ["1", "2", "3", "4"];
  q.forEach(([x, y], i) => {
    ctx.beginPath();
    ctx.arc(x, y, i === state.selected ? 9 : 7, 0, 2 * Math.PI);
    ctx.fillStyle = rgba(T.sheet, 0.85);
    ctx.fill();
    ctx.lineWidth = i === state.selected ? 2.5 : 1.5;
    ctx.strokeStyle = i === state.selected ? T.chalk : T.ink;
    ctx.stroke();
    ctx.fillStyle = T.ink;
    ctx.font = MONO(9);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(names[i], x, y + 0.5);
  });
  if (state.dragging >= 0) drawLoupe(ctx, width, height);
}

/** While a corner is dragged, show a magnified view of the photo around it, away from the finger. */
function drawLoupe(ctx, width, height) {
  const c = state.corners[state.dragging];
  const R = Math.min(70, width * 0.16);
  const zoom = 5;
  const [px, py] = [view.ox + c[0] * view.s, view.oy + c[1] * view.s];
  const cx = px < width / 2 ? width - R - 10 : R + 10;
  const cy = R + 10;
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, 2 * Math.PI);
  ctx.clip();
  ctx.imageSmoothingEnabled = false;
  const half = R / zoom / view.s; // photo pixels shown either side of the corner
  ctx.drawImage(state.photo, c[0] - half, c[1] - half, 2 * half, 2 * half, cx - R, cy - R, 2 * R, 2 * R);
  ctx.restore();
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, 2 * Math.PI);
  ctx.lineWidth = 2;
  ctx.strokeStyle = T.ink;
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx - 10, cy);
  ctx.lineTo(cx + 10, cy);
  ctx.moveTo(cx, cy - 10);
  ctx.lineTo(cx, cy + 10);
  ctx.strokeStyle = T.chalk;
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

function drawLine(ctx, rho, t, P, w, h) {
  const c = Math.cos(t);
  const s = Math.sin(t);
  const x0 = rho * c;
  const y0 = rho * s;
  const L = 2 * (w + h);
  const a = P([x0 - L * s, y0 + L * c]);
  const b = P([x0 + L * s, y0 - L * c]);
  ctx.beginPath();
  ctx.moveTo(a[0], a[1]);
  ctx.lineTo(b[0], b[1]);
  ctx.stroke();
}

function drawScan() {
  const { ctx, width, height } = fitCanvas(scanCanvas);
  ctx.clearRect(0, 0, width, height);
  if (!state.scanCanvas) return;
  const { s, ox, oy } = fit(state.scanCanvas.width, state.scanCanvas.height, width, height, 6);
  ctx.imageSmoothingQuality = "high";
  ctx.shadowColor = "rgba(40,24,8,0.25)";
  ctx.shadowBlur = 8;
  ctx.shadowOffsetY = 2;
  ctx.drawImage(state.scanCanvas, ox, oy, state.scanCanvas.width * s, state.scanCanvas.height * s);
  ctx.shadowColor = "transparent";
}

const runScan = latest(
  "scan",
  (res) => {
    state.scan = res;
    state.corners = res.corners;
    state.scanCanvas = fromPython(res.image);
    state.browserTimes.warp = res.warp_ms;
    state.browserTimes.clean = res.clean_ms;
    $("r-aspect").textContent = `${fixed(res.aspect, 3)}${Math.abs(res.aspect - 210 / 297) < 0.02 ? " (A4 is 0.707)" : Math.abs(res.aspect - 8.5 / 11) < 0.02 ? " (letter is 0.773)" : ""}`;
    $("r-focal").textContent = res.focal ? `${thousands(res.focal)} px` : "page faces the camera";
    $("r-warp").textContent = ms(res.warp_ms);
    $("r-clean").textContent = ms(res.clean_ms);
    $("scan-meta").textContent = `${res.size[0]} × ${res.size[1]} px`;
    drawScan();
    drawPhoto();
    refreshDlt();
    refreshThreshold();
    drawProbeScan();
    if (!state.probe) probeAt(...firstInkEdge());
    else probeAt(...state.probe.dst);
    fillSpeed();
  },
  (err) => console.error(err),
);

function requestScan() {
  if (!state.corners) return;
  runScan({ corners: state.corners, mode: state.mode, max_side: 1100 });
}

async function usePhoto(source, name) {
  $("photo-meta").textContent = "reading…";
  const bitmap = await loadImage(source);
  state.photo = toCanvas(bitmap);
  state.name = name;
  state.detection = null;
  state.corners = null;
  state.probe = null;
  drawPhoto();
  $("photo-meta").textContent = `${state.photo.width} × ${state.photo.height} px · finding the page…`;
  await ready;
  const res = await runtime.call("load", { image: payload(state.photo), name });
  state.detection = res;
  state.corners = res.corners;
  state.selected = 0;
  state.browserTimes.detect = res.detect_ms;
  state.browserTimes.stages = res.timings;
  $("photo-meta").textContent = `${state.photo.width} × ${state.photo.height} px`;
  $("r-found").textContent = res.found ? `found, score ${fixed(res.score, 2)}` : "not found: whole frame";
  $("r-detect").textContent = ms(res.detect_ms);
  drawPhoto();
  requestScan();
  refreshStages();
}

// Pointer and keyboard editing of the corners.
function cornerAt(ev) {
  if (!state.corners || !view) return -1;
  const r = photoCanvas.getBoundingClientRect();
  const x = ev.clientX - r.left;
  const y = ev.clientY - r.top;
  let best = -1;
  let bd = ev.pointerType === "touch" ? 30 : 20;
  state.corners.forEach((c, i) => {
    const d = Math.hypot(view.ox + c[0] * view.s - x, view.oy + c[1] * view.s - y);
    if (d < bd) {
      bd = d;
      best = i;
    }
  });
  return best;
}

function toPhoto(ev) {
  const r = photoCanvas.getBoundingClientRect();
  const x = (ev.clientX - r.left - view.ox) / view.s;
  const y = (ev.clientY - r.top - view.oy) / view.s;
  return [Math.max(0, Math.min(state.photo.width - 1, x)), Math.max(0, Math.min(state.photo.height - 1, y))];
}

photoCanvas.tabIndex = 0;
photoCanvas.addEventListener("pointerdown", (ev) => {
  const i = cornerAt(ev);
  if (i < 0) return;
  state.dragging = i;
  state.selected = i;
  photoCanvas.setPointerCapture(ev.pointerId);
  drawPhoto();
});
photoCanvas.addEventListener("pointermove", (ev) => {
  if (state.dragging < 0) {
    photoCanvas.style.cursor = cornerAt(ev) >= 0 ? "grab" : "crosshair";
    return;
  }
  state.corners[state.dragging] = toPhoto(ev);
  drawPhoto();
});
const endDrag = () => {
  if (state.dragging < 0) return;
  state.dragging = -1;
  drawPhoto();
  requestScan();
};
photoCanvas.addEventListener("pointerup", endDrag);
photoCanvas.addEventListener("pointercancel", endDrag);
photoCanvas.addEventListener("keydown", (ev) => {
  if (!state.corners) return;
  if (["1", "2", "3", "4"].includes(ev.key)) {
    state.selected = Number(ev.key) - 1;
    drawPhoto();
    return;
  }
  const step = ev.shiftKey ? 10 : 1;
  const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[ev.key];
  if (!d) return;
  ev.preventDefault();
  const c = state.corners[state.selected];
  state.corners[state.selected] = [c[0] + d[0], c[1] + d[1]];
  drawPhoto();
  debouncedScan();
});
const debouncedScan = debounce(requestScan, 250);

// Drag and drop.
const box = $("photo-box");
["dragenter", "dragover"].forEach((t) =>
  box.addEventListener(t, (ev) => {
    ev.preventDefault();
    box.classList.add("dragover");
  }),
);
["dragleave", "drop"].forEach((t) => box.addEventListener(t, () => box.classList.remove("dragover")));
box.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const f = [...ev.dataTransfer.files].find((x) => x.type.startsWith("image/"));
  if (f) pickFile(f);
});

function pickFile(f) {
  document.querySelectorAll(".sample-btn").forEach((b) => b.setAttribute("aria-pressed", "false"));
  usePhoto(f, f.name.replace(/\.[^.]+$/, "")).catch((e) => {
    $("photo-meta").textContent = `couldn't read that image (${e.message})`;
  });
}
$("pick-camera").addEventListener("change", (ev) => ev.target.files[0] && pickFile(ev.target.files[0]));
$("pick-file").addEventListener("change", (ev) => ev.target.files[0] && pickFile(ev.target.files[0]));

document.querySelectorAll('input[name="mode"]').forEach((r) =>
  r.addEventListener("change", () => {
    state.mode = r.value;
    reclean({ mode: r.value });
  }),
);
const reclean = latest("reclean", (res) => {
  state.scanCanvas = fromPython(res.image);
  $("r-clean").textContent = ms(res.clean_ms);
  drawScan();
});

$("add-page").addEventListener("click", async () => {
  const res = await runtime.call("add_page", { label: state.name || `page ${state.pages.length + 1}` });
  state.pages = res.pages;
  const n = res.pages.length;
  $("pages").textContent = `${n} page${n === 1 ? "" : "s"} ready`;
  $("get-pdf").disabled = n === 0;
});
$("get-pdf").addEventListener("click", async () => {
  const res = await runtime.call("make_pdf", { dpi: 150 });
  if (res.error) return;
  const blob = new Blob([b64ToBytes(res.pdf)], { type: "application/pdf" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "scan.pdf";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  $("pages").textContent = `${state.pages.length} page${state.pages.length === 1 ? "" : "s"}, ${thousands(res.bytes / 1024)} kB, written in ${ms(res.ms)}`;
});

// ------------------------------------------------------------------------------------------- plate II

const stageCanvas = $("stage");
const stageB = $("stage-b");

const STAGES = {
  blur: {
    title: "Blur away the detail",
    body: `<p>Text, paper grain and sensor noise all make edges. A Gaussian blur, done as two 1-D passes (a row pass, then a column pass), removes detail smaller than σ while leaving the long, high-contrast page border. Too little blur and every letter is an edge; too much and a low-contrast page melts into the table.</p>`,
  },
  grad: {
    title: "Sobel gradients",
    body: `<p>The Sobel kernel is a central difference across the edge, [−1 0 1], times a [1 2 1] smoothing along it. Its two outputs, g<sub>x</sub> and g<sub>y</sub>, give the brightness gradient at every pixel. The picture shows its length (square-root scaled). The page border is a long, bright outline.</p>`,
  },
  edges: {
    title: "Canny: thin and connect",
    body: `<p>Non-maximum suppression keeps a pixel only if its gradient beats both neighbours across the edge, which thins every edge to one pixel. Hysteresis then keeps weak edge pixels only if they touch a strong one, so a faint stretch of the page border survives while isolated speckle doesn't.</p>`,
  },
  hough: {
    title: "Hough: lines become peaks",
    body: `<p>Write a line as x cos θ + y sin θ = ρ. Each edge pixel lies on one line for every θ, so it votes along a sinusoid in the (ρ, θ) plane, and collinear pixels' sinusoids cross at their line's (ρ, θ). Here each pixel only votes within 6° of its own gradient direction, which is the direction of the line's normal. The numbered peaks are the strongest lines.</p>`,
  },
  quad: {
    title: "Choose four of them",
    body: `<p>Every pair of near-parallel lines with another such pair makes a candidate page. Each is scored by how much of its outline runs along real edges, times how consistently the brightness steps the same way across all four sides (page lighter than table, or darker, all the way round). Text lines give steps in both directions and score near zero.</p>`,
  },
  ransac: {
    title: "Refit each side with RANSAC",
    body: `<p>Back at full resolution, the edge pixels in a thin band around each side are moved to their sub-pixel peak (a parabola through the gradient across the edge) and a line is fitted with RANSAC. It repeatedly draws two pixels, counts how many others lie within 1.5 px of the line through them, keeps the best, and refits it to its inliers. A shadow or a pen touching the page lands among the outliers, shown in red. Each plot is one side: position along it, and distance from the fitted line.</p>`,
  },
};

const refreshStages = debounce(() => {
  if (!state.detection) return;
  runStages({ sigma: Number($("sigma").value) });
}, 120);

const runStages = latest("stages", (res) => {
  state.stages = {
    ...res,
    small: fromPython(res.small),
    blurred: fromPython(res.blurred),
    magnitude: fromPython(res.magnitude, [T.sheet, T.ink]),
    edges: fromPython(res.edges, [T.sheet, T.ink]),
    accumulator: fromPython(res.accumulator, [T.sheet, T.ink]),
  };
  drawStage();
});

function drawStage() {
  const st = state.stages;
  const def = STAGES[state.stage];
  $("stage-title").textContent = def.title;
  $("stage-body").innerHTML = def.body;
  $("sigma-wrap").hidden = !["blur", "grad", "edges", "hough", "quad"].includes(state.stage);
  stageB.hidden = state.stage !== "hough";
  if (!st) return;
  const { ctx, width, height } = fitCanvas(stageCanvas);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = T.sheet;
  ctx.fillRect(0, 0, width, height);
  const img = { blur: st.blurred, grad: st.magnitude, edges: st.edges, quad: st.small, hough: st.accumulator }[state.stage];
  let note = "";
  if (state.stage === "ransac") {
    drawRansac(ctx, width, height, st);
    const tot = st.refine.reduce((a, r) => a + r.pts.length, 0);
    const inl = st.refine.reduce((a, r) => a + r.inliers.reduce((x, y) => x + y, 0), 0);
    note = `${thousands(inl)} of ${thousands(tot)} edge pixels near the sides are inliers.`;
  } else if (state.stage === "hough") {
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(img, 0, 0, width, height);
    const [r0, r1] = st.rho_range;
    const X = (rho) => ((rho - r0) / (r1 - r0)) * width;
    const Y = (t) => (t / Math.PI) * height;
    ctx.font = MONO(10);
    st.peaks.forEach(([rho, t], i) => {
      ctx.beginPath();
      ctx.arc(X(rho), Y(t), 7, 0, 2 * Math.PI);
      ctx.strokeStyle = T.chalk;
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = T.chalk;
      ctx.fillText(String(i + 1), X(rho) + 9, Y(t) - 6);
    });
    ctx.fillStyle = T.soft;
    ctx.fillText("ρ →", width - 34, height - 8);
    ctx.fillText("θ ↓ 0° to 180°", 8, 14);
    // Second canvas: the same numbered lines on the shrunken photo.
    const b = fitCanvas(stageB);
    b.ctx.clearRect(0, 0, b.width, b.height);
    const f = fit(st.small.width, st.small.height, b.width, b.height);
    b.ctx.globalAlpha = 0.6;
    b.ctx.drawImage(st.small, f.ox, f.oy, st.small.width * f.s, st.small.height * f.s);
    b.ctx.globalAlpha = 1;
    b.ctx.save();
    b.ctx.beginPath();
    b.ctx.rect(f.ox, f.oy, st.small.width * f.s, st.small.height * f.s);
    b.ctx.clip();
    b.ctx.strokeStyle = T.chalk;
    b.ctx.lineWidth = 1.2;
    const P = (p) => [f.ox + p[0] * f.s, f.oy + p[1] * f.s];
    st.peaks.forEach(([rho, t], i) => {
      drawLine(b.ctx, rho, t, P, st.small.width, st.small.height);
      const c = Math.cos(t);
      const s = Math.sin(t);
      // Label each line near the image centre's foot point.
      const cx = st.small.width / 2;
      const cy = st.small.height / 2;
      const d = cx * c + cy * s - rho;
      const p = P([cx - d * c, cy - d * s]);
      b.ctx.fillStyle = T.sheet;
      b.ctx.fillRect(p[0] - 7, p[1] - 7, 14, 14);
      b.ctx.fillStyle = T.chalk;
      b.ctx.font = MONO(9);
      b.ctx.textAlign = "center";
      b.ctx.textBaseline = "middle";
      b.ctx.fillText(String(i + 1), p[0], p[1]);
    });
    b.ctx.restore();
    note = `${st.peaks.length} strongest lines from ${thousands(st.edge_count)} edge pixels.`;
  } else {
    const f = fit(img.width, img.height, width, height);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(img, f.ox, f.oy, img.width * f.s, img.height * f.s);
    if (state.stage === "quad" && st.quad) {
      const P = (p) => [f.ox + p[0] * f.s, f.oy + p[1] * f.s];
      ctx.save();
      ctx.beginPath();
      ctx.rect(f.ox, f.oy, img.width * f.s, img.height * f.s);
      ctx.clip();
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = rgba(T.chalk, 0.55);
      for (const [rho, t] of st.peaks) drawLine(ctx, rho, t, P, img.width, img.height);
      ctx.restore();
      ctx.setLineDash([]);
      ctx.beginPath();
      st.quad.map(P).forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = T.lapis;
      ctx.stroke();
      note = `Winner scores ${fixed(st.score, 2)}. A page in noise or wood grain scores under 0.2, and nothing below 0.4 is accepted.`;
    } else if (state.stage === "quad") note = "No quadrilateral scored above 0.4, so the scanner falls back to the whole frame.";
    if (state.stage === "edges") note = `${thousands(st.edge_count)} edge pixels on a ${st.small.width} × ${st.small.height} copy.`;
    if (state.stage === "blur" || state.stage === "grad") note = `Shrunk to ${st.small.width} × ${st.small.height}, then blurred with σ = ${Number($("sigma").value).toFixed(1)} px. Python took ${ms(st.ms)} for all six stages.`;
  }
  $("stage-note").textContent = note;
}

function drawRansac(ctx, width, height, st) {
  const gap = 14;
  const cols = width > 520 ? 2 : 1;
  const rows = 4 / cols;
  const cw = (width - gap * (cols + 1)) / cols;
  const ch = (height - gap * (rows + 1)) / rows;
  const names = ["top", "right", "bottom", "left"];
  st.refine.forEach((side, k) => {
    const x0 = gap + (k % cols) * (cw + gap);
    const y0 = gap + Math.floor(k / cols) * (ch + gap);
    ctx.strokeStyle = T.rule;
    ctx.strokeRect(x0, y0, cw, ch);
    ctx.fillStyle = T.soft;
    ctx.font = MONO(9);
    ctx.textAlign = "left";
    ctx.fillText(names[k], x0 + 6, y0 + 12);
    const pts = side.pts;
    if (pts.length < 2) return;
    // Fit a line to the inliers (principal direction), then plot along vs across.
    const inl = pts.filter((_, i) => side.inliers[i]);
    const base = inl.length >= 2 ? inl : pts;
    const mx = base.reduce((a, p) => a + p[0], 0) / base.length;
    const my = base.reduce((a, p) => a + p[1], 0) / base.length;
    let sxx = 0;
    let syy = 0;
    let sxy = 0;
    for (const [x, y] of base) {
      sxx += (x - mx) ** 2;
      syy += (y - my) ** 2;
      sxy += (x - mx) * (y - my);
    }
    const ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const u = [Math.cos(ang), Math.sin(ang)];
    const n = [-u[1], u[0]];
    const along = pts.map((p) => (p[0] - mx) * u[0] + (p[1] - my) * u[1]);
    const across = pts.map((p) => (p[0] - mx) * n[0] + (p[1] - my) * n[1]);
    const a0 = Math.min(...along);
    const a1 = Math.max(...along);
    const lim = 8;
    const X = (a) => x0 + 8 + ((a - a0) / (a1 - a0 || 1)) * (cw - 16);
    const Y = (d) => y0 + ch / 2 - (Math.max(-lim, Math.min(lim, d)) / lim) * (ch / 2 - 16);
    ctx.strokeStyle = T.rule;
    ctx.beginPath();
    for (const d of [-1.5, 1.5]) {
      ctx.moveTo(x0 + 4, Y(d));
      ctx.lineTo(x0 + cw - 4, Y(d));
    }
    ctx.stroke();
    pts.forEach((_, i) => {
      ctx.fillStyle = side.inliers[i] ? T.lapis : T.chalk;
      ctx.fillRect(X(along[i]) - 1.2, Y(across[i]) - 1.2, 2.4, 2.4);
    });
    const ni = side.inliers.reduce((a, b) => a + b, 0);
    ctx.fillStyle = T.soft;
    ctx.textAlign = "right";
    ctx.fillText(`${ni}/${pts.length} in · ±8 px shown`, x0 + cw - 6, y0 + 12);
  });
}

document.querySelectorAll("[data-stage]").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("[data-stage]").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    state.stage = b.dataset.stage;
    drawStage();
  }),
);
$("sigma").addEventListener("input", () => {
  $("sigma-v").textContent = `${Number($("sigma").value).toFixed(1)} px`;
  refreshStages();
});

// ------------------------------------------------------------------------------------------ plate III

const runDlt = latest("dlt_info", (res) => {
  state.dlt = res;
  drawDlt();
});

function refreshDlt() {
  if (!state.scan) return;
  runDlt({ corners: state.scan.corners, size: state.scan.size });
}

function drawDlt() {
  const d = state.dlt;
  if (!d) return;
  const A = state.coords === "raw" ? d.A_raw : d.A_norm;
  const maxAbs = Math.max(...A.flat().map(Math.abs));
  const lo = Math.log10(maxAbs) - 7;
  const rows = A.map(
    (row) =>
      `<tr>${row
        .map((v) => {
          const t = v === 0 ? 0 : Math.max(0, (Math.log10(Math.abs(v)) - lo) / (Math.log10(maxAbs) - lo));
          return `<td style="background:${rgba(T.ochre, 0.08 + 0.42 * t)}">${v === 0 ? "0" : sci(v)}</td>`;
        })
        .join("")}</tr>`,
  );
  $("matrix").innerHTML = `<tbody>${rows.join("")}</tbody>`;
  const cond = state.coords === "raw" ? d.cond_raw : d.cond_norm;
  $("matrix-note").textContent =
    state.coords === "raw"
      ? `Entries run from 1 to ${sci(maxAbs)}: products of pixel coordinates sit next to plain ones. Condition number (largest over eighth singular value) ${sci(cond)}.`
      : `After moving each point set to mean 0 and mean distance √2, every entry is order 1. Condition number ${sci(cond)}, ${thousands(d.cond_raw / d.cond_norm)} times smaller.`;
  drawSv(d);
  const s = d.solvers;
  const cell = (v) => `<td class="num${v > 0.5 ? " bad" : ""}">${v < 1e-3 ? sci(v) : fixed(v, v < 10 ? 3 : 0)} px</td>`;
  $("solver-table").querySelector("tbody").innerHTML = `
    <tr><th scope="row">SVD of A</th>${cell(s.svd_raw)}${cell(s.svd_norm)}</tr>
    <tr><th scope="row">Eigenvector of AᵀA</th>${cell(s.normal_raw)}${cell(s.normal_norm)}</tr>`;
}

function drawSv(d) {
  const { ctx, width, height } = fitCanvas($("sv-chart"));
  ctx.clearRect(0, 0, width, height);
  const P = { l: 54, r: 12, t: 26, b: 30 };
  const floor = 1e-16;
  const all = [...d.sv_raw, ...d.sv_norm].map((v) => Math.max(v, floor));
  const hi = Math.ceil(Math.log10(Math.max(...all)));
  const lo = -16;
  const Y = (v) => height - P.b - ((Math.log10(Math.max(v, floor)) - lo) / (hi - lo)) * (height - P.t - P.b);
  ctx.font = MONO(9);
  ctx.fillStyle = T.faint;
  ctx.strokeStyle = T.rule;
  ctx.textAlign = "right";
  for (let e = lo; e <= hi; e += 4) {
    ctx.beginPath();
    ctx.moveTo(P.l, Y(10 ** e));
    ctx.lineTo(width - P.r, Y(10 ** e));
    ctx.stroke();
    ctx.fillText(`10${String(e).replace(/-/g, "⁻").replace(/\d/g, (x) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[x])}`, P.l - 6, Y(10 ** e) + 3);
  }
  const bw = (width - P.l - P.r) / 9;
  ["raw", "norm"].forEach((k, j) => {
    const sv = k === "raw" ? d.sv_raw : d.sv_norm;
    sv.forEach((v, i) => {
      const x = P.l + i * bw + 3 + j * (bw / 2 - 3);
      const y = Y(v);
      ctx.fillStyle = k === "raw" ? T.chalk : T.lapis;
      ctx.globalAlpha = state.coords === k ? 1 : 0.4;
      ctx.fillRect(x, y, bw / 2 - 4, height - P.b - y);
    });
  });
  ctx.globalAlpha = 1;
  ctx.textAlign = "center";
  ctx.fillStyle = T.soft;
  for (let i = 0; i < 9; i++) ctx.fillText(`σ${"₁₂₃₄₅₆₇₈₉"[i]}`, P.l + (i + 0.5) * bw, height - P.b + 14);
  ctx.textAlign = "left";
  ctx.fillStyle = T.chalk;
  ctx.fillText("■ pixel coordinates", P.l, 10);
  ctx.fillStyle = T.lapis;
  ctx.fillText("■ normalised", P.l + 140, 10);
}

document.querySelectorAll('input[name="coords"]').forEach((r) =>
  r.addEventListener("change", () => {
    state.coords = r.value;
    drawDlt();
  }),
);

// ------------------------------------------------------------------------------------------- plate IV

const probeCanvas = $("probe-scan");
let probeView = null;
const runProbe = latest("probe", (res, args) => {
  state.probe = { ...res, dst: [args.x, args.y] };
  drawProbeScan();
  drawLoupeProbe();
  $("p-dst").textContent = `(${args.x}, ${args.y})`;
  $("p-src").textContent = `(${fixed(res.src[0], 2)}, ${fixed(res.src[1], 2)})`;
  $("p-val").textContent = `rgb(${res.value.map((v) => v.toFixed(0)).join(", ")})`;
});

/** A scan pixel on the edge of a stroke near the middle of the page, where the blend is worth looking at. */
function firstInkEdge() {
  const c = state.scanCanvas;
  const w = c.width;
  const h = c.height;
  const d = c.getContext("2d").getImageData(0, 0, w, h).data;
  const y0 = Math.round(h * 0.45);
  for (let dy = 0; dy < h * 0.4; dy++) {
    for (const y of [y0 + dy, y0 - dy]) {
      for (let x = Math.round(w * 0.3); x < w * 0.7; x++) {
        const a = d[4 * (y * w + x)];
        const b = d[4 * (y * w + x + 1)];
        if (a > 200 && b < 60) return [x, y];
      }
    }
  }
  return [Math.round(w / 2), Math.round(h / 2)];
}

function probeAt(x, y) {
  runProbe({ x, y });
}

function drawProbeScan() {
  const { ctx, width, height } = fitCanvas(probeCanvas);
  ctx.clearRect(0, 0, width, height);
  if (!state.scanCanvas) return;
  probeView = fit(state.scanCanvas.width, state.scanCanvas.height, width, height, 4);
  const { s, ox, oy } = probeView;
  ctx.drawImage(state.scanCanvas, ox, oy, state.scanCanvas.width * s, state.scanCanvas.height * s);
  if (state.probe) {
    const [x, y] = state.probe.dst;
    const px = ox + (x + 0.5) * s;
    const py = oy + (y + 0.5) * s;
    ctx.strokeStyle = T.chalk;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(px - 12, py);
    ctx.lineTo(px - 4, py);
    ctx.moveTo(px + 4, py);
    ctx.lineTo(px + 12, py);
    ctx.moveTo(px, py - 12);
    ctx.lineTo(px, py - 4);
    ctx.moveTo(px, py + 4);
    ctx.lineTo(px, py + 12);
    ctx.stroke();
  }
}

probeCanvas.addEventListener("click", (ev) => {
  if (!probeView || !state.scan) return;
  const r = probeCanvas.getBoundingClientRect();
  const x = Math.floor((ev.clientX - r.left - probeView.ox) / probeView.s);
  const y = Math.floor((ev.clientY - r.top - probeView.oy) / probeView.s);
  if (x < 0 || y < 0 || x >= state.scan.size[0] || y >= state.scan.size[1]) return;
  probeAt(x, y);
});

function drawLoupeProbe() {
  const { ctx, width, height } = fitCanvas($("loupe"));
  ctx.clearRect(0, 0, width, height);
  const pr = state.probe;
  if (!pr || !state.photo) return;
  const N = 3; // photo pixels shown either side
  const [sx, sy] = pr.src;
  const x0 = Math.floor(sx) - N + 1;
  const y0 = Math.floor(sy) - N + 1;
  const cell = Math.min(width, height) / (2 * N);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(state.photo, x0, y0, 2 * N, 2 * N, 0, 0, 2 * N * cell, 2 * N * cell);
  ctx.strokeStyle = rgba(T.ink, 0.18);
  ctx.lineWidth = 1;
  for (let i = 0; i <= 2 * N; i++) {
    ctx.beginPath();
    ctx.moveTo(i * cell, 0);
    ctx.lineTo(i * cell, 2 * N * cell);
    ctx.moveTo(0, i * cell);
    ctx.lineTo(2 * N * cell, i * cell);
    ctx.stroke();
  }
  // Pixel (i, j) has its centre at ((i - x0 + 0.5) cell, ...).
  const C = (x, y) => [(x - x0 + 0.5) * cell, (y - y0 + 0.5) * cell];
  ctx.font = MONO(Math.max(9, Math.min(12, cell / 3.6)));
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const [qx, qy] = C(sx, sy);
  for (const n of pr.neighbours) {
    const [cx, cy] = C(n.x, n.y);
    ctx.strokeStyle = T.lapis;
    ctx.lineWidth = 2;
    ctx.strokeRect(cx - cell / 2 + 1, cy - cell / 2 + 1, cell - 2, cell - 2);
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(qx, qy);
    ctx.strokeStyle = rgba(T.lapis, 0.6);
    ctx.lineWidth = 1 + 4 * n.w;
    ctx.stroke();
    ctx.fillStyle = T.sheet;
    ctx.fillRect(cx - 22, cy + cell / 2 - 18, 44, 15);
    ctx.fillStyle = T.lapis;
    ctx.fillText(n.w.toFixed(3), cx, cy + cell / 2 - 10);
  }
  ctx.beginPath();
  ctx.arc(qx, qy, 5, 0, 2 * Math.PI);
  ctx.fillStyle = T.chalk;
  ctx.fill();
  ctx.strokeStyle = T.sheet;
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

// -------------------------------------------------------------------------------------------- plate V

const METHODS = {
  sauvola: {
    text: "Sauvola: threshold T = m (1 + k (s / 128 − 1)), from the local mean m and standard deviation s. On blank paper s is small and T drops well below m, so faint smudges stay white; across ink s is large and T rises toward m, so strokes stay solid.",
    name: "k",
    min: 0, max: 0.5, step: 0.01, value: 0.2, fmt: (v) => v.toFixed(2),
  },
  mean: {
    text: "Local mean: white where the pixel is brighter than the mean of its neighbourhood minus C. Each mean is four lookups in a summed-area table, whatever the neighbourhood size. This is exactly OpenCV's adaptive mean threshold (checked pixel for pixel).",
    name: "C",
    min: 0, max: 30, step: 1, value: 10, fmt: (v) => v.toFixed(0),
  },
  gaussian: {
    text: "Local Gaussian: the same comparison, but the neighbourhood mean is Gaussian weighted, so nearby pixels count more than far ones.",
    name: "C",
    min: 0, max: 30, step: 1, value: 10, fmt: (v) => v.toFixed(0),
  },
  otsu: {
    text: "Otsu: one threshold for the whole page, chosen to best separate the histogram into two groups. Turn off \"divide out the lighting\" to see it fail on a shadowed page.",
    name: "",
  },
};

const runThreshold = latest("threshold", (res) => {
  const c = fromPython(res.image, ["#1d1610", "#fbf7ee"]); // a scan looks like paper in either theme
  const { ctx, width, height } = fitCanvas($("thresh"));
  ctx.clearRect(0, 0, width, height);
  const f = fit(c.width, c.height, width, height, 4);
  ctx.drawImage(c, f.ox, f.oy, c.width * f.s, c.height * f.s);
  $("t-ink").textContent = `${(100 * res.ink).toFixed(1)}% of pixels`;
  $("t-ms").textContent = ms(res.ms);
});

function refreshThreshold() {
  if (!state.scan) return;
  runThreshold({
    method: state.method,
    block: Number($("block").value),
    param: Number($("param").value),
    flatten: $("flatten").checked,
  });
}

function setMethod(m) {
  state.method = m;
  const def = METHODS[m];
  $("method-text").textContent = def.text;
  $("param-wrap").hidden = !def.name;
  $("block-wrap").hidden = m === "otsu";
  if (def.name) {
    const p = $("param");
    Object.assign(p, { min: def.min, max: def.max, step: def.step, value: def.value });
    $("param-name").textContent = def.name;
    $("param-v").textContent = def.fmt(def.value);
  }
  refreshThreshold();
}

document.querySelectorAll("[data-method]").forEach((b) =>
  b.addEventListener("click", () => {
    document.querySelectorAll("[data-method]").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    setMethod(b.dataset.method);
  }),
);
$("block").addEventListener("input", () => {
  $("block-v").textContent = `${$("block").value} px`;
  refreshThreshold();
});
$("param").addEventListener("input", () => {
  $("param-v").textContent = METHODS[state.method].fmt(Number($("param").value));
  refreshThreshold();
});
$("flatten").addEventListener("change", refreshThreshold);

// ------------------------------------------------------------------------------------------- plate VI

let metrics = null;

function fillProof(m) {
  const s = m.smartdoc;
  $("proof-intro").textContent =
    `The ICDAR 2015 SmartDoc competition filmed pages on a desk with a phone and marked the four corners of the page in every frame by hand. Its sample set has ${s.frames} labelled frames of three documents. The scanner found a page in all ${s.found}. The competition's score is the overlap (intersection over union) of the found outline with the labelled one, measured on the flattened page, so 1 is perfect.`;
  const cells = [
    ["SmartDoc score, mean", fixed(s.jaccard_mean, 3)],
    ["Lowest frame", fixed(s.jaccard_min, 3)],
    ["Corner error, median", `${fixed(s.corner_median_px, 1)} px`],
    ["95% of corners within", `${fixed(s.corner_p95_px, 1)} px`],
    ["Frames off by > 10 px", `${s.frames_over_10px} of ${s.frames}`],
    ["Width : height, median", `${fixed(s.aspect_median, 3)} (A4 ${fixed(s.aspect_true, 3)})`],
  ];
  $("proof-readout").innerHTML = cells.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");
  const w = s.worst_frames[0];
  $("err-caption").textContent =
    `Worst corner in each frame, at 1920 × 1080. Grey: the coarse Hough answer from the 480-px copy (median ${fixed(s.coarse_worst_corner_median_px, 1)} px). Red: after the sub-pixel RANSAC refit (median ${fixed(s.worst_corner_median_px, 1)} px). The two frames near 30 px (${w.clip} ${w.frame} and its neighbour) are cases where the hand-placed label sits inside the page and the detected corner is on the paper's visible edge; the README shows the crop.`;
  const cv = m.opencv;
  const row = (name, ref, val) => `<tr><td>${name}</td><td><code>${ref}</code></td><td class="num">${val}</td></tr>`;
  $("cv-table").querySelector("tbody").innerHTML = [
    row("2-D correlation", "filter2D", sci(cv.filter2D)),
    row("Gaussian blur", "GaussianBlur", sci(cv.GaussianBlur)),
    row("Sobel", "Sobel", sci(cv.Sobel)),
    row("Canny edges", "Canny", `${(100 * cv.Canny_within_1px).toFixed(1)}% within 1 px`),
    row("Four-point homography", "getPerspectiveTransform", `${sci(cv.getPerspectiveTransform_px)} px`),
    row("Bilinear warp", "warpPerspective", `${fixed(cv.warpPerspective_mean, 2)} mean, ${fixed(cv.warpPerspective_max, 2)} max`),
    row("Adaptive threshold", "adaptiveThreshold", `${cv.adaptiveThreshold_mismatched_pixels} pixels differ`),
  ].join("");
  $("cv-table").insertAdjacentHTML(
    "afterend",
    `<p class="note">Grey levels run 0 to 255. The warp differs by a fraction of a grey level because OpenCV rounds its interpolation weights to 1/32 of a pixel.</p>`,
  );
  drawErrChart();
  fillSpeed();
  fillGallery(m);
  const dl = m.dlt.rows.find((r) => r.image.startsWith("4000") && r.points === 4 && r.solver === "normal");
  $("solver-note").textContent =
    `Over ${m.dlt.trials} random four-point homographies on a 4000 × 3000 photo, the AᵀA route without normalising was off by ${fixed(dl.raw_median_px, 1)} px at the median and ${thousands(dl.raw_p90_px)} px in the worst 10%; normalised, ${sci(dl.normalized_median_px)} px. Forming AᵀA squares the condition number (about ${sci(dl.cond_raw)} here) past what double precision holds. The SVD works on A itself and copes either way.`;
}

function drawErrChart() {
  if (!metrics) return;
  const rows = metrics.smartdoc_frames;
  const { ctx, width, height } = fitCanvas($("err-chart"));
  ctx.clearRect(0, 0, width, height);
  const P = { l: 40, r: 10, t: 16, b: 30 };
  const top = 12;
  const X = (i) => P.l + (i / (rows.length - 1)) * (width - P.l - P.r);
  const Y = (v) => height - P.b - (Math.min(v, top) / top) * (height - P.t - P.b);
  ctx.font = MONO(9);
  ctx.strokeStyle = T.rule;
  ctx.fillStyle = T.faint;
  ctx.textAlign = "right";
  for (let v = 0; v <= top; v += 3) {
    ctx.beginPath();
    ctx.moveTo(P.l, Y(v));
    ctx.lineTo(width - P.r, Y(v));
    ctx.stroke();
    ctx.fillText(`${v}${v === top ? "+" : ""}`, P.l - 6, Y(v) + 3);
  }
  ctx.save();
  ctx.translate(11, (P.t + height - P.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillText("worst corner, px", 0, 0);
  ctx.restore();
  // Clip boundaries and labels.
  let start = 0;
  ctx.textAlign = "left";
  rows.forEach((r, i) => {
    if (i === rows.length - 1 || rows[i + 1].clip !== r.clip) {
      ctx.fillStyle = T.soft;
      ctx.fillText(r.clip, X(start) + 2, height - P.b + 16);
      if (i < rows.length - 1) {
        ctx.strokeStyle = T.rule;
        ctx.beginPath();
        ctx.moveTo(X(i + 0.5), P.t);
        ctx.lineTo(X(i + 0.5), height - P.b);
        ctx.stroke();
      }
      start = i + 1;
    }
  });
  for (const [key, colour, size] of [
    ["worst_coarse", T.faint, 1.8],
    ["worst", T.chalk, 2.2],
  ]) {
    ctx.fillStyle = colour;
    rows.forEach((r, i) => {
      const v = r[key];
      ctx.beginPath();
      if (v > top) {
        const x = X(i);
        ctx.moveTo(x, Y(top) - 1);
        ctx.lineTo(x - 3.5, Y(top) + 6);
        ctx.lineTo(x + 3.5, Y(top) + 6);
      } else ctx.arc(X(i), Y(v), size, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
}

function fillSpeed() {
  if (!metrics) return;
  const st = metrics.smartdoc.time_stage_ms_median;
  const g = metrics.gallery.find((x) => x.kind === "smartdoc");
  const b = state.browserTimes;
  const bs = b.stages || {};
  const rows = [
    ["Shrink to 480 px", st.resize, bs.resize],
    ["Edges, Hough, choose", st.search, bs.search],
    ["RANSAC refit", st.refine, bs.refine],
    ["Warp (about 1100 px)", g ? g.time_ms_stages.warp : null, b.warp],
    ["Clean up (black and white)", g ? g.time_ms_stages.clean : null, state.mode === "bw" ? b.clean : null],
  ];
  $("speed-table").querySelector("tbody").innerHTML = rows
    .map(([k, a, c]) => `<tr><td>${k}</td><td class="num">${ms(a)}</td><td class="num">${c == null ? "–" : ms(c)}</td></tr>`)
    .join("");
  if (!$("speed-note")) {
    $("speed-table").insertAdjacentHTML(
      "afterend",
      `<p class="note" id="speed-note">Desktop: medians over the 588 frames (1920 × 1080) on an Apple laptop. This browser: the photo you scanned last, at up to 1600 px, in Python compiled to WebAssembly.</p>`,
    );
  }
}

function fillGallery(m) {
  const own = m.gallery.filter((x) => x.kind === "photo");
  $("gallery-note").textContent = own.length
    ? `${own.length} of my own phone photos, then frames from the SmartDoc videos. Every scan was made by the code on this page, with no hand-adjusted corners. Open one to step through it.`
    : "Frames from the SmartDoc videos, each straightened and cleaned by the code on this page with no hand-adjusted corners. Open one to step through it.";
  $("gallery").innerHTML = m.gallery
    .map(
      (g) => `<li>
      <div class="pair">
        <img src="../data/web/${g.photo}" alt="Photo ${g.label}, before" loading="lazy" />
        <img src="../data/web/${g.bw}" alt="Scan of ${g.label}, after" loading="lazy" />
      </div>
      <div class="info"><span>${g.label}</span><span>${g.corner_err_px ? `worst corner ${fixed(Math.max(...g.corner_err_px), 1)} px · ` : ""}${ms(g.time_ms)}</span>
      <button type="button" data-open="${g.id}">Open</button></div>
    </li>`,
    )
    .join("");
  $("gallery").querySelectorAll("[data-open]").forEach((b) =>
    b.addEventListener("click", () => {
      const g = m.gallery.find((x) => x.id === b.dataset.open);
      document.querySelectorAll(".sample-btn").forEach((x) => x.setAttribute("aria-pressed", "false"));
      usePhoto(`../data/web/${g.photo}`, g.label);
      $("title").scrollIntoView({ behavior: "smooth" });
    }),
  );
}

// ------------------------------------------------------------------------------------------ plate VII

async function runStitch(a, b) {
  $("stitch-note").textContent = "Finding corners and matching…";
  await ready;
  const ca = toCanvas(a, 1000);
  const cb = toCanvas(b, 1000);
  const res = await runtime.call("stitch", { a: payload(ca), b: payload(cb) });
  drawMatches(ca, cb, res);
  $("s-feat").textContent = `${res.features[0]} + ${res.features[1]}`;
  $("s-match").textContent = String(res.matches_a.length);
  const ni = res.inliers.reduce((x, y) => x + y, 0);
  $("s-inl").textContent = res.matches_a.length ? `${ni} (${Math.round((100 * ni) / res.matches_a.length)}%)` : "–";
  $("s-it").textContent = String(res.iterations);
  $("s-rms").textContent = res.rms_px != null ? `${fixed(res.rms_px, 2)} px` : "–";
  $("s-ms").textContent = ms(res.total_ms ?? res.prep_ms);
  const pano = $("pano");
  const { ctx, width, height } = fitCanvas(pano);
  ctx.clearRect(0, 0, width, height);
  if (!res.image) {
    $("stitch-note").textContent = res.H ? res.error : "Too few matches to fit a homography. The photos need to overlap.";
    return;
  }
  const c = fromPython(res.image);
  pano.style.aspectRatio = `${c.width} / ${c.height}`;
  const f2 = fitCanvas(pano);
  f2.ctx.clearRect(0, 0, f2.width, f2.height);
  f2.ctx.drawImage(c, 0, 0, f2.width, f2.height);
  $("stitch-note").textContent = `RANSAC needed ${res.iterations} random draws of four matches: with ${Math.round((100 * ni) / res.matches_a.length)}% of matches correct, ${res.iterations} draws give a 99.9% chance that at least one was all correct. The seam is feathered: each photo's weight falls from 1 at its centre to 0 at its edge.`;
}

function drawMatches(ca, cb, res) {
  const cnv = $("matches");
  const { ctx, width, height } = fitCanvas(cnv);
  ctx.clearRect(0, 0, width, height);
  const half = width / 2 - 4;
  const fa = fit(ca.width, ca.height, half, height);
  const fb = fit(cb.width, cb.height, half, height);
  fb.ox += half + 8;
  ctx.globalAlpha = 0.75;
  ctx.drawImage(ca, fa.ox, fa.oy, ca.width * fa.s, ca.height * fa.s);
  ctx.drawImage(cb, fb.ox, fb.oy, cb.width * fb.s, cb.height * fb.s);
  ctx.globalAlpha = 1;
  const k = 1 / res.scale; // match coordinates are on Python's 640-px working copies of these canvases
  res.matches_a.forEach((p, i) => {
    const q = res.matches_b[i];
    const inl = res.inliers[i];
    const ax = fa.ox + ((p[0] + 0.5) * k - 0.5) * fa.s;
    const ay = fa.oy + ((p[1] + 0.5) * k - 0.5) * fa.s;
    const bx = fb.ox + ((q[0] + 0.5) * k - 0.5) * fb.s;
    const by = fb.oy + ((q[1] + 0.5) * k - 0.5) * fb.s;
    ctx.strokeStyle = inl ? rgba(T.lapis, 0.75) : rgba(T.chalk, 0.6);
    ctx.lineWidth = inl ? 1.1 : 0.8;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  });
}

$("st-sample").addEventListener("click", async () => {
  const m = await metricsP;
  const [a, b] = await Promise.all(m.stitch_samples.map((p) => loadImage(`../data/web/${p}`)));
  runStitch(a, b).catch((e) => ($("stitch-note").textContent = `Stitching failed: ${e.message}`));
});
$("st-files").addEventListener("change", async (ev) => {
  const fs = [...ev.target.files].slice(0, 2);
  if (fs.length < 2) {
    $("stitch-note").textContent = "Choose two photos at once (hold Shift or Ctrl).";
    return;
  }
  const [a, b] = await Promise.all(fs.map((f) => loadImage(f)));
  runStitch(a, b).catch((e) => ($("stitch-note").textContent = `Stitching failed: ${e.message}`));
});

// --------------------------------------------------------------------------------------------- startup

async function start() {
  drawPhoto();
  metrics = await metricsP;
  const samples = [
    ...metrics.gallery.filter((g) => g.kind === "photo").map((g) => ({ id: g.id, src: `../data/web/${g.photo}`, label: g.label })),
    ...metrics.samples.map((s) => ({ id: s.id, src: `../data/web/${s.src}`, label: s.id })),
  ].slice(0, 6);
  $("samples").innerHTML = samples
    .map((s, i) => `<button type="button" class="sample-btn" data-sample="${i}" aria-pressed="false" aria-label="Sample photo ${s.label}"><img src="${s.src}" alt="" /></button>`)
    .join("");
  $("samples").querySelectorAll("[data-sample]").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll(".sample-btn").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      const s = samples[Number(b.dataset.sample)];
      usePhoto(s.src, s.label);
    }),
  );
  fillProof(metrics);
  setMethod("sauvola");
  drawStage();
  const first = $("samples").querySelector("[data-sample]");
  if (first) {
    first.setAttribute("aria-pressed", "true");
    usePhoto(samples[0].src, samples[0].label).catch((e) => console.error(e));
  }
}

start();

const redrawAll = () => {
  T = theme();
  drawPhoto();
  drawScan();
  if (state.stages) runStages({ sigma: Number($("sigma").value) });
  drawDlt();
  drawProbeScan();
  drawLoupeProbe();
  refreshThreshold();
  drawErrChart();
};
onThemeChange(redrawAll);
window.addEventListener("resize", debounce(redrawAll, 150));
