import { PyPool, PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, onThemeChange } from "../../shared/ui.js";

const files = [
  "codes/__init__.py",
  "codes/gf256.py",
  "codes/rs.py",
  "codes/qr.py",
  "codes/reader.py",
  "codes/synth.py",
  "codes/ldpc.py",
  "codes/polar.py",
  "codes/channel.py",
  "web/__init__.py",
  "web/bridge.py",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
// The channel demo and the BER batches run on workers of their own, side by side, so the label and the
// camera (on the main runtime) answer straight away while LDPC is decoding.
const pool = new PyPool({ files, entry: "web.bridge", primary: runtime, size: Math.min(3, PyPool.defaultSize()), sharePrimary: false });
pool.forEachWorker((rt) => rt.call("warm"));
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in your browser. Every result below comes from the code in this project.");

const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const hex = (b) => b.toString(16).toUpperCase().padStart(2, "0");
const SUB = "₀₁₂₃₄₅₆₇₈₉";
const sub = (n) => String(n).replace(/\d/g, (d) => SUB[d]);
const SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻" };
const sup = (n) => String(n).replace(/[-0-9]/g, (c) => SUP[c]);
const plural = (n, one, many = `${one}s`) => `${n.toLocaleString()} ${n === 1 ? one : many}`;
const sci = (x) => {
  if (x === 0) return "0";
  const e = Math.floor(Math.log10(x));
  const m = x / 10 ** e;
  return `${m.toFixed(1)} × 10${sup(e)}`;
};

function toBase64(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function fromBase64(text) {
  const s = atob(text);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

/* ---------------------------------------------------------------------------
 * The label: a QR code you can damage. Strokes are kept as stamps in module
 * units, drawn to two offscreen layers (opaque marker and tape in stroke
 * order; translucent coffee on top) and sampled at module centres, which is
 * what a scanner does too.
 * ------------------------------------------------------------------------- */

const SCALE = 12; // offscreen pixels per module
const QUIET = 2; // modules of blank label drawn around the symbol
const TOOL_NOTES = {
  coffee: "A coffee stain turns white modules grey. The scanner can tell it isn't sure, so those bytes become erasures: gaps at known places.",
  marker: "Marker turns white modules confidently black. The decoder has to work out which bytes are wrong and by how much.",
  tape: "Tape covers black modules with blank paper: confident errors again, the opposite way.",
};

const label = {
  sym: null,
  n: 0,
  stamps: [],
  opaque: document.createElement("canvas"),
  stain: document.createElement("canvas"),
  ink: null, // module values after damage: 0 white, 0.55 grey, 1 black
  unsure: null,
  report: null,
  painting: false,
  last: null,
};

function resetLayers() {
  for (const layer of [label.opaque, label.stain]) {
    layer.width = layer.height = label.n * SCALE;
    layer.getContext("2d").clearRect(0, 0, layer.width, layer.height);
  }
}

function stamp(tool, x, y, r) {
  label.stamps.push({ tool, x, y, r });
  const ctx = (tool === "coffee" ? label.stain : label.opaque).getContext("2d");
  ctx.fillStyle = tool === "marker" ? "#141414" : tool === "tape" ? "#fff" : "#000";
  ctx.beginPath();
  ctx.arc(x * SCALE, y * SCALE, r * SCALE, 0, Math.PI * 2);
  ctx.fill();
}

function sampleDamage() {
  const { n } = label;
  const size = n * SCALE;
  const opaque = label.opaque.getContext("2d").getImageData(0, 0, size, size).data;
  const stain = label.stain.getContext("2d").getImageData(0, 0, size, size).data;
  label.ink = [];
  label.unsure = [];
  for (let r = 0; r < n; r++) {
    const inkRow = [];
    const doubtRow = [];
    for (let c = 0; c < n; c++) {
      const i = 4 * ((r * SCALE + SCALE / 2) * size + c * SCALE + SCALE / 2);
      let v = label.sym.rows[r][c] === "1" ? 1 : 0;
      if (opaque[i + 3] > 127) v = opaque[i] < 128 ? 1 : 0; // marker or tape, whichever came last
      let doubt = false;
      if (stain[i + 3] > 127 && v === 0) {
        v = 0.55;
        doubt = true;
      }
      inkRow.push(v);
      doubtRow.push(doubt);
    }
    label.ink.push(inkRow);
    label.unsure.push(doubtRow);
  }
}

function codeGeometry(width) {
  const cells = label.n + 2 * QUIET;
  const m = width / cells;
  return { m, x0: QUIET * m, y0: QUIET * m };
}

function drawLabel() {
  if (!label.sym) return;
  const canvas = $("code");
  const { ctx, width } = fitCanvas(canvas);
  const { m, x0, y0 } = codeGeometry(width);
  const n = label.n;
  ctx.fillStyle = cssColor("--label");
  ctx.fillRect(0, 0, width, width);
  ctx.fillStyle = cssColor("--print");
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) if (label.sym.rows[r][c] === "1") ctx.fillRect(x0 + c * m, y0 + r * m, m + 0.4, m + 0.4);

  // Marker and tape, as drawn: recolour the opaque layer's two inks through a scratch canvas.
  const scratch = document.createElement("canvas");
  scratch.width = scratch.height = n * SCALE;
  const sx = scratch.getContext("2d");
  sx.drawImage(label.opaque, 0, 0);
  const img = sx.getImageData(0, 0, scratch.width, scratch.height);
  const marker = hexRgb(cssColor("--print"));
  const tape = hexRgb(cssColor("--tape"));
  for (let i = 0; i < img.data.length; i += 4) {
    if (!img.data[i + 3]) continue;
    const col = img.data[i] < 128 ? marker : tape;
    img.data[i] = col[0];
    img.data[i + 1] = col[1];
    img.data[i + 2] = col[2];
  }
  sx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(scratch, x0, y0, n * m, n * m);

  // Coffee: translucent, with a darker rim where it dried.
  sx.clearRect(0, 0, scratch.width, scratch.height);
  sx.drawImage(label.stain, 0, 0);
  sx.globalCompositeOperation = "source-in";
  sx.fillStyle = cssColor("--coffee");
  sx.fillRect(0, 0, scratch.width, scratch.height);
  ctx.save();
  ctx.globalAlpha = 0.42;
  ctx.globalCompositeOperation = "multiply";
  ctx.drawImage(scratch, x0, y0, n * m, n * m);
  ctx.globalAlpha = 0.35;
  ctx.filter = `blur(${Math.max(1, m * 0.25)}px)`;
  ctx.drawImage(scratch, x0, y0, n * m, n * m);
  ctx.restore();

  drawCorrections(ctx, m, x0, y0);
}

function hexRgb(color) {
  const n = parseInt(color.replace("#", ""), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Outline each corrected codeword's eight modules in pen blue, each filled-in one in stamp red. */
function drawCorrections(ctx, m, x0, y0) {
  const report = label.report;
  if (!report || !report.blocks) return;
  const outline = (cells, color) => {
    const set = new Set(cells.map(([r, c]) => `${r},${c}`));
    ctx.beginPath();
    for (const [r, c] of cells) {
      const x = x0 + c * m;
      const y = y0 + r * m;
      if (!set.has(`${r - 1},${c}`)) (ctx.moveTo(x, y), ctx.lineTo(x + m, y));
      if (!set.has(`${r + 1},${c}`)) (ctx.moveTo(x, y + m), ctx.lineTo(x + m, y + m));
      if (!set.has(`${r},${c - 1}`)) (ctx.moveTo(x, y), ctx.lineTo(x, y + m));
      if (!set.has(`${r},${c + 1}`)) (ctx.moveTo(x + m, y), ctx.lineTo(x + m, y + m));
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1.6, m * 0.22);
    ctx.lineCap = "square";
    ctx.stroke();
  };
  for (const b of report.blocks) {
    if (!b.ok) continue;
    for (const i of b.errors) outline(b.cells[i], cssColor("--pen"));
    for (const i of b.erasures) outline(b.cells[i], cssColor("--stamp"));
  }
}

function moduleAt(event) {
  const canvas = $("code");
  const rect = canvas.getBoundingClientRect();
  const { m, x0, y0 } = codeGeometry(rect.width);
  return [(event.clientX - rect.left - x0) / m, (event.clientY - rect.top - y0) / m];
}

function paintTo(x, y) {
  const tool = document.querySelector("input[name=tool]:checked").value;
  const r = Number($("brush").value);
  const [lx, ly] = label.last || [x, y];
  const steps = Math.max(1, Math.ceil(Math.hypot(x - lx, y - ly) / (r / 3)));
  for (let i = 1; i <= steps; i++) stamp(tool, lx + ((x - lx) * i) / steps, ly + ((y - ly) * i) / steps, r);
  label.last = [x, y];
  sampleDamage();
  drawLabel();
  scheduleInspect();
}

const codeCanvas = $("code");
codeCanvas.addEventListener("pointerdown", (e) => {
  if (!label.sym) return;
  label.painting = true;
  label.last = null;
  codeCanvas.setPointerCapture(e.pointerId);
  paintTo(...moduleAt(e));
});
codeCanvas.addEventListener("pointermove", (e) => {
  if (label.painting) paintTo(...moduleAt(e));
});
for (const type of ["pointerup", "pointercancel"])
  codeCanvas.addEventListener(type, () => {
    if (!label.painting) return;
    label.painting = false;
    scheduleInspect();
    shootSoon();
  });

// Keyboard: a stain in a random spot, so the demo works without a pointer.
codeCanvas.addEventListener("keydown", (e) => {
  if (!label.sym || (e.key !== "Enter" && e.key !== " ")) return;
  e.preventDefault();
  const n = label.n;
  label.last = null;
  paintTo(9 + Math.random() * (n - 18), 9 + Math.random() * (n - 18));
  label.last = null;
  shootSoon();
});

let inspecting = false;
let inspectAgain = false;

async function scheduleInspect() {
  if (inspecting) {
    inspectAgain = true;
    return;
  }
  inspecting = true;
  try {
    do {
      inspectAgain = false;
      const rows = label.ink.map((row) => row.map((v) => (v > 0.5 ? "1" : "0")).join(""));
      const unsure = label.unsure.map((row) => row.map((u) => (u ? "1" : "0")).join(""));
      label.report = await runtime.call("inspect", { rows, unsure });
      drawLabel();
      renderReceipt();
    } while (inspectAgain);
  } catch (err) {
    $("verdict").innerHTML = "";
    $("decoded").textContent = `Error: ${err.message}`;
  } finally {
    inspecting = false;
  }
}

function renderReceipt() {
  const rep = label.report;
  if (!rep) return;
  $("verdict").innerHTML = rep.ok ? `<span class="stamp">Read</span>` : `<span class="stamp bad">Can’t read</span>`;
  const decoded = $("decoded");
  decoded.classList.toggle("empty", !rep.ok);
  decoded.textContent = rep.ok ? rep.text : rep.problem;
  const blocks = $("blocks");
  blocks.innerHTML = "";
  let fixed = 0;
  let gaps = 0;
  rep.blocks.forEach((b, j) => {
    const cells = b.cells.length;
    const used = b.ok ? 2 * b.errors.length + b.erasures.length : b.ec;
    fixed += b.ok ? b.errors.length : 0;
    gaps += b.ok ? b.erasures.length : 0;
    const el = document.createElement("div");
    el.className = `block${b.ok ? "" : " failed"}`;
    const what = b.ok
      ? b.errors.length || b.erasures.length
        ? [b.errors.length && `${b.errors.length} corrected`, b.erasures.length && `${b.erasures.length} filled in`].filter(Boolean).join(", ")
        : "clean"
      : "too damaged";
    el.innerHTML =
      `<div class="block-head"><b>Block ${j + 1}</b><span>${what}</span></div>` +
      `<div class="block-cells">${Array.from({ length: cells }, (_, i) => {
        const cls = [i >= b.data ? "check" : "", b.errors.includes(i) ? "fixed" : "", b.erasures.includes(i) ? "gap" : ""];
        return `<i class="${cls.join(" ").trim()}"></i>`;
      }).join("")}</div>` +
      `<div class="meter" role="img" aria-label="${used} of ${b.ec} check-symbol budget used"><span style="width:${Math.min(100, (100 * used) / b.ec)}%"></span></div>`;
    blocks.append(el);
  });
  const ec = rep.blocks[0]?.ec ?? 0;
  $("receipt-note").textContent = rep.blocks.length
    ? `Each block carries ${ec} check bytes, enough for ${ec / 2} unknown errors or ${ec} known gaps. The bar is the share of that budget used: an error costs 2, a gap 1.`
    : "";
  if (rep.ok && (fixed || gaps)) $("receipt-note").textContent += ` In all: ${plural(fixed, "byte")} corrected, ${plural(gaps, "byte")} filled in.`;
}

async function makeCode() {
  const text = $("text").value || " ";
  const level = document.querySelector("input[name=level]:checked").value;
  try {
    const sym = await runtime.call("make", { text, level });
    label.sym = sym;
    label.n = sym.rows.length;
    label.stamps = [];
    label.report = null;
    resetLayers();
    sampleDamage();
    drawLabel();
    $("specs").innerHTML = [
      ["Version", `${sym.version}, ${label.n} × ${label.n} modules`],
      ["Mask", `pattern ${sym.mask}, picked by the standard’s penalty rules`],
      ["Bytes", `${sym.data} of data, ${sym.blocks} × ${sym.ec} check`],
    ]
      .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`)
      .join("");
    await scheduleInspect();
    shootSoon();
  } catch (err) {
    $("decoded").textContent = err.message.includes("fit") ? "That text is too long for a version 10 code at this level." : err.message;
  }
}

$("text").addEventListener("input", debounce(makeCode, 350));
document.querySelectorAll("input[name=level]").forEach((el) => el.addEventListener("change", makeCode));
const noteTool = () => ($("tool-note").textContent = TOOL_NOTES[document.querySelector("input[name=tool]:checked").value]);
document.querySelectorAll("input[name=tool]").forEach((el) => el.addEventListener("change", noteTool));
noteTool();
$("clean").addEventListener("click", () => {
  label.stamps = [];
  resetLayers();
  sampleDamage();
  drawLabel();
  scheduleInspect();
  shootSoon();
});

/* ---------------------------------------------------------------------------
 * Camera: photograph the damaged label, then read the photo.
 * ------------------------------------------------------------------------- */

const camera = { seed: 1, image: null, result: null, busy: false, again: false };

function cameraSettings() {
  return {
    angle: Number($("angle").value),
    tilt: Number($("tilt").value),
    light: Number($("light").value),
    blur: Number($("blur").value),
  };
}

for (const id of ["angle", "tilt", "light", "blur"]) {
  const out = $(`${id}-out`);
  const input = $(id);
  const show = () => (out.textContent = id === "angle" ? `${input.value}°` : input.value);
  show();
  input.addEventListener("input", () => {
    show();
    shootSoon();
  });
}

const shootSoon = debounce(() => shoot(), 250);

async function shoot() {
  if (!label.ink) return;
  if (camera.busy) {
    camera.again = true;
    return;
  }
  camera.busy = true;
  try {
    do {
      camera.again = false;
      const s = cameraSettings();
      const shot = await runtime.call("photo", { ink: label.ink, ...s, noise: 6, seed: camera.seed });
      camera.image = { w: shot.w, h: shot.h, gray: fromBase64(shot.pixels) };
      camera.result = null;
      drawPhoto();
      $("photo-caption").textContent = "Simulated photograph of the label above, 480 × 480 pixels.";
      camera.result = await runtime.call("read_photo", { pixels: shot.pixels, w: shot.w, h: shot.h });
      drawPhoto();
      renderPhotoResult();
    } while (camera.again);
  } catch (err) {
    $("photo-result").textContent = `Error: ${err.message}`;
  } finally {
    camera.busy = false;
  }
}

function drawPhoto() {
  const canvas = $("photo");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.fillStyle = "#1a1916";
  ctx.fillRect(0, 0, width, height);
  if (!camera.image) return;
  const { w, h, gray } = camera.image;
  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const img = off.getContext("2d").createImageData(w, h);
  for (let i = 0; i < gray.length; i++) {
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = gray[i];
    img.data[4 * i + 3] = 255;
  }
  off.getContext("2d").putImageData(img, 0, 0);
  const s = Math.min(width / w, height / h);
  const ox = (width - w * s) / 2;
  const oy = (height - h * s) / 2;
  ctx.drawImage(off, ox, oy, w * s, h * s);
  const res = camera.result;
  if (!res || !res.ok) return;
  ctx.strokeStyle = "#6f95ff";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  res.corners.forEach(([x, y], i) => (i ? ctx.lineTo(ox + x * s, oy + y * s) : ctx.moveTo(ox + x * s, oy + y * s)));
  ctx.closePath();
  ctx.stroke();
  ctx.lineWidth = 2;
  for (const [x, y] of res.finders) {
    ctx.beginPath();
    ctx.arc(ox + x * s, oy + y * s, 14, 0, Math.PI * 2);
    ctx.stroke();
  }
}

function renderPhotoResult() {
  const res = camera.result;
  const box = $("photo-result");
  if (!res) return;
  if (!res.ok) {
    box.innerHTML = `<p class="said bad">${escapeHtml(res.problem)}</p><dl><dt>Time</dt><dd>${Math.round(res.ms)} ms</dd></dl>`;
    return;
  }
  const corrected = res.corrected.reduce((a, b) => a + b, 0);
  const erased = res.erased.reduce((a, b) => a + b, 0);
  box.innerHTML =
    `<p class="said">“${escapeHtml(res.text)}”</p><dl>` +
    `<dt>Found</dt><dd>version ${res.version}, level ${res.level}</dd>` +
    `<dt>Pattern fit</dt><dd>${Math.round(100 * res.fit)}% of the fixed modules line up</dd>` +
    `<dt>Repairs</dt><dd>${corrected ? `${plural(corrected, "byte")} put right${erased ? `, ${erased} of them flagged unsure first` : ""}` : "none needed"}</dd>` +
    `<dt>Time</dt><dd>${Math.round(res.ms)} ms in Python</dd></dl>`;
}

$("reshoot").addEventListener("click", () => {
  camera.seed += 1;
  $("angle").value = Math.floor(Math.random() * 360);
  $("angle-out").textContent = `${$("angle").value}°`;
  shoot();
});

$("upload").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const bitmap = await createImageBitmap(file);
    const s = Math.min(1, 720 / Math.max(bitmap.width, bitmap.height));
    const w = Math.round(bitmap.width * s);
    const h = Math.round(bitmap.height * s);
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    const ctx = off.getContext("2d");
    ctx.drawImage(bitmap, 0, 0, w, h);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const gray = new Uint8Array(w * h);
    for (let i = 0; i < gray.length; i++) gray[i] = Math.round(0.299 * rgba[4 * i] + 0.587 * rgba[4 * i + 1] + 0.114 * rgba[4 * i + 2]);
    camera.image = { w, h, gray };
    camera.result = null;
    drawPhoto();
    $("photo-caption").textContent = `Your photo, scaled to ${w} × ${h} pixels. Nothing leaves your browser.`;
    $("photo-result").textContent = "Reading…";
    camera.result = await runtime.call("read_photo", { pixels: toBase64(gray), w, h });
    drawPhoto();
    renderPhotoResult();
  } catch (err) {
    $("photo-result").textContent = `Couldn’t open that image: ${err.message}`;
  }
  e.target.value = "";
});

/* ---------------------------------------------------------------------------
 * Reed–Solomon step by step.
 * ------------------------------------------------------------------------- */

const steps = { message: "HELLO", nsym: 6, codeword: null, received: null, erasures: new Set(), trace: null };

async function initSteps() {
  const first = await runtime.call("rs_trace", { message: steps.message, nsym: steps.nsym, received: Array(11).fill(0), erasures: [] });
  steps.codeword = first.codeword;
  steps.received = [...first.codeword];
  await traceSteps();
}

async function traceSteps() {
  steps.trace = await runtime.call("rs_trace", {
    message: steps.message,
    nsym: steps.nsym,
    received: steps.received,
    erasures: [...steps.erasures].sort((a, b) => a - b),
  });
  renderTape();
  renderWorkings();
}

function renderTape() {
  const tape = $("tape");
  tape.innerHTML = "";
  const k = steps.message.length;
  const found = new Set(steps.trace?.ok ? steps.trace.positions : []);
  steps.received.forEach((b, i) => {
    const hit = b !== steps.codeword[i];
    const gap = steps.erasures.has(i);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = ["byte", i >= k ? "check" : "", hit && !gap ? "hit" : "", gap ? "gap" : "", found.has(i) ? "found" : ""].join(" ").trim();
    const ch = i < k ? (gap ? "?" : b >= 32 && b < 127 ? String.fromCharCode(b) : "·") : "";
    btn.innerHTML = `<span class="hex">${gap ? "??" : hex(b)}</span><span class="char">${escapeHtml(ch) || "&nbsp;"}</span><span class="pos">${i}</span>`;
    btn.setAttribute(
      "aria-label",
      `Byte ${i}, ${i < k ? "message" : "check"}, ${gap ? "marked unreadable" : `value ${hex(b)}`}${hit ? ", garbled" : ""}. Press to garble or restore; press Shift to mark unreadable.`,
    );
    btn.addEventListener("click", (e) => (e.shiftKey ? toggleGap(i) : toggleHit(i)));
    btn.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      toggleGap(i);
    });
    let timer;
    btn.addEventListener("touchstart", () => (timer = setTimeout(() => ((timer = "long"), toggleGap(i)), 500)), { passive: true });
    btn.addEventListener("touchend", (e) => {
      if (timer === "long") e.preventDefault();
      clearTimeout(timer);
    });
    tape.append(btn);
  });
}

function toggleHit(i) {
  if (steps.erasures.has(i)) steps.erasures.delete(i);
  if (steps.received[i] !== steps.codeword[i]) steps.received[i] = steps.codeword[i];
  else steps.received[i] = steps.codeword[i] ^ (1 + Math.floor(Math.random() * 255));
  traceSteps();
}

function toggleGap(i) {
  if (steps.erasures.has(i)) {
    steps.erasures.delete(i);
    steps.received[i] = steps.codeword[i];
  } else {
    steps.erasures.add(i);
    steps.received[i] = steps.codeword[i] ^ (1 + Math.floor(Math.random() * 255));
  }
  traceSteps();
}

$("tape-reset").addEventListener("click", () => {
  steps.received = [...steps.codeword];
  steps.erasures.clear();
  traceSteps();
});

function poly(coeffs) {
  // Lowest power first.
  return coeffs
    .map((c, i) => (c === 0 ? null : i === 0 ? hex(c) : `${c === 1 ? "" : hex(c)}x${i > 1 ? sup(i) : ""}`))
    .filter(Boolean)
    .join(" + ");
}

function renderWorkings() {
  const t = steps.trace;
  const S = t.syndromes;
  const clean = S.every((s) => s === 0);
  const gaps = [...steps.erasures].sort((a, b) => a - b);
  const items = [];
  items.push(
    `<li><h3>Syndromes</h3><p>Evaluate the received word at the six roots of the generator, α⁰ to α⁵. A clean codeword gives all zeros; anything else is the damage talking.</p>` +
      `<p class="math">${S.map((s, j) => `S${sub(j)} = ${s ? `<b>${hex(s)}</b>` : "00"}`).join(", ")}</p></li>`,
  );
  if (clean) {
    items.push(`<li><h3>Error locator</h3><p>Nothing to locate.</p><p class="math">Λ(x) = 1</p></li>`);
    items.push(`<li><h3>Where</h3><p>No positions to find.</p></li>`);
    items.push(`<li><h3>How much</h3><p>The message reads “${escapeHtml(steps.message)}” as sent.</p></li>`);
  } else {
    const seed = gaps.length
      ? `It starts from the ${plural(gaps.length, "known gap")}, at ${gaps.join(", ")}, so it only has to explain what’s left.`
      : "";
    items.push(
      `<li><h3>Error locator</h3><p>Berlekamp–Massey finds the shortest recurrence that generates the syndromes. Its polynomial Λ(x) has a root for every damaged position. ${seed}</p>` +
        (t.ok ? `<p class="math">Λ(x) = <b>${poly(t.locator)}</b>, degree ${t.locator.length - 1}</p>` : `<p class="math bad">${escapeHtml(t.problem)}</p>`) +
        `</li>`,
    );
    if (t.ok) {
      items.push(
        `<li><h3>Where</h3><p>Chien search tries every position i and keeps those where Λ(α<sup>−(n−1−i)</sup>) = 0.</p>` +
          `<p class="math">Roots at positions <b>${t.positions.join(", ")}</b></p></li>`,
      );
      items.push(
        `<li><h3>How much</h3><p>Forney’s formula gives each error’s value from the evaluator Ω(x) = S(x)Λ(x) mod x⁶. XOR it back in.</p>` +
          `<p class="math">${t.positions.map((p, j) => `byte ${p}: ${hex(steps.received[p])} ⊕ <b>${hex(t.magnitudes[j])}</b> = ${hex(t.corrected[p])}`).join("<br />")}</p>` +
          `<p class="math">The message reads “${escapeHtml(t.message)}”${t.matches ? "" : ` <span class="bad">— a different codeword: there was more damage than six check bytes can resolve</span>`}.</p></li>`,
      );
    } else {
      const errs = t.n ? [...steps.received.keys()].filter((i) => steps.received[i] !== steps.codeword[i] && !steps.erasures.has(i)).length : 0;
      items.push(
        `<li><h3>Where</h3><p class="bad">Stopped. ${plural(errs, "hidden error")} and ${plural(gaps.length, "gap")} cost ${2 * errs + gaps.length}; six check bytes cover 6.</p></li>`,
      );
      items.push(`<li><h3>How much</h3><p>The decoder reports failure rather than guessing.</p></li>`);
    }
  }
  $("workings").innerHTML = items.join("");
}

/* ---------------------------------------------------------------------------
 * The channel: a picture through Gaussian noise, three ways, and the curves.
 * ------------------------------------------------------------------------- */

const PIC_W = 160;
const PIC_H = 56;
const channel = { bits: null, results: {}, curves: null, live: [], busy: false, again: false };

function makePicture() {
  const c = document.createElement("canvas");
  c.width = PIC_W;
  c.height = PIC_H;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#000";
  const text = "Shannon 1948";
  const font = (px) => `900 ${px}px "Big Shoulders Display", "Arial Narrow", sans-serif`;
  ctx.font = font(40);
  const px = Math.min(44, Math.floor((40 * (PIC_W - 10)) / ctx.measureText(text).width));
  ctx.font = font(px);
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, PIC_W / 2, PIC_H / 2 + 2);
  const data = ctx.getImageData(0, 0, PIC_W, PIC_H).data;
  let bits = "";
  for (let i = 0; i < PIC_W * PIC_H; i++) bits += data[4 * i + 3] > 110 ? "1" : "0";
  return bits;
}

function drawBits(id, bits, reference) {
  const canvas = $(id);
  canvas.width = PIC_W;
  canvas.height = PIC_H;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(PIC_W, PIC_H);
  const paper = hexRgb(cssColor("--label"));
  const ink = hexRgb(cssColor("--print"));
  const wrong = hexRgb(cssColor("--stamp"));
  for (let i = 0; i < PIC_W * PIC_H; i++) {
    const on = bits[i] === "1";
    const bad = reference && bits[i] !== reference[i];
    const col = bad && on ? wrong : on ? ink : paper;
    img.data.set([...col, 255], 4 * i);
  }
  ctx.putImageData(img, 0, 0);
}

const sendSoon = debounce(() => send(), 200);

async function send() {
  if (!channel.bits) return;
  if (channel.busy) {
    channel.again = true;
    return;
  }
  channel.busy = true;
  try {
    do {
      channel.again = false;
      const ebn0 = Number($("snr").value);
      const seed = 7 + Math.round(ebn0 * 4);
      const total = channel.bits.length;
      await Promise.all(
        ["uncoded", "ldpc", "polar"].map(async (scheme) => {
          const out = await pool.call("transmit", { bits: channel.bits, scheme, ebn0, seed });
          channel.results[scheme] = out;
          drawBits(`rx-${scheme}`, out.bits, channel.bits);
          const what = out.errors ? `${plural(out.errors, "bit")} of ${total.toLocaleString()} wrong` : `every one of ${total.toLocaleString()} bits right`;
          $(`rx-${scheme}-note`).textContent =
            scheme === "uncoded" ? what : `${what}; the channel flipped ${out.flipped.toLocaleString()} coded bits`;
        }),
      );
      drawCurves();
    } while (channel.again);
  } catch (err) {
    $("rx-uncoded-note").textContent = `Error: ${err.message}`;
  } finally {
    channel.busy = false;
  }
}

$("snr").addEventListener("input", () => {
  $("snr-out").textContent = `${formatNumber(Number($("snr").value))} dB`;
  drawCurves();
  sendSoon();
});
$("snr-out").textContent = `${$("snr").value} dB`;

const SERIES = [
  { key: "uncoded", name: "No code", color: "--print-soft" },
  { key: "rs", name: "Reed–Solomon (255, 223)", color: "--coffee" },
  { key: "polar", name: "Polar, N = 1024", color: "--polar" },
  { key: "ldpc", name: "LDPC, n = 1008", color: "--pen" },
];

function seriesColor(s) {
  return s.color === "--polar" ? "#2f7d5b" : cssColor(s.color);
}

function drawCurves() {
  const canvas = $("ber");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  if (!channel.curves) return;
  const pad = { l: 56, r: 16, t: 12, b: 40 };
  const X0 = -1;
  const X1 = 10;
  const Y0 = -6;
  const Y1 = 0;
  const px = (x) => pad.l + ((x - X0) / (X1 - X0)) * (width - pad.l - pad.r);
  const py = (b) => pad.t + ((Y1 - Math.log10(b)) / (Y1 - Y0)) * (height - pad.t - pad.b);
  const ink = cssColor("--print");
  const soft = cssColor("--print-soft");
  const rule = cssColor("--rule");
  ctx.font = `500 12px "Instrument Sans", system-ui, sans-serif`;
  ctx.lineWidth = 1;
  for (let e = Y0; e <= Y1; e++) {
    ctx.strokeStyle = rule;
    ctx.beginPath();
    ctx.moveTo(pad.l, py(10 ** e));
    ctx.lineTo(width - pad.r, py(10 ** e));
    ctx.stroke();
    ctx.fillStyle = soft;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(e === 0 ? "1" : `10${sup(e)}`, pad.l - 8, py(10 ** e));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let x = 0; x <= X1; x += 2) {
    ctx.fillStyle = soft;
    ctx.fillText(`${x}`, px(x), height - pad.b + 8);
  }
  ctx.fillText("Eb/N0 (dB)", px((X0 + X1) / 2), height - 16);

  const lim = channel.curves.ber.limits;
  ctx.strokeStyle = ink;
  ctx.setLineDash([2, 4]);
  ctx.beginPath();
  ctx.moveTo(px(lim.shannon_half), pad.t);
  ctx.lineTo(px(lim.shannon_half), height - pad.b);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.save();
  ctx.translate(px(lim.shannon_half) - 6, height - pad.b - 6);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillStyle = ink;
  ctx.fillText("Shannon limit", 0, 0);
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, width - pad.l - pad.r, height - pad.t - pad.b);
  ctx.clip();
  for (const s of SERIES) {
    const pts = channel.curves.ber[s.key].filter((p) => p[1] > 0 && (p.length < 4 || p[3] >= 5));
    if (!pts.length) continue;
    ctx.strokeStyle = ctx.fillStyle = seriesColor(s);
    ctx.lineWidth = 2.25;
    ctx.beginPath();
    pts.forEach(([x, b], i) => (i ? ctx.lineTo(px(x), py(b)) : ctx.moveTo(px(x), py(b))));
    ctx.stroke();
    if (s.key !== "uncoded")
      for (const [x, b] of pts) {
        ctx.beginPath();
        ctx.arc(px(x), py(b), 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
  }
  for (const p of channel.live) {
    const s = SERIES.find((q) => q.key === p.scheme);
    ctx.strokeStyle = seriesColor(s);
    ctx.lineWidth = 2;
    const y = p.errors ? py(p.errors / p.bits) : py(1 / p.bits);
    ctx.beginPath();
    ctx.arc(px(p.ebn0), y, 6, 0, Math.PI * 2);
    ctx.stroke();
    if (!p.errors) {
      ctx.beginPath();
      ctx.moveTo(px(p.ebn0), y + 6);
      ctx.lineTo(px(p.ebn0), y + 18);
      ctx.moveTo(px(p.ebn0) - 4, y + 13);
      ctx.lineTo(px(p.ebn0), y + 18);
      ctx.lineTo(px(p.ebn0) + 4, y + 13);
      ctx.stroke();
    }
  }
  ctx.restore();

  // Labels at the end of each curve instead of a legend.
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.font = `600 12px "Instrument Sans", system-ui, sans-serif`;
  for (const s of SERIES) {
    const pts = channel.curves.ber[s.key].filter((p) => p[1] > 0 && (p.length < 4 || p[3] >= 5));
    if (!pts.length) continue;
    let [x, b] = pts[pts.length - 1];
    if (s.key === "uncoded") [x, b] = pts.find((p) => p[1] < 3e-3) || pts[pts.length - 1];
    ctx.fillStyle = seriesColor(s);
    const tx = Math.min(px(x) + 8, width - pad.r - ctx.measureText(s.name).width);
    ctx.fillText(s.name, tx, Math.min(py(Math.max(b, 1e-6)) + (s.key === "uncoded" ? -12 : 0), height - pad.b - 8));
  }

  const now = Number($("snr").value);
  ctx.strokeStyle = ink;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(px(now), pad.t);
  ctx.lineTo(px(now), height - pad.b);
  ctx.stroke();
  ctx.fillStyle = ink;
  ctx.textAlign = now > 7 ? "right" : "left";
  ctx.textBaseline = "top";
  ctx.fillText(`${formatNumber(now)} dB`, px(now) + (now > 7 ? -6 : 6), pad.t + 2);
}

$("measure").addEventListener("click", async () => {
  const btn = $("measure");
  btn.disabled = true;
  const ebn0 = Number($("snr").value);
  const t0 = performance.now();
  try {
    const jobs = [];
    for (let i = 0; i < 6; i++) {
      jobs.push({ scheme: "ldpc", ebn0, frames: 60, seed: 1000 + i });
      jobs.push({ scheme: "polar", ebn0, frames: 400, seed: 2000 + i });
    }
    btn.textContent = pool.ready.length < pool.size ? "Starting Python workers…" : "Measuring…";
    const out = await pool.map("ber_point", jobs);
    const tally = { ldpc: { errors: 0, bits: 0 }, polar: { errors: 0, bits: 0 } };
    out.forEach((r, i) => {
      const t = tally[jobs[i].scheme];
      t.errors += r.errors;
      t.bits += r.bits;
    });
    channel.live = channel.live.filter((p) => p.ebn0 !== ebn0);
    for (const scheme of ["ldpc", "polar"]) channel.live.push({ scheme, ebn0, ...tally[scheme] });
    drawCurves();
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    const say = (k, name) => (tally[k].errors ? `${name} ${sci(tally[k].errors / tally[k].bits)}` : `${name} no errors in ${tally[k].bits.toLocaleString()} bits`);
    $("ber-caption").textContent = `Measured here at ${formatNumber(ebn0)} dB: ${say("ldpc", "LDPC")}, ${say("polar", "polar")}, on ${pool.ready.length} Python ${pool.ready.length === 1 ? "worker" : "workers"} in ${secs} s. Rings mark your measurements.`;
  } catch (err) {
    $("ber-caption").textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
    btn.textContent = "Measure this point here";
  }
});

/* ---------------------------------------------------------------------------
 * Start-up and redraws.
 * ------------------------------------------------------------------------- */

const redraw = () => {
  drawLabel();
  drawPhoto();
  drawCurves();
  if (channel.bits) {
    drawBits("rx-uncoded", channel.results.uncoded?.bits ?? channel.bits, channel.bits);
    drawBits("rx-ldpc", channel.results.ldpc?.bits ?? channel.bits, channel.bits);
    drawBits("rx-polar", channel.results.polar?.bits ?? channel.bits, channel.bits);
  }
};
onThemeChange(redraw);
new ResizeObserver(debounce(redraw, 80)).observe(document.body);

fetch("../data/curves.json", { cache: "no-cache" })
  .then((r) => r.json())
  .then((data) => {
    channel.curves = data;
    drawCurves();
  })
  .catch(() => ($("ber-caption").textContent = "The measured curves (data/curves.json) couldn’t be loaded."));

document.fonts.ready.then(() => {
  channel.bits = makePicture();
  for (const id of ["rx-uncoded", "rx-ldpc", "rx-polar"]) drawBits(id, channel.bits, channel.bits);
});

runtime.ready.then(async () => {
  await makeCode();
  await initSteps();
  send();
});
