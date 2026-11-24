import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = ["lattice/__init__.py", "lattice/zq.py", "lattice/regev.py", "lattice/lll.py", "lattice/attack.py",
  "lattice/kyber.py", "web/__init__.py", "web/bridge.py"].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every key, ciphertext and reduction on this page is computed in it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});

const reduced = prefersReducedMotion();
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());
const minus = (s) => String(s).replace(/-/g, "−");
const fmt = (x, d = 2) => minus(Number(x).toFixed(d));
const thousands = (x) => Math.round(x).toLocaleString("en-US");
const SUB = "₀₁₂₃₄₅₆₇₈₉";
const pow2 = (e) => `2${String(Math.round(e)).replace(/-/g, "⁻").replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c])}`;

const theme = () => ({
  ink: cssColor("--ink"), soft: cssColor("--ink-soft"), faint: cssColor("--ink-faint"), rule: cssColor("--rule"),
  surface: cssColor("--surface"), cloth: cssColor("--cloth"), indigo: cssColor("--indigo"),
  madder: cssColor("--madder"), weld: cssColor("--weld"), weldBright: cssColor("--weld-bright"),
  thread: cssColor("--thread"), thread2: cssColor("--thread-2"), ok: cssColor("--ok"),
});
let T = theme();

function sciText(x) {
  if (x === 0) return "0";
  if (x >= 0.001) return fmt(x, x >= 0.1 ? 2 : 4);
  const e = Math.floor(Math.log10(x));
  const m = x / 10 ** e;
  return `${m.toFixed(1)} × 10${String(e).replace(/-/g, "⁻").replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c])}`;
}

// ------------------------------------------------------------------------------------------------- charts

/** Draws axes into a canvas and returns coordinate maps. Ticks are given explicitly so every label is chosen. */
function axes(canvas, { x: [x0, x1], y: [y0, y1], xticks, yticks, xlabel, ylabel, logY = false, ylabel2 = null, pad = {} }) {
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const P = { l: 62, r: ylabel2 ? 58 : 16, t: 14, b: 44, ...pad };
  const W = width - P.l - P.r;
  const H = height - P.t - P.b;
  const fy = logY ? (v) => Math.log10(Math.max(v, 1e-300)) : (v) => v;
  const X = (v) => P.l + ((v - x0) / (x1 - x0)) * W;
  const Y = (v) => P.t + H - ((fy(v) - fy(y0)) / (fy(y1) - fy(y0))) * H;
  ctx.font = `12px ${cssColor("--font-text") || "sans-serif"}`;
  ctx.lineWidth = 1;
  ctx.strokeStyle = T.rule;
  ctx.fillStyle = T.soft;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const [v, label] of yticks) {
    const y = Math.round(Y(v)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(P.l, y);
    ctx.lineTo(P.l + W, y);
    ctx.stroke();
    ctx.fillText(label, P.l - 8, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const [v, label] of xticks) {
    const x = X(v);
    ctx.fillText(label, x, P.t + H + 8);
  }
  ctx.fillStyle = T.soft;
  ctx.fillText(xlabel, P.l + W / 2, P.t + H + 26);
  ctx.save();
  ctx.translate(14, P.t + H / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textBaseline = "middle";
  ctx.fillText(ylabel, 0, 0);
  ctx.restore();
  if (ylabel2) {
    ctx.save();
    ctx.translate(width - 12, P.t + H / 2);
    ctx.rotate(Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(ylabel2, 0, 0);
    ctx.restore();
  }
  return { ctx, X, Y, P, W, H, width, height };
}

function line(ctx, pts, color, width = 2, dash = []) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke();
  ctx.restore();
}

function label(ctx, text, x, y, color, align = "left") {
  ctx.save();
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x, y);
  ctx.restore();
}

// ------------------------------------------------------------------------------------------------- the loom

const cloth = $("cloth");
const START = [[8, 23], [5, 17]]; // the lattice of (4, 1), (−1, 5), seen through a bad basis
const loom = { basis: START.map((r) => r.slice()), shown: START.map((r) => r.slice()), scale: 8, drag: null, busy: false };

function gso(B) {
  const [a, b] = B;
  const n1 = a[0] * a[0] + a[1] * a[1];
  const mu = (b[0] * a[0] + b[1] * a[1]) / n1;
  const s = [b[0] - mu * a[0], b[1] - mu * a[1]];
  return { n1, n2: s[0] * s[0] + s[1] * s[1], mu, star: s };
}

function showReadouts(B, delta = 0.99) {
  const g = gso(B);
  const det = Math.abs(B[0][0] * B[1][1] - B[0][1] * B[1][0]);
  $("r-b1").textContent = `(${minus(B[0][0])}, ${minus(B[0][1])})  length ${fmt(Math.sqrt(g.n1), 2)}`;
  $("r-b2").textContent = `(${minus(B[1][0])}, ${minus(B[1][1])})  length ${fmt(Math.hypot(...B[1]), 2)}`;
  $("r-mu").textContent = fmt(g.mu, 3);
  $("r-det").textContent = String(det);
  const size = Math.abs(g.mu) <= 0.5 + 1e-12;
  const lov = g.n2 >= (delta - g.mu * g.mu) * g.n1 - 1e-9;
  for (const [id, ok] of [["r-size", size], ["r-lovasz", lov]]) {
    $(id).textContent = ok ? "holds" : "fails";
    $(id).dataset.ok = String(ok);
  }
}

function fitScale() {
  const { width, height } = cloth.getBoundingClientRect();
  const need = Math.max(...loom.basis.flat().map(Math.abs), 12) * 1.18;
  loom.scale = Math.max(5, Math.min(22, Math.min(width / 2, height / 2) / need));
}

function drawCloth() {
  const { ctx, width, height } = fitCanvas(cloth);
  ctx.clearRect(0, 0, width, height);
  const s = loom.scale;
  const cx = width / 2;
  const cy = height / 2;
  const P = (v) => [cx + v[0] * s, cy - v[1] * s];
  const [a, b] = loom.shown;
  const det = a[0] * b[1] - a[1] * b[0];
  if (Math.abs(det) < 1e-9) return;
  // coefficient ranges that cover the visible window
  // [i j] = v·B⁻¹ for the point v = i·b₁ + j·b₂
  const inv = [[b[1] / det, -b[0] / det], [-a[1] / det, a[0] / det]];
  const corners = [[-cx / s, -cy / s], [cx / s, -cy / s], [-cx / s, cy / s], [cx / s, cy / s]];
  const co = corners.map(([x, y]) => [x * inv[0][0] + y * inv[0][1], x * inv[1][0] + y * inv[1][1]]);
  const iMin = Math.floor(Math.min(...co.map((c) => c[0]))) - 1;
  const iMax = Math.ceil(Math.max(...co.map((c) => c[0]))) + 1;
  const jMin = Math.floor(Math.min(...co.map((c) => c[1]))) - 1;
  const jMax = Math.ceil(Math.max(...co.map((c) => c[1]))) + 1;
  const far = 4 * Math.max(width, height) / s;

  // the fundamental cell, faintly filled
  ctx.fillStyle = "rgba(238, 229, 207, 0.08)";
  ctx.beginPath();
  [[0, 0], a, [a[0] + b[0], a[1] + b[1]], b].forEach((v, i) => (i ? ctx.lineTo(...P(v)) : ctx.moveTo(...P(v))));
  ctx.fill();

  const threads = (dir, idxMin, idxMax, other, color) => {
    if (idxMax - idxMin > 400) return; // a very skewed basis: the threads merge into a sheen anyway
    const L = Math.hypot(...dir);
    const u = [dir[0] / L, dir[1] / L];
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    for (let k = idxMin; k <= idxMax; k++) {
      // centre each segment on the line's closest point to the origin, so it always spans the view
      const q0 = [k * other[0], k * other[1]];
      const t = q0[0] * u[0] + q0[1] * u[1];
      const p = [q0[0] - t * u[0], q0[1] - t * u[1]];
      ctx.moveTo(...P([p[0] - far * u[0], p[1] - far * u[1]]));
      ctx.lineTo(...P([p[0] + far * u[0], p[1] + far * u[1]]));
    }
    ctx.stroke();
  };
  threads(a, jMin, jMax, b, "rgba(224, 172, 42, 0.32)"); // along b₁, one per multiple of b₂
  threads(b, iMin, iMax, a, "rgba(159, 180, 214, 0.34)"); // along b₂

  // crossings
  if ((iMax - iMin) * (jMax - jMin) < 60000) {
    ctx.fillStyle = "rgba(238, 229, 207, 0.92)";
    for (let i = iMin; i <= iMax; i++) {
      for (let j = jMin; j <= jMax; j++) {
        const x = cx + (i * a[0] + j * b[0]) * s;
        const y = cy - (i * a[1] + j * b[1]) * s;
        if (x < -4 || y < -4 || x > width + 4 || y > height + 4) continue;
        ctx.fillRect(x - 1.6, y - 1.6, 3.2, 3.2);
      }
    }
  }

  // Gram–Schmidt: the part of b₂ at right angles to b₁
  const g = gso(loom.shown);
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(159, 180, 214, 0.75)";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(...P([g.mu * a[0], g.mu * a[1]]));
  ctx.lineTo(...P(b));
  ctx.stroke();
  ctx.restore();

  const arrow = (v, color, name) => {
    const [x0, y0] = P([0, 0]);
    const [x1, y1] = P(v);
    const ang = Math.atan2(y1 - y0, x1 - x0);
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 3.2;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1 - 8 * Math.cos(ang), y1 - 8 * Math.sin(ang));
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - 13 * Math.cos(ang - 0.42), y1 - 13 * Math.sin(ang - 0.42));
    ctx.lineTo(x1 - 13 * Math.cos(ang + 0.42), y1 - 13 * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.font = "600 15px 'Zilla Slab', Georgia, serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(name, x1 + 8, y1 - 10);
  };
  arrow(b, "#b9cbe6", "b₂");
  arrow(a, "#f0bd3c", "b₁");
  ctx.fillStyle = "#eee5cf";
  ctx.beginPath();
  ctx.arc(cx, cy, 4, 0, 2 * Math.PI);
  ctx.fill();
}

function setBasis(B, { animate = true } = {}) {
  const from = loom.shown.map((r) => r.slice());
  loom.basis = B.map((r) => r.slice());
  showReadouts(B);
  if (!animate || reduced) {
    loom.shown = B.map((r) => r.slice());
    drawCloth();
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    const t0 = performance.now();
    const dur = 520;
    const frame = (now) => {
      const t = Math.min(1, (now - t0) / dur);
      const e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
      loom.shown = from.map((r, i) => r.map((v, j) => v + (B[i][j] - v) * e));
      drawCloth();
      if (t < 1) requestAnimationFrame(frame);
      else resolve();
    };
    requestAnimationFrame(frame);
  });
}

const wait = (ms) => new Promise((r) => setTimeout(r, reduced ? 0 : ms));

function shortestIsFirst(B) {
  const n1 = B[0][0] ** 2 + B[0][1] ** 2;
  for (let i = -30; i <= 30; i++) {
    for (let j = -30; j <= 30; j++) {
      if (!i && !j) continue;
      const x = i * B[0][0] + j * B[1][0];
      const y = i * B[0][1] + j * B[1][1];
      if (x * x + y * y < n1) return false;
    }
  }
  return true;
}

async function reduce() {
  if (loom.busy) return;
  loom.busy = true;
  $("reduce").disabled = true;
  $("scramble").disabled = true;
  const list = $("steps");
  list.innerHTML = "";
  try {
    const r = await runtime.call("reduce2d", { basis: loom.basis });
    if (r.error) {
      list.innerHTML = `<li>${r.error}</li>`;
      return;
    }
    let prev = r.steps[0].basis;
    for (const st of r.steps.slice(1)) {
      const li = document.createElement("li");
      if (st.kind === "reduce") {
        const d = [prev[1][0] - st.basis[1][0], prev[1][1] - st.basis[1][1]];
        const k = prev[0][0] !== 0 ? d[0] / prev[0][0] : d[1] / prev[0][1];
        li.textContent = `Size-reduce: b₂ ← b₂ ${k >= 0 ? "−" : "+"} ${Math.abs(k)}·b₁`;
      } else {
        li.textContent = "Lovász fails, so swap: b₁ ↔ b₂";
      }
      [...list.children].forEach((c) => (c.dataset.current = "false"));
      li.dataset.current = "true";
      list.append(li);
      list.scrollTop = list.scrollHeight;
      await setBasis(st.basis);
      await wait(260);
      prev = st.basis;
    }
    const li = document.createElement("li");
    const n = r.steps.length - 1;
    li.textContent = `Reduced in ${n} step${n === 1 ? "" : "s"}. ${shortestIsFirst(loom.basis) ? "b₁ is a shortest vector of the lattice." : ""}`;
    [...list.children].forEach((c) => (c.dataset.current = "false"));
    li.dataset.current = "true";
    list.append(li);
  } catch (err) {
    list.innerHTML = `<li>Python stopped: ${err.message}</li>`;
  } finally {
    loom.busy = false;
    $("reduce").disabled = false;
    $("scramble").disabled = false;
  }
}

function scramble() {
  if (loom.busy) return;
  // multiply by random shears: a unimodular change of basis, so the lattice and the cell area stay the same
  const limit = Math.floor(Math.min(cloth.clientWidth / 2, cloth.clientHeight / 2) / loom.scale / 1.1);
  let B = loom.basis.map((r) => r.slice());
  for (let tries = 0; tries < 200; tries++) {
    const C = B.map((r) => r.slice());
    const i = Math.random() < 0.5 ? 0 : 1;
    const k = (Math.random() < 0.5 ? -1 : 1) * (1 + Math.floor(Math.random() * 2));
    C[i] = [C[i][0] + k * C[1 - i][0], C[i][1] + k * C[1 - i][1]];
    if (Math.max(...C.flat().map(Math.abs)) > limit) continue;
    B = C;
    const len = Math.min(Math.hypot(...B[0]), Math.hypot(...B[1]));
    if (len > limit * 0.55 && Math.abs(gso(B).mu) > 0.5) break;
  }
  $("steps").innerHTML = "";
  setBasis(B);
}

// dragging the arrowheads
function pointerPos(e) {
  const r = cloth.getBoundingClientRect();
  return [e.clientX - r.left, e.clientY - r.top];
}

cloth.addEventListener("pointerdown", (e) => {
  if (loom.busy) return;
  const [px, py] = pointerPos(e);
  const { width, height } = cloth.getBoundingClientRect();
  let best = null;
  loom.basis.forEach((v, i) => {
    const d = Math.hypot(width / 2 + v[0] * loom.scale - px, height / 2 - v[1] * loom.scale - py);
    if (d < 26 && (!best || d < best.d)) best = { i, d };
  });
  if (!best) return;
  loom.drag = best.i;
  cloth.setPointerCapture(e.pointerId);
  cloth.classList.add("dragging");
  $("cloth-hint").hidden = true;
});

cloth.addEventListener("pointermove", (e) => {
  if (loom.drag === null) return;
  const [px, py] = pointerPos(e);
  const { width, height } = cloth.getBoundingClientRect();
  const v = [Math.round((px - width / 2) / loom.scale), Math.round((height / 2 - py) / loom.scale)];
  const B = loom.basis.map((r) => r.slice());
  B[loom.drag] = v;
  if (B[0][0] * B[1][1] - B[0][1] * B[1][0] === 0) return;
  if (B[loom.drag][0] === loom.basis[loom.drag][0] && B[loom.drag][1] === loom.basis[loom.drag][1]) return;
  $("steps").innerHTML = "";
  setBasis(B, { animate: false });
});

const endDrag = () => {
  loom.drag = null;
  cloth.classList.remove("dragging");
};
cloth.addEventListener("pointerup", endDrag);
cloth.addEventListener("pointercancel", endDrag);

$("reduce").addEventListener("click", reduce);
$("scramble").addEventListener("click", scramble);
ready.then(() => ($("reduce").disabled = false));

// ------------------------------------------------------------------------------------------------- the hoop

const hoopState = { data: null };

function drawHoop() {
  const canvas = $("hoop");
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const cx = width / 2;
  const cy = height / 2;
  const R = Math.min(width, height) / 2 - 38;
  const d = hoopState.data;
  const q = d ? d.q : 3329;
  const ang = (x) => -Math.PI / 2 + (2 * Math.PI * x) / q;

  // the two decision halves: reads 0 around the top, reads 1 around the bottom
  const lo = d ? d.window[0] : -831;
  const hi = d ? d.window[1] : 832;
  ctx.fillStyle = "rgba(127, 140, 170, 0.12)";
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, R - 4, ang(lo - 0.5), ang(hi + 0.5));
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = "rgba(224, 172, 42, 0.14)";
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, R - 4, ang(hi + 0.5), ang(q + lo - 0.5));
  ctx.closePath();
  ctx.fill();

  // the hoop itself: two wooden rings
  for (const [r, w] of [[R, 5], [R + 7, 2]]) {
    ctx.strokeStyle = T.weld;
    ctx.globalAlpha = r === R ? 0.85 : 0.55;
    ctx.lineWidth = w;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // decision boundaries
  ctx.strokeStyle = T.soft;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 4]);
  for (const x of [lo - 0.5, hi + 0.5]) {
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + (R - 4) * Math.cos(ang(x)), cy + (R - 4) * Math.sin(ang(x)));
    ctx.stroke();
  }
  ctx.setLineDash([]);

  ctx.font = `12px 'Libre Franklin', sans-serif`;
  ctx.fillStyle = T.soft;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("0", cx, cy - R - 18);
  ctx.fillText("q/2", cx, cy + R + 18);
  ctx.fillText("q/4", cx + R + 18, cy);
  ctx.fillText("3q/4", cx - R - 20, cy);
  ctx.fillStyle = T.ink;
  ctx.font = `600 14px 'Zilla Slab', Georgia, serif`;
  ctx.fillText("reads 0", cx, cy - R * 0.45);
  ctx.fillText("reads 1", cx, cy + R * 0.45);

  if (!d) return;
  // one stitch per bit, staggered inward so they don't overprint
  d.phase.forEach((x, i) => {
    const rr = R - 14 - (i % 6) * 5;
    const a = ang(x);
    const px = cx + rr * Math.cos(a);
    const py = cy + rr * Math.sin(a);
    const wrong = d.decrypted[i] !== d.bits[i];
    if (wrong) {
      ctx.strokeStyle = T.madder;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(px - 4, py - 4);
      ctx.lineTo(px + 4, py + 4);
      ctx.moveTo(px + 4, py - 4);
      ctx.lineTo(px - 4, py + 4);
      ctx.stroke();
    } else if (d.bits[i]) {
      ctx.fillStyle = T.weld;
      ctx.beginPath();
      ctx.arc(px, py, 2.6, 0, 2 * Math.PI);
      ctx.fill();
    } else {
      ctx.fillStyle = T.ink;
      ctx.beginPath();
      ctx.arc(px, py, 2.6, 0, 2 * Math.PI);
      ctx.fill();
    }
  });
}

function showDecrypted(d, original) {
  const out = $("dec-text");
  out.textContent = "";
  // compare byte by byte so a wrong bit marks the character it landed in
  const enc = new TextEncoder().encode(original);
  const bytes = [];
  for (let i = 0; i < d.decrypted.length; i += 8) {
    let v = 0;
    for (let k = 0; k < 8; k++) v |= d.decrypted[i + k] << k;
    bytes.push(v);
  }
  const text = new TextDecoder("utf-8", { fatal: false }).decode(new Uint8Array(bytes));
  if (bytes.every((v, i) => v === enc[i])) {
    out.textContent = text;
    return;
  }
  // mark the corrupted bytes, showing each as the character it became (or · when unprintable)
  bytes.forEach((v, i) => {
    const ch = v >= 32 && v < 127 ? String.fromCharCode(v) : "·";
    if (v === enc[i]) out.append(document.createTextNode(ch));
    else {
      const m = document.createElement("mark");
      m.textContent = ch;
      out.append(m);
    }
  });
}

let regevSeq = 0;
async function runRegev() {
  const sigma = Number($("sigma").value);
  $("sigma-out").textContent = String(sigma);
  const text = $("msg").value || " ";
  const id = ++regevSeq;
  try {
    const d = await runtime.call("regev", { text, sigma, seed: 7 });
    if (id !== regevSeq) return;
    hoopState.data = d;
    drawHoop();
    showDecrypted(d, text);
    const nb = d.bits.length;
    $("enc-stats").innerHTML =
      `Public key: ${thousands(d.key_numbers)} numbers mod ${d.q}. Your ${nb} bits became ${thousands(d.cipher_numbers)} numbers, ` +
      `${d.n + 1} for every bit. <strong>${d.wrong} of ${nb}</strong> came back wrong. ` +
      `Chance a bit fails at σ = ${sigma}: ${sciText(d.rate)} (${d.rate_kind}); guaranteed below ${sciText(d.bound)}.`;
    sigmaMarker = sigma;
    drawFailChart();
  } catch (err) {
    $("enc-stats").textContent = `Python stopped: ${err.message}`;
  }
}

const runRegevSoon = debounce(runRegev, 90);
$("sigma").addEventListener("input", () => {
  $("sigma-out").textContent = $("sigma").value;
  runRegevSoon();
});
$("msg").addEventListener("input", runRegevSoon);
ready.then(runRegev);

let sigmaMarker = 8;
let M = null;

function drawFailChart() {
  if (!M) return;
  const f = M.failure;
  const canvas = $("fail-chart");
  const yt = [[1, "1"], [1e-2, "10⁻²"], [1e-4, "10⁻⁴"], [1e-6, "10⁻⁶"], [1e-8, "10⁻⁸"], [1e-10, "10⁻¹⁰"]];
  const xt = [0, 10, 20, 30, 40, 50, 60].map((v) => [v, String(v)]);
  const { ctx, X, Y, P, H } = axes(canvas, { x: [0, 66], y: [1e-11, 1.5], logY: true, xticks: xt, yticks: yt,
    xlabel: "noise width σ", ylabel: "chance a bit fails" });
  line(ctx, f.rows.filter((r) => r.bound > 1e-12).map((r) => [X(r.sigma), Y(Math.min(r.bound, 1))]), T.soft, 1.6, [6, 4]);
  const pts = f.rows.filter((r) => r.exact > 1e-12).map((r) => [X(r.sigma), Y(r.exact)]);
  line(ctx, pts, T.ink, 2);
  for (const r of f.rows) {
    if (r.measured <= 0) continue;
    const x = X(r.sigma);
    const y1 = Y(Math.max(r.measured - 2 * r.stderr, 1e-11));
    const y2 = Y(r.measured + 2 * r.stderr);
    line(ctx, [[x, y1], [x, y2]], T.weld, 1.5);
    ctx.fillStyle = T.weld;
    ctx.beginPath();
    ctx.arc(x, Y(r.measured), 4, 0, 2 * Math.PI);
    ctx.fill();
  }
  const sx = X(sigmaMarker);
  line(ctx, [[sx, P.t], [sx, P.t + H]], T.madder, 1.5, [4, 3]);
  label(ctx, `σ = ${sigmaMarker}`, sx + 6, P.t + H - 12, T.madder);
  const lx = X(1.5);
  const ly = [Y(1e-2), Y(10 ** -3.2), Y(10 ** -4.4)];
  line(ctx, [[lx, ly[0]], [lx + 22, ly[0]]], T.soft, 1.6, [6, 4]);
  label(ctx, "guaranteed bound", lx + 28, ly[0], T.ink);
  line(ctx, [[lx, ly[1]], [lx + 22, ly[1]]], T.ink, 2);
  label(ctx, "exact", lx + 28, ly[1], T.ink);
  ctx.fillStyle = T.weld;
  ctx.beginPath();
  ctx.arc(lx + 11, ly[2], 4, 0, 2 * Math.PI);
  ctx.fill();
  label(ctx, "measured, ±2 standard errors", lx + 28, ly[2], T.ink);
}

// ------------------------------------------------------------------------------------------------- the attack

let lastAttack = null;
const myRuns = [];

function drawProfile() {
  const canvas = $("profile");
  const a = lastAttack;
  if (!a) {
    const { ctx, width, height } = fitCanvas(canvas);
    ctx.clearRect(0, 0, width, height);
    label(ctx, "Run the attack to see the basis before and after LLL.", 12, height / 2, T.soft);
    return;
  }
  const d = a.before.length;
  const all = a.before.concat(a.after);
  const ymax = Math.ceil(Math.max(...all) + 0.5);
  const ymin = Math.floor(Math.min(...all, 0) - 0.5);
  const yt = [];
  for (let v = ymin; v <= ymax; v += ymax - ymin > 8 ? 2 : 1) yt.push([v, String(2 ** v >= 1000 ? `2${String(v).replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c])}` : 2 ** v)]);
  const step = d > 60 ? 20 : 10;
  const xt = [];
  for (let v = 0; v <= d; v += step) xt.push([v, String(v)]);
  const { ctx, X, Y } = axes(canvas, { x: [0, d], y: [ymin, ymax], xticks: xt, yticks: yt,
    xlabel: "basis vector i", ylabel: "Gram–Schmidt length ‖b*ᵢ‖" });
  const pts = (arr) => arr.map((v, i) => [X(i + 0.5), Y(v)]);
  line(ctx, pts(a.before), T.faint, 2, [5, 4]);
  line(ctx, pts(a.after), T.ink, 2.2);
  label(ctx, "before LLL", X(d * 0.62), Y(a.before[Math.floor(d * 0.62)]) - 12, T.soft);
  label(ctx, "after", X(d * 0.3), Y(a.after[Math.floor(d * 0.3)]) - 14, T.ink);
  if (a.row !== null) {
    const x = X(a.row + 0.5);
    const y = Y(a.after[a.row]);
    ctx.strokeStyle = T.madder;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, 2 * Math.PI);
    ctx.stroke();
    label(ctx, `(e, 1), length ${fmt(a.planted, 1)}`, x + 12, y + 2, T.madder);
  }
}

function showSecrets(a) {
  const box = $("secrets");
  box.innerHTML = "";
  const row = (name, values, ref) => {
    const r = document.createElement("div");
    r.className = "row";
    const l = document.createElement("span");
    l.className = "label";
    l.textContent = name;
    const c = document.createElement("div");
    c.className = "cells";
    values.forEach((v, i) => {
      const s = document.createElement("span");
      s.textContent = v === null ? "?" : String(v);
      if (ref && v !== ref[i]) s.className = "miss";
      c.append(s);
    });
    r.append(l, c);
    box.append(r);
  };
  row("Secret s", a.secret);
  row("Recovered", a.recovered ?? a.secret.map(() => null), a.secret);
  const v = document.createElement("p");
  v.className = `verdict ${a.success ? "ok" : "no"}`;
  v.textContent = a.success
    ? `Recovered all ${a.n} numbers in ${fmt(a.seconds, 2)} s.`
    : `LLL didn't find the planted vector: its shortest vector has length ${fmt(a.norms_after[0], 1)}, the planted one ${fmt(a.planted, 1)}.`;
  box.append(v);
}

async function runAttack() {
  const n = Number($("n").value);
  const btn = $("run-attack");
  btn.disabled = true;
  const dim = M ? (M.attack.rows.find((r) => r.n === n) || {}).dimension : null;
  $("atk-status").textContent = `Reducing a ${dim ?? "≈" + 3 * n}-dimensional basis in Python…`;
  try {
    const a = await runtime.call("attack", { n, seed: Math.floor(Math.random() * 1e9) });
    lastAttack = a;
    myRuns.push({ n: a.n, success: a.success });
    $("atk-status").textContent = `Lattice dimension ${a.dimension}, using ${a.m} samples. LLL took ${fmt(a.seconds, 2)} s in this tab.`;
    drawProfile();
    showSecrets(a);
    drawAttackChart();
  } catch (err) {
    $("atk-status").textContent = `Python stopped: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

$("n").addEventListener("input", () => ($("n-out").textContent = $("n").value));
$("run-attack").addEventListener("click", runAttack);
ready.then(() => ($("run-attack").disabled = false));

function drawAttackChart() {
  if (!M) return;
  const rows = M.attack.rows;
  const nmax = rows[rows.length - 1].n + 1;
  const tmax = Math.ceil(Math.max(...rows.map((r) => r.seconds)));
  const xt = [];
  for (let v = 4; v <= nmax; v += 4) xt.push([v, String(v)]);
  const { ctx, X, Y, P, W, H } = axes($("atk-chart"), {
    x: [2, nmax + 1], y: [0, 1], xticks: xt, yticks: [[0, "0%"], [0.25, "25%"], [0.5, "50%"], [0.75, "75%"], [1, "100%"]],
    xlabel: "secret length n", ylabel: "secrets recovered", ylabel2: "seconds per attack",
  });
  const bw = Math.max(4, (X(4) - X(2)) * 0.62);
  for (const r of rows) {
    ctx.fillStyle = T.ink;
    ctx.globalAlpha = 0.85;
    ctx.fillRect(X(r.n) - bw / 2, Y(r.success), bw, Y(0) - Y(r.success));
  }
  ctx.globalAlpha = 1;
  // seconds on the right axis
  const Ys = (s) => P.t + H - (s / tmax) * H;
  line(ctx, rows.map((r) => [X(r.n), Ys(r.seconds)]), T.weld, 2);
  ctx.fillStyle = T.soft;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (let s = 0; s <= tmax; s += Math.max(1, Math.round(tmax / 4))) ctx.fillText(`${s} s`, P.l + W + 8, Ys(s));
  // this visit's runs
  for (const r of myRuns) {
    ctx.strokeStyle = r.success ? T.ok : T.madder;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(X(r.n), Y(r.success ? 1 : 0) + (r.success ? 8 : -8), 5, 0, 2 * Math.PI);
    ctx.stroke();
  }
}

// ------------------------------------------------------------------------------------------------- ML-KEM

const kemSet = () => document.querySelector('input[name="kemset"]:checked').value;
let kemNoise = null;

function kemReset() {
  for (const id of ["kem-ek", "kem-ct", "kem-key"]) $(id).innerHTML = "";
  $("kem-encaps").disabled = true;
  $("kem-decaps").disabled = true;
  $("kem-tamper").disabled = true;
  kemNoise = null;
  drawKemNoise();
}

document.querySelectorAll('input[name="kemset"]').forEach((el) => el.addEventListener("change", kemReset));

$("kem-keygen").addEventListener("click", async () => {
  kemReset();
  const r = await runtime.call("kem_keygen", { set_name: kemSet() });
  $("kem-ek").innerHTML = `Public key, ${thousands(r.ek_bytes)} bytes: <span class="hex">${r.ek}…</span> Private key ${thousands(r.dk_bytes)} bytes. Made in ${fmt(r.ms, 1)} ms.`;
  $("kem-encaps").disabled = false;
});

$("kem-encaps").addEventListener("click", async () => {
  const r = await runtime.call("kem_encaps");
  $("kem-ct").innerHTML = `Ciphertext, ${thousands(r.ct_bytes)} bytes: <span class="hex">${r.ct}…</span><br />Bob's shared key: <span class="hex">${r.key}</span>`;
  $("kem-key").innerHTML = "";
  $("kem-decaps").disabled = false;
  $("kem-tamper").disabled = false;
});

async function decaps(flip) {
  const r = await runtime.call("kem_decaps", flip === null ? {} : { flip });
  const verdict = r.match
    ? `<span class="key-ok">Same key as Bob.</span>`
    : `<span class="key-bad">Different key.</span> Re-encrypting didn't reproduce the ciphertext, so Alice answered with a pseudorandom key derived from her secret. The forger learns nothing, not even that the check failed.`;
  $("kem-key").innerHTML = `Alice's shared key: <span class="hex">${r.key}</span><br />${verdict}`;
  kemNoise = r;
  drawKemNoise();
}

$("kem-decaps").addEventListener("click", () => decaps(null));
$("kem-tamper").addEventListener("click", () => decaps(Math.floor(Math.random() * 8 * 700)));
ready.then(() => ($("kem-keygen").disabled = false));

function drawKemNoise() {
  const canvas = $("kem-noise");
  const q = 3329;
  const lim = Math.ceil(q / 4 / 100) * 100 + 200;
  const { ctx, X, Y, P, W } = axes(canvas, {
    x: [0, 256], y: [-lim, lim], xticks: [[0, "0"], [64, "64"], [128, "128"], [192, "192"], [256, "256"]],
    yticks: [[-832, "−q/4"], [0, "0"], [832, "q/4"]], xlabel: "message coefficient", ylabel: "noise", pad: { b: 40 },
  });
  ctx.fillStyle = "rgba(127, 140, 170, 0.14)";
  ctx.fillRect(P.l, Y(q / 4), W, Y(-q / 4) - Y(q / 4));
  if (!kemNoise) {
    label(ctx, "Decapsulate to see the noise.", P.l + 10, Y(0) - 14, T.soft);
    return;
  }
  const bw = Math.max(1, W / 256 - 0.6);
  kemNoise.noise.forEach((v, i) => {
    ctx.fillStyle = Math.abs(v) >= q / 4 ? T.madder : T.ink;
    const y0 = Y(0);
    const y1 = Y(Math.max(-lim, Math.min(lim, v)));
    ctx.fillRect(X(i), Math.min(y0, y1), bw, Math.abs(y1 - y0) || 1);
  });
  const worst = Math.max(...kemNoise.noise.map(Math.abs));
  label(ctx, `largest ${worst}, ${Math.round((100 * worst) / (q / 4))}% of the budget`, P.l + 8, Y(lim) + 12, kemNoise.match ? T.soft : T.madder);
}

function drawLawChart() {
  if (!M) return;
  const colors = [T.ink, T.madder, T.weld];
  const xt = [-1000, -500, 0, 500, 1000].map((v) => [v, minus(v)]);
  const yt = [0, -10, -20, -30, -40, -50].map((v) => [v, v === 0 ? "1" : `10${String(v).replace(/-/g, "⁻").replace(/\d/g, (c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c])}`]);
  const { ctx, X, Y, P, H } = axes($("law-chart"), { x: [-1100, 1100], y: [-55, 0], xticks: xt, yticks: yt,
    xlabel: "noise in one coefficient", ylabel: "probability" });
  for (const x of [-3329 / 4, 3329 / 4]) line(ctx, [[X(x), P.t], [X(x), P.t + H]], T.faint, 1, [4, 4]);
  label(ctx, "q/4", X(3329 / 4) + 6, P.t + 10, T.soft);
  M.mlkem.forEach((r, i) => {
    const pts = r.law.x.map((x, k) => [x, r.law.log10p[k]]).filter(([x, y]) => x >= -1100 && x <= 1100 && y > -56);
    line(ctx, pts.map(([x, y]) => [X(x), Y(y)]), colors[i], 2);
    label(ctx, `${r.set}: fails with chance ${pow2(r.log2_failure)}`, X(0), Y(-36 - 5 * i), colors[i], "center");
  });
}

// ------------------------------------------------------------------------------------------------- tables, captions

function fillTables() {
  const fips = { "ML-KEM-512": -138.8, "ML-KEM-768": -164.8, "ML-KEM-1024": -174.8 };
  const tb = $("kem-table").querySelector("tbody");
  tb.innerHTML = "";
  for (const r of M.mlkem) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${r.set}</td><td class="num">${thousands(r.ek)} B</td><td class="num">${thousands(r.ct)} B</td>` +
      `<td class="num">${fmt(r.encaps_ms, 1)} ms</td><td class="num">2<sup>${fmt(r.log2_failure, 1)}</sup></td>` +
      `<td class="num">2<sup>${minus(fips[r.set])}</sup></td>`;
    tb.append(tr);
  }

  const rows = M.attack.rows;
  const lastAll = [...rows].reverse().find((r, i, arr) => rows.filter((x) => x.n <= r.n).every((x) => x.success === 1));
  const firstNone = rows.find((r) => rows.filter((x) => x.n >= r.n).every((x) => x.success === 0));
  const lb = $("ladder").querySelector("tbody");
  lb.innerHTML = "";
  const add = (cls, cells) => {
    const tr = document.createElement("tr");
    tr.className = cls;
    tr.innerHTML = cells.map((c) => `<td>${c}</td>`).join("");
    lb.append(tr);
  };
  if (lastAll) add("broken", [`Toy LWE, q = 257, σ = 4`, `${lastAll.n}`, `LLL, every time (dimension ${lastAll.dimension})`, `${fmt(lastAll.seconds, 1)} s in CPython`]);
  if (firstNone) add("safe", [`Toy LWE, q = 257, σ = 4`, `${firstNone.n}`, `Beyond LLL: no trial succeeded (dimension ${firstNone.dimension})`, `needs BKZ`]);
  for (const k of M.extrapolation.kyber) {
    add("safe", [k.label, `${k.n} (rank ${k.n / 256} × 256)`, `BKZ with blocks of β = ${k.beta}`,
      `${pow2(Math.floor(k.log2_cost))} operations (Kyber's own estimate: ${pow2(k.published_log2)})`]);
  }

  const f = M.failure;
  const meas = f.rows.filter((r) => r.bits > 0);
  $("fail-cap").textContent =
    `The chance a bit fails, at n = ${f.n}, m = ${f.m}, q = ${f.q}. The solid line is exact, from convolving the ` +
    `noise distribution with itself. Each point is ${thousands(meas[0].bits)} encrypted bits spread over 400 keys. ` +
    `The dashed line is a bound that holds for every σ: the noise is subgaussian, so a Chernoff bound caps the chance ` +
    `that it reaches q/4. Every measurement sits under it.`;

  const best = lastAll ? lastAll.n : "?";
  $("atk-cap").textContent =
    `${rows[0].trials} fresh instances at each length. Bars are the share recovered; the yellow line is the time per ` +
    `attack in CPython (it is about three times slower in this tab). LLL recovers every secret up to n = ${best} ` +
    `and none from n = ${firstNone ? firstNone.n : "?"} on. Rings mark the attacks you run on this page.`;
  $("kem-verified").textContent =
    "My implementation agrees with OpenSSL 3.6's ML-KEM byte for byte on 12 test vectors: the public key, the " +
    "ciphertext, the shared key, and the rejection key returned for a tampered ciphertext.";
}

metricsP.then((m) => {
  M = m;
  fillTables();
  drawFailChart();
  drawAttackChart();
  drawLawChart();
});

// ------------------------------------------------------------------------------------------------- start

function drawAll() {
  T = theme();
  fitScale();
  drawCloth();
  drawHoop();
  drawProfile();
  drawFailChart();
  drawAttackChart();
  drawKemNoise();
  drawLawChart();
}

showReadouts(loom.basis);
drawAll();
window.addEventListener("resize", debounce(drawAll, 120));
onThemeChange(drawAll);
new MutationObserver(drawAll).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
document.fonts?.ready.then(drawAll);
