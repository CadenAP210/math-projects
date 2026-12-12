import { PyPool, PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = [
  "ecc/__init__.py",
  "ecc/field.py",
  "ecc/curve.py",
  "ecc/der.py",
  "ecc/ecdsa.py",
  "ecc/schnorr.py",
  "ecc/attacks.py",
  "web/__init__.py",
  "web/bridge.py",
  "data/toy_curves.json",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", packages: [], onStatus: (t) => onStatus(t) });
// Extra Python workers, one per spare core, for the Pollard rho search. They start once the first is ready.
const pool = new PyPool({ files, entry: "web.bridge", packages: [], primary: runtime });

onStatus = trackRuntime(runtime, $("runtime"), "Python is running in your browser. Every number below comes from the code in this project.");

const SUP = { 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹", "-": "⁻" };
const sup = (n) => String(n).replace(/[-0-9]/g, (c) => SUP[c]);
const pow2 = (n) => `2${sup(n)}`;
const minus = (s) => String(s).replace(/-/g, "−");
const escapeHtml = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

/* ---------------------------------------------------------------------------
 * The plate: a tiny curve over GF(p), small enough to draw every point.
 * Plain integers are exact here (p < 200), so the picture is computed in JS
 * and appears before Python has loaded.
 * ------------------------------------------------------------------------- */

const mod = (a, p) => ((a % p) + p) % p;

function inverse(a, p) {
  let [r0, r1, x0, x1] = [mod(a, p), p, 1, 0];
  while (r1) {
    const q = Math.floor(r0 / r1);
    [r0, r1] = [r1, r0 - q * r1];
    [x0, x1] = [x1, x0 - q * x1];
  }
  return mod(x0, p);
}

function makeCurve(p, a, b) {
  a = mod(a, p);
  b = mod(b, p);
  const roots = new Map();
  for (let y = 0; y < p; y++) {
    const s = (y * y) % p;
    if (!roots.has(s)) roots.set(s, []);
    roots.get(s).push(y);
  }
  const pts = [];
  for (let x = 0; x < p; x++) for (const y of roots.get((x * x * x + a * x + b) % p) || []) pts.push([x, y]);
  return { p, a, b, pts };
}

/** P + Q with the slope used, or null for the point at infinity. */
function addPoints(C, P, Q) {
  if (!P) return { R: Q, slope: null };
  if (!Q) return { R: P, slope: null };
  const { p } = C;
  const [x1, y1] = P;
  const [x2, y2] = Q;
  let slope;
  if (x1 === x2) {
    if (mod(y1 + y2, p) === 0) return { R: null, slope: Infinity };
    slope = mod((3 * x1 * x1 + C.a) * inverse(2 * y1, p), p);
  } else {
    slope = mod((y2 - y1) * inverse(x2 - x1, p), p);
  }
  const x3 = mod(slope * slope - x1 - x2, p);
  return { R: [x3, mod(slope * (x1 - x3) - y1, p)], slope };
}

const plate = {
  C: null,
  P: null,
  Q: null,
  picking: "P",
  multiples: null, // [P, 2P, 3P, ...] while "keep adding P" is active
  cursor: 0,
  focused: false,
  progress: 1,
};

function setCurve(value) {
  const [p, a, b] = value.split(",").map(Number);
  plate.C = makeCurve(p, a, b);
  const pts = plate.C.pts;
  // A starting pair whose chord is easy to follow: two points a third of the way across.
  plate.P = pts[Math.floor(pts.length * 0.18)];
  plate.Q = pts[Math.floor(pts.length * 0.55)];
  plate.picking = "P";
  plate.multiples = null;
  plate.cursor = 0;
  $("tiny-count").innerHTML =
    `${pts.length + 1} points: the ${pts.length} dots plus the point at infinity, <i>O</i>, which plays the part of zero. ` +
    `Hasse's theorem puts the count within 2√${p} of ${p + 1}.`;
  animatePlate();
}

function samePoint(A, B) {
  return A && B && A[0] === B[0] && A[1] === B[1];
}

function choose(point) {
  plate.multiples = null;
  if (plate.picking === "P") {
    plate.P = point;
    plate.Q = null;
    plate.picking = "Q";
  } else {
    plate.Q = point;
    plate.picking = "P";
    animatePlate();
    return;
  }
  drawPlate();
}

function animatePlate() {
  if (prefersReducedMotion() || !plate.Q) {
    plate.progress = 1;
    drawPlate();
    return;
  }
  const start = performance.now();
  const step = (now) => {
    plate.progress = Math.min(1, (now - start) / 900);
    drawPlate();
    if (plate.progress < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function plateGeometry(width) {
  const { p } = plate.C;
  const margin = 26;
  const cell = (width - 2 * margin) / p;
  return {
    margin,
    cell,
    X: (x) => margin + (x + 0.5) * cell,
    Y: (y) => margin + (p - 0.5 - y) * cell,
  };
}

function drawPlate() {
  const canvas = $("lattice");
  const { ctx, width } = fitCanvas(canvas);
  const { C } = plate;
  const { p } = C;
  const { margin, cell, X, Y } = plateGeometry(width);
  const ink = cssColor("--ink");
  const soft = cssColor("--ink-soft");
  const accent = cssColor("--accent");
  const side = p * cell;

  ctx.fillStyle = cssColor("--paper-deep");
  ctx.fillRect(0, 0, width, width);

  // Graph-paper grid: a line every 10 units.
  ctx.strokeStyle = cssColor("--grid");
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let v = 0; v <= p; v += 10) {
    const t = margin + v * cell;
    ctx.moveTo(t, margin);
    ctx.lineTo(t, margin + side);
    ctx.moveTo(margin, margin + side - v * cell);
    ctx.lineTo(margin + side, margin + side - v * cell);
  }
  ctx.stroke();
  ctx.strokeStyle = soft;
  ctx.strokeRect(margin, margin, side, side);

  ctx.fillStyle = soft;
  ctx.font = `400 12px ${cssColor("--serif") || "serif"}`;
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillText("0", margin, margin + side + 6);
  ctx.textAlign = "right";
  ctx.fillText(`x = ${p - 1}`, margin + side, margin + side + 6);
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText(`y = ${p - 1}`, margin, margin - 6);

  const r = Math.max(1.6, cell * 0.3);
  const result = plate.P && plate.Q ? addPoints(C, plate.P, plate.Q) : null;

  // The chord or tangent, wrapped mod p.
  if (result && !plate.multiples) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(margin, margin, side, side);
    ctx.clip();
    ctx.strokeStyle = soft;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1;
    const [x1, y1] = plate.P;
    const xEnd = -0.5 + plate.progress * p;
    if (result.slope === Infinity) {
      ctx.beginPath();
      ctx.moveTo(X(x1), margin);
      ctx.lineTo(X(x1), margin + side * plate.progress);
      ctx.stroke();
    } else {
      // Pick the representative slope of smallest size: the same line mod p, with the fewest wraps.
      const s = result.slope > p / 2 ? result.slope - p : result.slope;
      const kmax = Math.abs(s) + 2;
      ctx.beginPath();
      for (let k = -kmax; k <= kmax; k++) {
        const at = (x) => s * (x - x1) + y1 + k * p;
        ctx.moveTo(X(-0.5), Y(at(-0.5)));
        ctx.lineTo(X(xEnd), Y(at(xEnd)));
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  // Every point of the curve.
  ctx.fillStyle = ink;
  for (const [x, y] of C.pts) {
    ctx.beginPath();
    ctx.arc(X(x), Y(y), r, 0, Math.PI * 2);
    ctx.fill();
  }

  const label = (P, text, color, dx = 1, dy = -1) => {
    ctx.fillStyle = color;
    ctx.font = `italic 700 ${Math.max(13, Math.min(18, cell * 2))}px system-ui, sans-serif`;
    ctx.textAlign = dx > 0 ? "left" : "right";
    ctx.textBaseline = dy < 0 ? "bottom" : "top";
    ctx.fillText(text, X(P[0]) + dx * (r + 5), Y(P[1]) + dy * (r + 3));
  };
  const ring = (P, color, filled, scale = 2.6) => {
    ctx.beginPath();
    ctx.arc(X(P[0]), Y(P[1]), Math.max(5, r * scale), 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = color;
    if (filled) {
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.stroke();
  };
  const side_ = (P) => (P[0] > p * 0.75 ? -1 : 1);

  if (plate.multiples) {
    const ms = plate.multiples;
    ctx.strokeStyle = accent;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ms.forEach((M, i) => (i ? ctx.lineTo(X(M[0]), Y(M[1])) : ctx.moveTo(X(M[0]), Y(M[1]))));
    ctx.stroke();
    ctx.globalAlpha = 1;
    ms.forEach((M, i) => {
      ring(M, accent, i === ms.length - 1, 2);
      label(M, i === 0 ? "P" : `${i + 1}P`, i === ms.length - 1 ? accent : soft, side_(M));
    });
  } else {
    if (plate.P) {
      ring(plate.P, ink, false);
      label(plate.P, "P", ink, side_(plate.P));
    }
    if (plate.Q && !samePoint(plate.P, plate.Q)) {
      ring(plate.Q, ink, false);
      label(plate.Q, "Q", ink, side_(plate.Q));
    }
    if (result && result.R && plate.progress >= 1) {
      const R = result.R;
      const negR = [R[0], mod(-R[1], p)];
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(X(R[0]), Y(negR[1]));
      ctx.lineTo(X(R[0]), Y(R[1]));
      ctx.stroke();
      ctx.setLineDash([]);
      ring(negR, accent, false, 2.2);
      label(negR, "−R", accent, side_(negR), 1);
      ring(R, accent, true);
      label(R, samePoint(plate.P, plate.Q) ? "2P" : "P + Q", accent, side_(R));
    }
  }

  if (plate.focused) {
    const at = C.pts[plate.cursor];
    ctx.setLineDash([2, 3]);
    ring(at, cssColor("--focus"), false, 3.6);
    ctx.setLineDash([]);
  }

  updateReadout(result);
}

function fmt(P) {
  return P ? `(${P[0]}, ${P[1]})` : "<i>O</i>";
}

function row(name, value, cls = "") {
  return `<div class="${cls}"><dt>${name}</dt><dd>${value}</dd></div>`;
}

function updateReadout(result) {
  const { p } = plate.C;
  const law = $("law");
  const explain = $("law-explain");
  if (plate.multiples) {
    const ms = plate.multiples;
    const last = ms[ms.length - 1];
    law.innerHTML = row("P", fmt(ms[0])) + row(`${ms.length}P`, fmt(last), "is-sum");
    explain.innerHTML = last
      ? `Each press adds <i>P</i> once more. The multiples jump around the grid with no visible pattern, so seeing ` +
        `${ms.length}<i>P</i> tells you nothing about how many steps it took. Recovering that count from the point is ` +
        `the discrete logarithm problem.`
      : `${ms.length}<i>P</i> = <i>O</i>: the multiples have come back round to zero, so <i>P</i> has order ${ms.length}. ` +
        `Lagrange's theorem says that has to divide the ${plate.C.pts.length + 1} points of the group.`;
    return;
  }
  if (!plate.P) {
    law.innerHTML = "";
    explain.textContent = "Choose a point P on the grid.";
    return;
  }
  if (!plate.Q) {
    law.innerHTML = row("P", fmt(plate.P));
    explain.textContent = "Now choose Q. Choose P again to double it, using the tangent line.";
    return;
  }
  const doubled = samePoint(plate.P, plate.Q);
  let html = row("P", fmt(plate.P)) + (doubled ? "" : row("Q", fmt(plate.Q)));
  if (result.slope === Infinity) {
    html += row(doubled ? "2P" : "P + Q", "<i>O</i>", "is-sum");
    law.innerHTML = html;
    explain.innerHTML = doubled
      ? `<i>P</i> has <i>y</i> = 0, so its tangent is vertical and never meets the curve again: 2<i>P</i> = <i>O</i>.`
      : `<i>Q</i> = −<i>P</i>, its mirror image. The line through them is vertical and meets the curve only at ` +
        `infinity, so <i>P</i> + <i>Q</i> = <i>O</i>.`;
    return;
  }
  const R = result.R;
  html += row("slope λ", result.slope);
  html += row("−R", fmt([R[0], mod(-R[1], p)]));
  html += row(doubled ? "2P" : "P + Q", fmt(R), "is-sum");
  law.innerHTML = html;
  explain.innerHTML = doubled
    ? `The tangent at <i>P</i> has slope λ = (3<i>x</i>² + <i>a</i>)/(2<i>y</i>) mod ${p} = ${result.slope}, by implicit ` +
      `differentiation. Division mod ${p} means multiplying by an inverse from the extended Euclidean algorithm.`
    : `λ = (<i>y</i><sub>Q</sub> − <i>y</i><sub>P</sub>)/(<i>x</i><sub>Q</sub> − <i>x</i><sub>P</sub>) mod ${p} = ` +
      `${result.slope}. Then <i>x</i><sub>R</sub> = λ² − <i>x</i><sub>P</sub> − <i>x</i><sub>Q</sub>, the third root of ` +
      `the cubic you get by substituting the line into the curve.`;
}

function pointAt(event) {
  const canvas = $("lattice");
  const rect = canvas.getBoundingClientRect();
  const { X, Y, cell } = plateGeometry(rect.width);
  const mx = event.clientX - rect.left;
  const my = event.clientY - rect.top;
  let best = null;
  let bestD = Infinity;
  for (const P of plate.C.pts) {
    const d = Math.hypot(X(P[0]) - mx, Y(P[1]) - my);
    if (d < bestD) [best, bestD] = [P, d];
  }
  return bestD < Math.max(14, cell * 2.5) ? best : null;
}

$("lattice").addEventListener("click", (e) => {
  const P = pointAt(e);
  if (P) {
    plate.cursor = plate.C.pts.indexOf(P);
    choose(P);
  }
});

$("lattice").addEventListener("keydown", (e) => {
  const n = plate.C.pts.length;
  if (e.key === "ArrowRight" || e.key === "ArrowDown") plate.cursor = (plate.cursor + 1) % n;
  else if (e.key === "ArrowLeft" || e.key === "ArrowUp") plate.cursor = (plate.cursor - 1 + n) % n;
  else if (e.key === "Enter" || e.key === " ") return (e.preventDefault(), choose(plate.C.pts[plate.cursor]));
  else return;
  e.preventDefault();
  drawPlate();
});
$("lattice").addEventListener("focus", () => ((plate.focused = true), drawPlate()));
$("lattice").addEventListener("blur", () => ((plate.focused = false), drawPlate()));

$("add-again").addEventListener("click", () => {
  const P = plate.P || plate.C.pts[0];
  if (!plate.multiples) plate.multiples = [P];
  const ms = plate.multiples;
  const last = ms[ms.length - 1];
  if (!last) plate.multiples = [P];
  else ms.push(addPoints(plate.C, last, P).R);
  drawPlate();
});

$("law-reset").addEventListener("click", () => setCurve($("tiny-curve").value));
$("tiny-curve").addEventListener("change", (e) => setCurve(e.target.value));

/* ---------------------------------------------------------------------------
 * Signing desk
 * ------------------------------------------------------------------------- */

const desk = { signed: null };

const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const setRadio = (name, value) => (document.querySelector(`input[name="${name}"][value="${value}"]`).checked = true);

function describeScheme() {
  const schnorr = radio("scheme") === "schnorr";
  $("scheme-prose").innerHTML = schnorr
    ? `Schnorr, as Bitcoin specifies it in BIP-340: <i>R</i> = <i>kG</i>, <i>e</i> = hash(<i>R</i>, <i>P</i>, message) ` +
      `and <i>s</i> = <i>k</i> + <i>e·d</i>. Anyone can check <i>sG</i> = <i>R</i> + <i>eP</i>. The equation is linear, ` +
      `so several signers can add their keys and signatures together. It needs secp256k1.`
    : `ECDSA: hash the message to <i>z</i>, take a secret nonce <i>k</i> and let <i>r</i> be the <i>x</i>-coordinate of ` +
      `<i>kG</i>. Then <i>s</i> = <i>k</i>⁻¹(<i>z</i> + <i>r·d</i>) mod <i>n</i>. Here <i>k</i> comes from RFC 6979, a ` +
      `hash of the key and the message, so no random number generator can let it repeat.`;
}

async function newKey() {
  const out = await runtime.call("keygen", { curve: radio("curve") });
  $("private").value = out.d;
  await signNow();
}

function hexRow(name, value) {
  return `<div><dt>${name}</dt><dd>${value}</dd></div>`;
}

async function signNow() {
  const curve = radio("curve");
  const scheme = radio("scheme");
  const message = $("message").value;
  $("sign").disabled = true;
  try {
    const out = await runtime.call("sign", { curve, d: $("private").value.trim(), message, scheme });
    desk.signed = { ...out, curve, message };
    const v = $("values");
    if (scheme === "schnorr") {
      v.innerHTML =
        hexRow("Public key <i>P</i>, <i>x</i> only", out.pub) +
        hexRow("Nonce point <i>R</i>, <i>x</i> only", out.R) +
        hexRow("<i>s</i> = <i>k</i> + <i>e·d</i>", out.s);
    } else {
      const q = out.pub;
      v.innerHTML =
        hexRow("Public key <i>Q</i> = <i>dG</i>", `04 ${q.slice(2, 66)} ${q.slice(66)}`) +
        hexRow("SHA-256 of the message, <i>z</i>", out.z) +
        hexRow("Nonce <i>k</i> (RFC 6979)", out.k) +
        hexRow("<i>r</i> = (<i>kG</i>).<i>x</i> mod <i>n</i>", out.r) +
        hexRow("<i>s</i>", out.s) +
        hexRow("As DER, the wire format", out.der);
    }
    await checkSignature(out.ms);
  } catch (err) {
    $("values").innerHTML = hexRow("Couldn't sign", escapeHtml(err.message));
    $("checks").innerHTML = "";
  } finally {
    $("sign").disabled = false;
  }
}

const bytes = (hex) => new Uint8Array(hex.match(/../g).map((h) => parseInt(h, 16)));

/** Verify with the browser's own crypto library, which knows P-256 but not secp256k1. */
async function webCryptoVerify(s, message) {
  if (!crypto.subtle) return null;
  const key = await crypto.subtle.importKey("raw", bytes(s.pub), { name: "ECDSA", namedCurve: "P-256" }, false, ["verify"]);
  return crypto.subtle.verify({ name: "ECDSA", hash: "SHA-256" }, key, bytes(s.r + s.s), new TextEncoder().encode(message));
}

function checkLine(ok, text) {
  return `<li class="${ok ? "pass" : "fail"}"><span class="mark">${ok ? "Valid" : "Invalid"}</span><span>${text}</span></li>`;
}

async function checkSignature(signMs) {
  const s = desk.signed;
  if (!s) return;
  const message = $("message").value;
  const edited = message !== s.message;
  const sig = s.scheme === "schnorr" ? s.sig : s.der;
  const py = await runtime.call("verify", { curve: s.curve, pub: s.pub, message, scheme: s.scheme, sig });
  const items = [];
  const what = edited ? "the edited message against the original signature" : "this signature";
  items.push(checkLine(py.valid, `This project's verifier checked ${what} in ${py.ms.toFixed(1)} ms` +
    (signMs !== undefined && !edited ? `; signing took ${signMs.toFixed(1)} ms.` : ".")));
  if (s.curve === "P-256" && s.scheme === "ecdsa") {
    try {
      const ok = await webCryptoVerify(s, message);
      if (ok !== null) items.push(checkLine(ok, "Your browser's built-in WebCrypto, an independent implementation, agrees."));
    } catch (err) {
      items.push(`<li><span class="mark">—</span><span>WebCrypto couldn't run: ${escapeHtml(err.message)}</span></li>`);
    }
  } else {
    items.push(`<li><span class="mark">—</span><span>Browsers don't support secp256k1, so the independent check against ` +
      `OpenSSL runs in the test suite instead. Switch to P-256 and ECDSA to see WebCrypto verify it here.</span></li>`);
  }
  $("checks").innerHTML = items.join("");
}

document.querySelectorAll('input[name="scheme"]').forEach((el) =>
  el.addEventListener("change", () => {
    if (radio("scheme") === "schnorr" && radio("curve") !== "secp256k1") {
      setRadio("curve", "secp256k1");
      newKey();
    } else signNow();
    describeScheme();
  }),
);
document.querySelectorAll('input[name="curve"]').forEach((el) =>
  el.addEventListener("change", () => {
    if (radio("curve") === "P-256" && radio("scheme") === "schnorr") {
      setRadio("scheme", "ecdsa");
      describeScheme();
    }
    newKey();
  }),
);
$("sign").addEventListener("click", signNow);
$("new-key").addEventListener("click", newKey);
$("message").addEventListener("input", debounce(() => checkSignature(), 250));

/* ---------------------------------------------------------------------------
 * Attack bench
 * ------------------------------------------------------------------------- */

const bench = { reference: null, runs: [] };

function bitsLabel() {
  const bits = Number($("bits").value);
  $("bits-out").textContent = pow2(bits);
  $("break-note").textContent =
    bits >= 38
      ? "Python in the browser runs a few times slower than on a desktop; this size can take half a minute."
      : "";
}

function drawScaling() {
  const canvas = $("scaling");
  const { ctx, width, height } = fitCanvas(canvas);
  const ink = cssColor("--ink");
  const soft = cssColor("--ink-soft");
  const accent = cssColor("--accent");
  const pad = { l: 46, r: 12, t: 14, b: 34 };
  const [x0, x1, y0, y1] = [15, 41, 6, 23];
  const X = (bits) => pad.l + ((bits - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const Y = (lg) => height - pad.b - ((lg - y0) / (y1 - y0)) * (height - pad.t - pad.b);
  ctx.clearRect(0, 0, width, height);

  ctx.strokeStyle = cssColor("--grid");
  ctx.lineWidth = 1;
  ctx.fillStyle = soft;
  ctx.font = "400 12px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.beginPath();
  for (let b = 16; b <= 40; b += 4) {
    ctx.moveTo(X(b), pad.t);
    ctx.lineTo(X(b), height - pad.b);
    ctx.fillText(pow2(b), X(b), height - pad.b + 6);
  }
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let e = 8; e <= 22; e += 2) {
    ctx.moveTo(pad.l, Y(e));
    ctx.lineTo(width - pad.r, Y(e));
    ctx.fillText(pow2(e), pad.l - 6, Y(e));
  }
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("group order n", (pad.l + width - pad.r) / 2, height);

  // The birthday bound √(πn/2): log₂ = bits/2 + log₂√(π/2).
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = soft;
  ctx.beginPath();
  ctx.moveTo(X(x0), Y(x0 / 2 + 0.3257));
  ctx.lineTo(X(x1), Y(x1 / 2 + 0.3257));
  ctx.stroke();
  ctx.setLineDash([]);

  const mark = (bits, ops, method, filled, color) => {
    const x = X(bits);
    const y = Y(Math.log2(ops));
    ctx.beginPath();
    if (method === "bsgs") ctx.rect(x - 3.5, y - 3.5, 7, 7);
    else ctx.arc(x, y, 3.8, 0, Math.PI * 2);
    ctx.lineWidth = 1.3;
    ctx.strokeStyle = color;
    if (filled) {
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.stroke();
  };
  if (bench.reference) {
    ctx.globalAlpha = 0.5;
    for (const r of bench.reference.attacks) {
      const b = Math.log2(Number(r.n));
      for (const ops of r.rho_ops_all) mark(b, ops, "rho", false, ink);
      mark(b, r.bsgs_ops, "bsgs", false, ink);
    }
    ctx.globalAlpha = 1;
  }
  for (const run of bench.runs) mark(Math.log2(Number(run.n)), run.ops, run.method, true, accent);

  // Legend
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.font = "400 13px system-ui, sans-serif";
  const lx = pad.l + 12;
  let ly = pad.t + 10;
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = soft;
  ctx.beginPath();
  ctx.moveTo(lx - 6, ly);
  ctx.lineTo(lx + 14, ly);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = ink;
  ctx.fillText("√(πn/2), the birthday bound", lx + 22, ly);
  ly += 20;
  const legendMark = (method, text, filled, color) => {
    ctx.beginPath();
    if (method === "bsgs") ctx.rect(lx - 3.5, ly - 3.5, 7, 7);
    else ctx.arc(lx, ly, 3.8, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.3;
    if (filled) {
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.stroke();
    ctx.fillStyle = ink;
    ctx.fillText(text, lx + 22, ly);
    ly += 20;
  };
  legendMark("rho", "Pollard rho", false, ink);
  legendMark("bsgs", "Baby-step giant-step", false, ink);
  if (bench.runs.length) legendMark("rho", "Your runs", true, accent);
}

/**
 * Pollard rho spread over every ready worker. Each worker walks on its own and reports only its distinguished
 * points; this page keeps the table, and the first point reached by two walks with different coefficients
 * gives the key. More workers join as they finish loading.
 */
function pooledRho(bits) {
  return new Promise((resolve, reject) => {
    const t0 = performance.now();
    const job = `rho-${t0}`;
    const table = new Map();
    const opsBy = new Map();
    let done = false;
    let unsubscribe = () => {};
    let seed = 0;
    let problem;
    const finish = (result) => {
      done = true;
      unsubscribe();
      const ops = [...opsBy.values()].reduce((a, b) => a + b, 0);
      resolve({ bits, method: "rho", n: problem.n, k: problem.k, found: result.k, ok: result.k === problem.k, ops,
                ms: performance.now() - t0, workers: opsBy.size });
    };
    const walk = async (rt) => {
      const mine = seed++;
      try {
        await rt.call("rho_start", { job, bits, Q: problem.Q, step_seed: problem.step_seed, start_seed: mine });
        const chunk = Math.max(256, Math.min(20000, Math.round(Math.sqrt(Number(problem.n)) / 8)));
        while (!done) {
          const out = await rt.call("rho_run", { job, ops: chunk });
          if (done) break;
          opsBy.set(mine, out.ops);
          for (const [x, y, a, b] of out.dps) {
            const key = `${x},${y}`;
            const prev = table.get(key);
            if (!prev) table.set(key, { a, b });
            else if (prev.b !== b) {
              const solved = await rt.call("rho_solve", { bits, Q: problem.Q, a0: prev.a, b0: prev.b, a1: a, b1: b });
              if (solved.k && !done) return finish(solved);
            }
          }
        }
      } catch (err) {
        if (!done) ((done = true), unsubscribe(), reject(err));
      } finally {
        rt.call("rho_stop", { job }).catch(() => {});
      }
    };
    runtime.call("rho_problem", { bits }).then((p) => {
      problem = p;
      unsubscribe = pool.forEachWorker(walk);
    }, reject);
  });
}

async function breakOne() {
  const bits = Number($("bits").value);
  const method = radio("method");
  $("break").disabled = true;
  $("bits").disabled = true;
  $("break-note").textContent = `Hiding a key in a ${bits}-bit group and looking for it…`;
  try {
    const run = method === "rho" ? await pooledRho(bits) : await runtime.call("attack", { bits, method });
    bench.runs.push(run);
    const name = method === "rho" ? "Pollard rho" : "Baby-step giant-step";
    const li = document.createElement("li");
    const memory =
      method === "bsgs"
        ? `, storing ${run.memory.toLocaleString()} points`
        : ` across ${run.workers} worker${run.workers === 1 ? "" : "s"}`;
    li.innerHTML = `<b>${pow2(bits)}, ${name}:</b> ${run.ok ? "found" : "missed"} <i>k</i> = ${run.found} in ` +
      `${run.ops.toLocaleString()} steps${memory} (${(run.ms / 1000).toFixed(run.ms < 1000 ? 2 : 1)} s).`;
    $("runs").prepend(li);
    // Extrapolate this run's speed to a 256-bit group, once the run is long enough that setup doesn't dominate.
    if (run.ops < 100000) {
      $("break-note").textContent =
        "Try 2³⁴ or larger to estimate how long secp256k1 would take; small runs are mostly setup time.";
      drawScaling();
      return;
    }
    const rate = run.ops / (run.ms / 1000);
    const steps = Math.sqrt((Math.PI / 2) * 2 ** 256);
    const years = steps / rate / 3.156e7;
    $("break-note").innerHTML =
      `At ${Math.round(rate).toLocaleString()} steps a second, the same attack on secp256k1 would need about ` +
      `10${sup(Math.round(Math.log10(steps)))} steps, roughly 10${sup(Math.round(Math.log10(years)))} years. ` +
      `The universe is about 10¹⁰ years old.`;
    drawScaling();
  } catch (err) {
    $("break-note").textContent = `The attack stopped: ${err.message}`;
  } finally {
    $("break").disabled = false;
    $("bits").disabled = false;
  }
}

$("bits").addEventListener("input", bitsLabel);
$("break").addEventListener("click", breakOne);

fetch("../results/metrics.json")
  .then((r) => (r.ok ? r.json() : null))
  .then((m) => {
    bench.reference = m;
    drawScaling();
  })
  .catch(() => drawScaling());

/* ---------------------------------------------------------------------------
 * Nonce reuse
 * ------------------------------------------------------------------------- */

async function signBoth() {
  const curve = radio("curve");
  const reuse = $("reuse").checked;
  $("sign-both").disabled = true;
  try {
    const out = await runtime.call("nonce_reuse", {
      curve,
      d: $("private").value.trim(),
      first: $("m1").value,
      second: $("m2").value,
      reuse,
    });
    const [a, b] = out.sigs;
    const col = (s, title) =>
      `<div><h3 class="sr-only">${title}</h3><dl class="values">` +
      `<div><dt><i>r</i></dt><dd class="${out.same_r ? "same" : ""}">${s.r}</dd></div>` +
      `<div><dt><i>s</i></dt><dd>${s.s}</dd></div></dl></div>`;
    let html = `<div class="pair">${col(a, "First signature")}${col(b, "Second signature")}</div>`;
    if (out.recovered) {
      const rec = out.recovered;
      html +=
        `<div class="verdict"><p>The two <i>r</i> values are identical, which gives the reuse away. Then ` +
        `<i>k</i> = (<i>z</i>₁ − <i>z</i>₂)/(<i>s</i>₁ − <i>s</i>₂) and <i>d</i> = (<i>s</i>₁<i>k</i> − <i>z</i>₁)/<i>r</i>, ` +
        `mod <i>n</i>, in ${rec.us.toFixed(0)} microseconds:</p>` +
        `<p><code>${rec.d}</code></p>` +
        `<p>${rec.matches ? "That is exactly the private key above. Anyone holding these two signatures can now sign anything as you." : "That doesn't match the key, which shouldn't happen."}</p></div>`;
    } else if (out.same_r) {
      html += `<div class="verdict"><p>The messages are identical, so there's nothing to subtract. Change one of them.</p></div>`;
    } else {
      html +=
        `<div class="verdict safe"><p>Different <i>r</i> values, so the equations don't share an unknown and there is ` +
        `nothing to solve. RFC 6979 derives <i>k</i> from the key and the message, so two different messages ` +
        `always get different nonces.</p></div>`;
    }
    $("nonce-out").innerHTML = html;
  } catch (err) {
    $("nonce-out").innerHTML = `<div class="verdict"><p>${escapeHtml(err.message)}</p></div>`;
  } finally {
    $("sign-both").disabled = false;
  }
}

$("sign-both").addEventListener("click", signBoth);

/* ---------------------------------------------------------------------------
 * Start-up
 * ------------------------------------------------------------------------- */

setCurve($("tiny-curve").value);
describeScheme();
bitsLabel();
drawScaling();

const redraw = () => {
  drawPlate();
  drawScaling();
};
onThemeChange(redraw);
new ResizeObserver(debounce(redraw, 60)).observe(document.body);

runtime.ready.then(async () => {
  for (const id of ["sign", "new-key", "break", "bits", "sign-both"]) $(id).disabled = false;
  try {
    await newKey();
  } catch (err) {
    $("values").innerHTML = hexRow("Couldn't make a key", escapeHtml(err.message));
  }
}, () => {});
