import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, fitCanvas, onThemeChange } from "../../shared/ui.js";

const files = ["__init__", "expr", "printing", "poly", "zassenhaus", "rational", "diff", "solve", "integrate", "series",
  "groebner", "parse", "ops"].map((m) => ({ url: `../cas/${m}.py`, path: `cas/${m}.py` }))
  .concat(["web/__init__.py", "web/bridge.py"].map((path) => ({ url: `../${path}`, path })));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", packages: [], onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every answer below is computed by it.");
const ready = runtime.ready.then(() => runtime.call("warm"));
ready.catch(() => {});
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());

const minus = (s) => String(s).replace(/-/g, "−");

function tex(src, display = false) {
  if (!window.katex) return `<code>${escapeHtml(src)}</code>`;
  return window.katex.renderToString(src, { displayMode: display, throwOnError: false, strict: "ignore" });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

/* ------------------------------------------------------------------------------------------------ operations */

const OPS = {
  simplify: {
    cmd: (a) => `simplify(${a})`,
    hint: "Put the expression in canonical form: flatten, sort, combine like terms and equal bases, fold numbers.",
    tries: ["2x + 3x - x^2*x^-1 + (x y)^2/x", "(x+1)^2/(x+1) + e^x*e^-x", "i^7 * x / i", "sqrt(12) + (x^(1/2))^4 - x^2"],
  },
  diff: {
    cmd: (a, v) => `diff(${a}, ${v || "x"})`,
    hint: "Sum, product, quotient and chain rules; a variable exponent goes through f^g = e^(g·log f).",
    tries: ["sin(x^2)/x", "x^x", "atan(e^x) * log(x)", "(x^2+1)^(1/2)/(x-1)"],
  },
  integrate: {
    cmd: (a, v) => `integrate(${a}, ${v || "x"})`,
    hint: "Rational functions of one variable: Hermite reduction, then Rothstein–Trager for the logarithms.",
    tries: ["(x^4+1)/(x^3-x)", "(2x+3)/((x-1)^2(x^2+1))", "1/(x^3+x+1)", "(3x^2+1)/(x^3+x+5)", "1/(x^2-2)"],
  },
  factor: {
    cmd: (a) => `factor(${a})`,
    hint: "Polynomials with rational coefficients, factored completely over ℚ.",
    tries: ["x^6 - 1", "x^4 + 4", "2x^5 + 4x^4 + 2x^3", "x^12 - 1", "x^4 - 10x^2 + 1"],
  },
  solve: {
    cmd: (a, v) => `solve(${a}, ${v || "x"})`,
    hint: "Exact roots of polynomial equations, as long as every irreducible factor has degree at most four.",
    tries: ["x^3 - 6x^2 + 11x = 6", "x^3 - 3x + 1 = 0", "x^4 + x + 1 = 0", "x^5 + x + 1 = 0", "x^2 + x + 1 = 0"],
  },
  series: {
    cmd: (a, v, p, n) => `taylor(${a}, ${v || "x"}, ${p || 0}, ${n})`,
    hint: "Taylor coefficients by power-series arithmetic. Choose the expansion point and the order.",
    tries: ["tan(x)", "exp(sin(x))", "log(x)", "sqrt(1+x)", "atan(x)/(1-x)"],
  },
  apart: {
    cmd: (a, v) => `partfrac(${a}, ${v || "x"})`,
    hint: "Split a rational function into a polynomial plus fractions over the irreducible factors of its denominator.",
    tries: ["(2x+3)/((x-1)^2(x^2+1))", "(x^5+1)/(x^4-x^2)", "1/(x^4-1)"],
  },
  gcd: {
    cmd: (a, v, p, n, b) => `gcd(${a}, ${b})`,
    hint: "The Euclidean algorithm on two polynomials, made monic.",
    tries: [["x^4 - 1", "x^3 + x^2 + x + 1"], ["x^6 - 1", "x^4 + x^2 + 1"], ["(x+1)^3(x-2)", "(x+1)^2(x+5)"]],
  },
  system: {
    cmd: (a, v) => `groebner([${a.split(/\n|;/).map((s) => s.trim()).filter(Boolean).join(", ")}])`,
    hint: "One equation per line. A lex Gröbner basis by Buchberger's algorithm, then the common solutions.",
    tries: ["x^2 + y^2 = 4\nxy = 1", "x + y + z = 6\nxy + yz + zx = 11\nxyz = 6", "x^2 + y^2 = 1\nx = y", "x^2 - y = 0\nxy = 1\nx = 0"],
  },
};

const form = $("console");
const aIn = $("a");
const sysIn = $("sys");
const bIn = $("b");
let count = 1;
let busy = false;

function currentOp() {
  return form.querySelector('input[name="op"]:checked').value;
}

function showOp(op, keepInput = false) {
  const spec = OPS[op];
  $("hint").textContent = spec.hint;
  const isSys = op === "system";
  aIn.hidden = isSys;
  sysIn.hidden = !isSys;
  $("extra-b").hidden = op !== "gcd";
  $("extra-series").hidden = op !== "series";
  $("extra-var").hidden = ["simplify", "gcd", "system", "factor"].includes(op);
  const first = spec.tries[0];
  if (!keepInput) {
    if (isSys) sysIn.value = first;
    else if (op === "gcd") {
      aIn.value = first[0];
      bIn.value = first[1];
    } else aIn.value = first;
  }
  const t = $("try");
  t.textContent = "Try ";
  for (const ex of spec.tries) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = Array.isArray(ex) ? `${ex[0]} and ${ex[1]}` : ex.replace(/\n/g, "; ");
    btn.addEventListener("click", () => {
      if (isSys) sysIn.value = ex;
      else if (op === "gcd") {
        aIn.value = ex[0];
        bIn.value = ex[1];
      } else aIn.value = ex;
      submit();
    });
    t.append(btn);
  }
}

form.addEventListener("change", (e) => {
  if (e.target.name === "op") showOp(currentOp());
});

form.addEventListener("submit", (e) => {
  e.preventDefault();
  submit();
});

sysIn.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit();
});

async function submit() {
  if (busy) return;
  const op = currentOp();
  const a = op === "system" ? sysIn.value : aIn.value;
  if (!a.trim()) return;
  const args = { op, a, b: bIn.value, var: $("var").value.trim(), point: $("point").value.trim(),
    order: op === "series" ? $("order").value : "" };
  const n = count++;
  $("prompt").textContent = `(c${count})`;
  const li = document.createElement("li");
  li.className = "entry-out";
  const cmd = OPS[op].cmd(a.trim(), args.var, args.point || "0", args.order, args.b.trim());
  li.innerHTML = `<div class="line"><span class="tag">(c${n})</span><span class="typed">${escapeHtml(cmd)}</span></div>`
    + `<div class="line out"><span class="tag">(d${n})</span><span class="pending">working…</span></div>`;
  $("session").append(li);
  li.scrollIntoView({ block: "nearest" });
  busy = true;
  $("run").disabled = true;
  try {
    const r = await runtime.call("run", args);
    li.querySelector(".line.out").remove();
    li.insertAdjacentHTML("beforeend", render(r, n, op));
  } catch (err) {
    li.querySelector(".pending").outerHTML = `<span class="err">${escapeHtml(err.message)}</span>`;
  }
  busy = false;
  $("run").disabled = false;
  const box = $("session");
  box.scrollTop = box.scrollHeight;
}

function render(r, n, op) {
  if (r.error) return `<div class="line out"><span class="tag">(d${n})</span><span class="err">${escapeHtml(r.error)}</span></div>`;
  let html = `<div class="line out"><span class="tag">(d${n})</span><div class="result">${tex(r.result, true)}</div></div>`;
  const also = [];
  if (r.cancelled) also.push(["as one fraction", r.cancelled]);
  if (r.expanded) also.push(["expanded", r.expanded]);
  for (const [label, t] of also) {
    html += `<div class="line"><span></span><span class="also">${label}: <span class="tex">${tex(t)}</span></span></div>`;
  }
  if (r.solutions && r.solutions.length) {
    html += `<table class="roots"><tbody>${r.solutions.map((s) => `<tr><td>${tex(s.tex)}</td><td>≈ ${escapeHtml(minus(s.approx))}</td>`
      + `${s.mult > 1 ? `<td>multiplicity ${s.mult}</td>` : ""}</tr>`).join("")}</tbody></table>`;
  } else if (op === "system" && r.solutions) {
    // no common solutions or infinitely many: the note is among the steps
  }
  if (r.steps && r.steps.length) {
    html += `<ol class="steps">${r.steps.map((s) => `<li>${escapeHtml(s.text)}${s.tex ? `<span class="tex">${tex(s.tex)}</span>` : ""}</li>`).join("")}</ol>`;
  }
  html += `<p class="ms">computed in ${r.ms} ms</p>`;
  return html;
}

/* ------------------------------------------------------------------------------------------- rewrite trees */

const MU = ["W", "F", "M", "E", "N", "X"];
const muText = (m, drop = -1) => `(${m.map((v, i) => (i === drop ? `<span class="drop">${v}</span>` : v)).join(", ")})`;

function layout(node) {
  // leaves get consecutive x slots; a parent sits over the middle of its children
  let next = 0;
  let depth = 0;
  const walk = (n, d) => {
    depth = Math.max(depth, d);
    n.d = d;
    if (!n.kids.length) {
      n.x = next++;
    } else {
      n.kids.forEach((k) => walk(k, d + 1));
      n.x = (n.kids[0].x + n.kids[n.kids.length - 1].x) / 2;
    }
  };
  walk(node, 0);
  return { width: Math.max(next, 1), depth };
}

function drawTree(svg, node) {
  const { width, depth } = layout(node);
  const W = svg.clientWidth || 300;
  const H = svg.clientHeight || 230;
  const pad = 16;
  const sx = (x) => (width === 1 ? W / 2 : pad + (x * (W - 2 * pad)) / (width - 1));
  const sy = (d) => (depth === 0 ? H / 2 : pad + (d * (H - 2 * pad)) / depth);
  const r = Math.max(8, Math.min(13, (W - 2 * pad) / width / 2.4));
  let edges = "";
  let nodes = "";
  const walk = (n) => {
    for (const k of n.kids) {
      edges += `<line class="edge" x1="${sx(n.x)}" y1="${sy(n.d)}" x2="${sx(k.x)}" y2="${sy(k.d)}" />`;
      walk(k);
    }
    const label = escapeHtml(minus(n.label));
    const wide = label.length > 2;
    nodes += `<g class="node-${n.kind}">${wide ? `<rect x="${sx(n.x) - label.length * 4 - 4}" y="${sy(n.d) - 9}" width="${label.length * 8 + 8}" height="18" rx="9" fill="var(--paper)" stroke="var(--ink-soft)" stroke-width="1"/>`
      : `<circle cx="${sx(n.x)}" cy="${sy(n.d)}" r="${r}" />`}<text x="${sx(n.x)}" y="${sy(n.d)}">${label}</text></g>`;
  };
  walk(node);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = edges + nodes;
}

let lastTree = null;

async function rewrite() {
  const r = await runtime.call("rewrite", { a: $("tree-in").value });
  if (r.error) {
    $("rewrites").querySelector("tbody").innerHTML = `<tr><td colspan="3" class="err">${escapeHtml(r.error)}</td></tr>`;
    return;
  }
  lastTree = r;
  paintTrees();
  $("mu-raw").innerHTML = `μ = ${muText(r.mu_raw)}`;
  $("mu-canon").innerHTML = `μ = ${muText(r.mu_canon)}`;
  const rows = r.log.map((s) => {
    const k = s.mu0.findIndex((v, i) => v !== s.mu1[i]);
    return `<tr><td>${tex(s.before)} → ${tex(s.after)}<span class="rule">${escapeHtml(ruleName(s.rule))}; ${MU[k]} falls</span></td>`
      + `<td>${muText(s.mu0, k)}</td><td>${muText(s.mu1, k)}</td></tr>`;
  });
  $("rewrites").querySelector("tbody").innerHTML = rows.join("")
    || `<tr><td colspan="3">Already canonical: no rule applies.</td></tr>`;
}

const RULES = { add: "combine like terms", mul: "combine equal bases, fold numbers", "mul-zero": "a zero factor",
  pow: "power rule", fn: "known function value" };
const ruleName = (r) => RULES[r] || r;

function paintTrees() {
  if (!lastTree) return;
  drawTree($("tree-raw"), structuredClone(lastTree.raw));
  drawTree($("tree-canon"), structuredClone(lastTree.canon));
}

$("tree-form").addEventListener("submit", (e) => {
  e.preventDefault();
  rewrite();
});

/* ---------------------------------------------------------------------------------------------- SymPy table */

const ORDER = ["canonicalize", "expand (polynomials)", "differentiate", "polynomial gcd", "factor over Q",
  "partial fractions", "integrate rational", "vs sympy.integrate", "solve deg <= 4", "taylor series", "groebner lex",
  "groebner grevlex"];
const NAMES = { "canonicalize": "Canonical form keeps the value", "expand (polynomials)": "Expand polynomials",
  "differentiate": "Differentiate", "polynomial gcd": "Polynomial gcd", "factor over Q": "Factor over ℚ",
  "partial fractions": "Partial fractions", "integrate rational": "Integrate (derivative = integrand)",
  "vs sympy.integrate": "Integrate (same as sympy.integrate up to a constant)", "solve deg <= 4": "Solve, degree ≤ 4",
  "taylor series": "Taylor series (order 4)", "groebner lex": "Gröbner basis, lex", "groebner grevlex": "Gröbner basis, grevlex" };

const secs = (s) => (s < 1 ? `${(s * 1000).toFixed(0)} ms` : `${s.toFixed(1)} s`);

function oracleTable(m) {
  const d = m.differential;
  let cases = 0;
  let bad = 0;
  let refWrong = 0;
  let cuts = 0;
  const rows = ORDER.filter((k) => d[k]).map((k) => {
    const v = d[k];
    cases += v.cases;
    bad += v.mismatch;
    refWrong += v["sympy wrong"] ?? 0;
    cuts += v["branch cut"] ?? 0;
    return `<tr><td>${NAMES[k]}</td><td>${v.cases}</td><td>${v.exact}</td><td>${v.numeric}</td>`
      + `<td class="${v.mismatch === 0 ? "zero" : ""}">${v.mismatch}</td><td>${v["sympy wrong"] ?? 0}</td><td>${v.skipped + (v["branch cut"] ?? 0)}</td>`
      + `<td>${secs(v.ours_s)}</td><td>${v.sympy_s ? secs(v.sympy_s) : "—"}</td></tr>`;
  });
  $("oracle").querySelector("tbody").innerHTML = rows.join("");
  const ig = d["integrate rational"];
  const vs = d["vs sympy.integrate"];
  $("oracle-note").textContent = `${cases.toLocaleString()} random cases, ${bad} mismatches. `
    + (refWrong ? `In ${refWrong} integral${refWrong === 1 ? "" : "s"} the referee was wrong: SymPy 1.14's antiderivative keeps only some of the roots of an irreducible factor of the denominator, so its derivative is not the integrand, while this engine's differentiates back exactly. ` : "")
    + `The times are totals for each row, run on a laptop in CPython. ${ig ? `${ig.root_sums} of the integrals needed a sum over the roots of an irreducible factor; those are proved by differentiating the sum, which gives back c(x)/p(x) exactly. ` : ""}`
    + (vs ? `In the sympy.integrate row the ${vs.skipped} cases set aside are integrals SymPy didn't finish within 20 seconds. ` : "")
    + `Elsewhere "outside domain" means the input had no answer to compare: a division by zero, a pole at the expansion point`
    + (cuts ? `, or (${cuts} case${cuts === 1 ? "" : "s"}) an expansion point on a square root's branch cut, where this engine follows the principal value on the real line and SymPy takes the other side.` : ".");
  $("foot").textContent += ` ${m.tests.replace(/ in .*/, "")} in the test suite.`;
}

/* ------------------------------------------------------------------------------------------- factoring chart */

let facData = null;

function facChart() {
  if (!facData) return;
  const canvas = $("fac-chart");
  const { ctx, width: w, height: h } = fitCanvas(canvas);
  const C = { ink: cssColor("--ink"), red: cssColor("--red"), green: cssColor("--green"), faint: cssColor("--ink-faint"),
    rule: cssColor("--rule"), soft: cssColor("--ink-soft") };
  ctx.clearRect(0, 0, w, h);
  const L = 46;
  const R = 10;
  const T = 12;
  const B = 30;
  const maxDeg = Math.max(...facData.map((r) => r.degree));
  const vals = facData.flatMap((r) => [r.zassenhaus, r.kronecker, r.sympy]).filter((v) => v);
  const lo = Math.floor(Math.log10(Math.min(...vals)));
  const hi = Math.ceil(Math.log10(Math.max(...vals)));
  const X = (d) => L + ((d - 0) / maxDeg) * (w - L - R);
  const Y = (v) => T + ((hi - Math.log10(v)) / (hi - lo)) * (h - T - B);
  ctx.font = `13px ${getComputedStyle(document.body).getPropertyValue("--font-type")}`;
  ctx.fillStyle = C.soft;
  ctx.strokeStyle = C.rule;
  ctx.lineWidth = 1;
  for (let e = lo; e <= hi; e++) {
    const y = Y(10 ** e);
    ctx.beginPath();
    ctx.moveTo(L, y);
    ctx.lineTo(w - R, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(e >= 0 ? `${10 ** e} s` : e === -3 ? "1 ms" : `10${sup(e)}`, L - 6, y);
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const r of facData) if (r.degree % 4 === 0 || r.degree === 2) ctx.fillText(r.degree, X(r.degree), h - B + 8);
  const series = [["zassenhaus", C.red, "Zassenhaus"], ["sympy", C.green, "SymPy"], ["kronecker", C.faint, "Kronecker"]];
  for (const [key, col, name] of series) {
    const pts = facData.filter((r) => r[key]).map((r) => [X(r.degree), Y(r[key])]);
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.stroke();
    for (const [x, y] of pts) {
      ctx.beginPath();
      ctx.arc(x, y, 3, 0, 2 * Math.PI);
      ctx.fill();
    }
    const [lx, ly] = pts[pts.length - 1];
    ctx.textAlign = lx > w - 110 ? "right" : "left";
    ctx.textBaseline = "bottom";
    ctx.font = `700 13px ${getComputedStyle(document.body).getPropertyValue("--font-type")}`;
    ctx.fillText(name, lx > w - 110 ? lx - 4 : lx + 6, ly - 4);
    ctx.font = `13px ${getComputedStyle(document.body).getPropertyValue("--font-type")}`;
  }
}

const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
const sup = (e) => String(e).split("").map((c) => SUP[c]).join("");

/* --------------------------------------------------------------------------------------------------- start */

showOp(currentOp());

for (const btn of document.querySelectorAll(".example")) {
  btn.addEventListener("click", () => {
    const op = btn.dataset.op;
    form.querySelector(`input[name="op"][value="${op}"]`).checked = true;
    showOp(op);
    if (op === "system") sysIn.value = btn.dataset.a;
    else aIn.value = btn.dataset.a;
    $("sheet").scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    ready.then(submit);
  });
}

metricsP.then((m) => {
  oracleTable(m);
  facData = m.factoring;
  const k = facData.filter((r) => r.kronecker).at(-1);
  const z = facData.at(-1);
  $("fac-cap").textContent = `Seconds to factor a product of two irreducible polynomials, log scale. Kronecker stops at degree ${k.degree} `
    + `(over a minute beyond it); Zassenhaus factors degree ${z.degree} in ${secs(z.zassenhaus)}.`;
  facChart();
}).catch((err) => {
  console.error(err);
  $("oracle-note").textContent = "The comparison results couldn't be loaded.";
});

ready.then(async () => {
  $("run").disabled = false;
  $("tree-run").disabled = false;
  await submit();
  await rewrite();
}).catch(() => {});

let resizeTimer = 0;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    paintTrees();
    facChart();
  }, 120);
});
onThemeChange(() => {
  paintTrees();
  facChart();
});
