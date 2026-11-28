import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, onThemeChange } from "../../shared/ui.js";

const own = [
  "sift/__init__.py", "sift/porter.py", "sift/text.py", "sift/data.py", "sift/index.py", "sift/metrics.py",
  "sift/sparse.py", "sift/classify.py", "sift/lsa.py", "web/__init__.py", "web/bridge.py",
  "data/cranfield.txt.gz", "data/cranfield_queries.txt.gz", "data/cranfield_qrels.txt.gz",
  "data/scifact_corpus.jsonl.gz", "data/scifact_queries.jsonl.gz", "data/scifact_qrels_train.tsv.gz",
  "data/scifact_qrels_test.tsv.gz", "data/sms_spam.tsv.gz",
  "data/web/metrics.json", "data/web/lsa_cranfield.bin", "data/web/lsa_cranfield_terms.txt",
  "data/web/lsa_scifact.bin", "data/web/lsa_scifact_terms.txt",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files: own, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every search below runs in it.");
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());

const state = { corpus: "cranfield", method: "bm25", k1: 1.2, b: 0.75, qid: "", thrModel: "lr", thr: 0 };
const GAIN = {
  cranfield: { 4: "Complete answer", 3: "Highly relevant", 2: "Useful", 1: "Minimum interest" },
  scifact: { 1: "Judged relevant" },
};
const NAMES = { tfidf: "TF-IDF", bm25: "BM25 (1.2, 0.75)", bm25_tuned: "BM25, tuned", lsa: "LSA alone", bm25_lsa: "BM25 + LSA" };

const num = (v, d = 0) =>
  v === null || v === undefined ? "–" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }).replace("-", "−");
const pct = (v, d = 0) => (v === null || v === undefined ? "–" : `${num(v * 100, d)}%`);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const pval = (p) => (p < 0.0001 ? "p < 0.0001" : p < 0.001 ? `p = ${p.toFixed(4)}` : `p = ${p.toFixed(3)}`);
const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const sci = (v) => {
  const [m, e] = Number(v).toExponential(0).split("e");
  return `${m} × 10${e.startsWith("-") ? "⁻" : ""}${e.replace(/[-+]/, "").split("").map((d) => SUP[d]).join("")}`;
};
const get = (o, path) => path.split(".").reduce((a, k) => (a == null ? a : a[k]), o);

function colors() {
  return {
    ink: cssColor("--ink"), soft: cssColor("--ink-soft"), rule: cssColor("--rule"), panel: cssColor("--panel"),
    bm25: cssColor("--bm25"), bm25Fill: cssColor("--bm25-fill"), tfidf: cssColor("--tfidf"), tfidfFill: cssColor("--tfidf-fill"),
    lsa: cssColor("--lsa"), lsaFill: cssColor("--lsa-fill"), stamp: cssColor("--stamp"), ham: cssColor("--ham"),
    rel: cssColor("--rel"), card: cssColor("--card"),
  };
}
const FONT = (px, w = 400) => `${w} ${px}px Karla, system-ui, sans-serif`;

/** A plotting frame: maps data to pixels, draws light gridlines and tick labels. */
function frame(ctx, w, h, pad, xr, yr, opt = {}) {
  const c = colors();
  const X = (x) => pad.l + ((x - xr[0]) / (xr[1] - xr[0])) * (w - pad.l - pad.r);
  const Y = (y) => h - pad.b - ((y - yr[0]) / (yr[1] - yr[0])) * (h - pad.t - pad.b);
  ctx.font = FONT(12);
  ctx.lineWidth = 1;
  ctx.strokeStyle = c.rule;
  ctx.fillStyle = c.soft;
  for (const y of opt.yticks || []) {
    ctx.beginPath(); ctx.moveTo(pad.l, Y(y)); ctx.lineTo(w - pad.r, Y(y)); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(opt.yfmt ? opt.yfmt(y) : String(y), pad.l - 6, Y(y));
  }
  for (const x of opt.xticks || []) {
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(opt.xfmt ? opt.xfmt(x) : String(x), X(x), h - pad.b + 6);
  }
  if (opt.xlabel) { ctx.textAlign = "right"; ctx.textBaseline = "bottom"; ctx.fillText(opt.xlabel, w - pad.r, h - 2); }
  if (opt.ylabel) { ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText(opt.ylabel, pad.l, 0); }
  return { X, Y };
}
function line(ctx, pts, color, width = 2, dash = []) {
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke(); ctx.setLineDash([]); ctx.lineWidth = 1;
}
const narrow = (w) => w < 460;

// ---------------------------------------------------------------- search

const call = (fn, args) => runtime.call(fn, args);
let searchSeq = 0;
let lastResults = null;

function setPressed(groupId, value) {
  for (const btn of $(groupId).querySelectorAll("button")) btn.setAttribute("aria-pressed", String(btn.dataset.v === value));
}

async function loadBench() {
  const list = await call("examples", { name: state.corpus });
  const sel = $("bench");
  sel.innerHTML = "";
  sel.add(new Option("Your own words", ""));
  for (const [qid, text] of list) {
    const t = text.length > 90 ? `${text.slice(0, 88)}…` : text;
    sel.add(new Option(`${qid}. ${t}`, qid));
  }
  sel.value = state.qid;
  sel._texts = Object.fromEntries(list);
}

async function runSearch(animate = true) {
  const seq = ++searchSeq;
  const query = $("q").value;
  const res = await call("search", {
    name: state.corpus, query, method: state.method, k1: state.k1, b: state.b, qid: state.qid || null, n: 10,
  });
  if (seq !== searchSeq) return;
  lastResults = res;
  renderResults(res, query, animate);
}

function renderResults(res, query, animate) {
  const c = colors();
  const palette = [c.bm25, c.tfidf, c.lsa, c.ham, c.stamp, c.rel, c.soft];
  const termColor = {};
  res.terms.forEach((t, i) => (termColor[t.term] = palette[i % palette.length]));
  $("terms").innerHTML = res.terms.length
    ? res.terms.map((t) => `<span class="term-chip${t.df ? "" : " none"}" style="border-color:${termColor[t.term]}">${esc(t.term)}<i>${t.df ? `in ${num(t.df)}` : "nowhere"}</i></span>`).join("")
    : `<span class="soft small">No searchable words yet.</span>`;
  $("search-stats").textContent = `${num(res.matching)} papers share a word · ${num(res.ms, 0)} ms`;
  if (res.ndcg10 !== undefined) {
    $("bench-score").innerHTML = `This is a judged question: ${res.relevant} relevant papers. Top ten found <b>${res.found10}</b>; nDCG@10 <b>${num(res.ndcg10, 3)}</b>.`;
  } else {
    $("bench-score").textContent = "";
  }
  const box = $("results");
  if (!res.results.length || res.matching === 0 && state.method !== "blend") {
    box.innerHTML = `<div class="empty">No paper contains any of these words. Try fewer or more general words${state.method !== "blend" ? ", or switch to BM25 + LSA, which can match related words" : ""}.</div>`;
    return;
  }
  const max = Math.max(...res.results.map((r) => r.bm25), 1e-9);
  box.innerHTML = res.results.map((r, i) => {
    const notches = res.terms.map((t) => {
      const hit = r.terms.some(([term, f]) => term === t.term && f > 0);
      return `<span class="notch${hit ? " cut" : ""}" style="--term:${termColor[t.term]}" title="${esc(t.term)}: ${hit ? "in this paper" : "not in this paper"}"></span>`;
    }).join("");
    const segs = r.terms.filter(([, , v]) => v > 0)
      .map(([t, f, v]) => `<span style="width:${(100 * v) / max}%;background:${termColor[t]}" title="${esc(t)} ×${f}: ${num(v, 2)}"></span>`).join("");
    const tab = r.gain ? `<span class="tab">${GAIN[state.corpus][r.gain] || "Relevant"}</span>` : "";
    const snippet = r.snippet.map(([s, hit]) => (hit ? `<mark>${esc(s)}</mark>` : esc(s))).join("");
    const call_ = state.corpus === "cranfield" ? `Cran. ${r.id.padStart(4, "0")}` : `SciFact ${r.id}`;
    const scoreLabel = state.method === "bm25" ? num(r.score, 2) : `${num(r.score, 3)} · BM25 ${num(r.bm25, 2)}`;
    return `<article class="card${animate ? " drop" : ""}" style="animation-delay:${animate ? i * 35 : 0}ms" data-id="${esc(r.id)}">
      <div class="notches" aria-hidden="true">${notches}</div>${tab}
      <div class="card-top"><span class="card-rank">${i + 1}</span><h3 class="card-title">${esc(r.title || "(untitled)")}</h3><span class="call">${call_}</span></div>
      <p class="snippet">${snippet}</p>
      <div class="card-foot"><div class="scorebar" role="img" aria-label="BM25 score split by word">${segs}</div><span class="score">${scoreLabel}</span></div>
      <button type="button" class="more" aria-expanded="false">Read the abstract and the arithmetic</button>
      <div class="detail" hidden></div>
    </article>`;
  }).join("");
  for (const art of box.querySelectorAll("article")) {
    art.querySelector("button.more").addEventListener("click", () => toggleDetail(art, res, query));
  }
}

async function toggleDetail(art, res, query) {
  const btn = art.querySelector("button.more");
  const det = art.querySelector(".detail");
  const open = btn.getAttribute("aria-expanded") === "true";
  btn.setAttribute("aria-expanded", String(!open));
  det.hidden = open;
  if (open || det.dataset.loaded) return;
  const r = res.results.find((x) => x.id === art.dataset.id);
  const doc = await call("document", { name: state.corpus, did: r.id, query });
  const parts = r.terms.map(([t, f, v]) => {
    const idf = res.terms.find((x) => x.term === t)?.idf;
    return `<span><b>${esc(t)}</b> ×${f}, rarity ${num(idf, 2)} → ${num(v, 2)}</span>`;
  }).join("");
  det.innerHTML = `<p class="fulltext">${doc.text.map(([s, hit]) => (hit ? `<mark>${esc(s)}</mark>` : esc(s))).join("")}</p>
    <div class="parts"><span>Length ${r.length} stems (average ${num(res.avgdl, 0)})</span>${parts}<span>BM25 total <b>${num(r.bm25, 3)}</b></span></div>`;
  det.dataset.loaded = "1";
}

const searchSoon = debounce(() => runSearch(true), 160);
const searchNow = debounce(() => runSearch(false), 40);

$("q").addEventListener("input", () => {
  const sel = $("bench");
  if (state.qid && sel._texts?.[state.qid] !== $("q").value) { state.qid = ""; sel.value = ""; }
  searchSoon();
});
$("bench").addEventListener("change", (e) => {
  state.qid = e.target.value;
  if (state.qid) $("q").value = e.target._texts[state.qid];
  runSearch(true);
});
$("corpus").addEventListener("click", async (e) => {
  const v = e.target.closest("button")?.dataset.v;
  if (!v || v === state.corpus) return;
  const defaults = { cranfield: "heat transfer in a laminar boundary layer", scifact: "vitamin D supplements and the risk of fractures" };
  if (state.qid || Object.values(defaults).includes($("q").value)) $("q").value = defaults[v];
  state.corpus = v; state.qid = "";
  setPressed("corpus", v);
  $("results").innerHTML = `<div class="empty">Building the index for this collection…</div>`;
  await loadBench();
  runSearch(true);
  drawCorpusCharts();
  refreshNeighbours();
});
$("method").addEventListener("click", (e) => {
  const v = e.target.closest("button")?.dataset.v;
  if (!v) return;
  state.method = v;
  setPressed("method", v);
  runSearch(true);
});
for (const id of ["k1", "b"]) {
  $(id).addEventListener("input", (e) => {
    state[id] = Number(e.target.value);
    $(`${id}-out`).textContent = id === "b" ? state.b.toFixed(2) : state.k1.toFixed(1);
    searchNow();
    drawSat();
    drawGrid();
  });
}

// ---------------------------------------------------------------- charts: index section

function drawSat() {
  const cv = $("c-sat");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const k1 = state.k1;
  const bm = (tf) => (k1 === 0 ? 1 : (tf * (k1 + 1)) / (tf + k1) / ((k1 + 1) / (1 + k1)));
  const pad = { l: 34, r: 14, t: 20, b: 42 };
  const { X, Y } = frame(ctx, w, h, pad, [1, 20], [0, 6], {
    yticks: [0, 1, 2, 3, 4, 5, 6], xticks: [1, 5, 10, 15, 20], xlabel: "times the word appears", ylabel: "worth, relative to one mention",
  });
  const xs = Array.from({ length: 191 }, (_, i) => 1 + i * 0.1);
  ctx.save(); ctx.beginPath(); ctx.rect(pad.l, pad.t - 4, w - pad.l - pad.r, h - pad.t - pad.b + 4); ctx.clip();
  line(ctx, xs.map((t) => [X(t), Y(t)]), c.soft, 1.5, [4, 4]);
  line(ctx, xs.map((t) => [X(t), Y(1 + Math.log(t))]), c.tfidf, 2.5);
  line(ctx, xs.map((t) => [X(t), Y(bm(t))]), c.bm25, 2.5);
  ctx.restore();
  const cap = k1 === 0 ? 1 : k1 + 1;
  if (cap <= 6) {
    ctx.setLineDash([2, 3]); ctx.strokeStyle = c.bm25; ctx.beginPath(); ctx.moveTo(X(1), Y(cap)); ctx.lineTo(X(20), Y(cap)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = c.bm25; ctx.font = FONT(12); ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText(`BM25 ceiling, k1 + 1 = ${num(cap, 1)}`, X(20), Y(cap) - 3);
  }
}

// ---------------------------------------------------------------- scoreboard

function table(el, m, held) {
  const rows = ["tfidf", "bm25", "bm25_tuned", "lsa", "bm25_lsa"];
  const best = Math.max(...rows.map((r) => m.table[r].ndcg10));
  const sw = { tfidf: "--tfidf", bm25: "--bm25", bm25_tuned: "--bm25", lsa: "--lsa", bm25_lsa: "--lsa" };
  el.innerHTML = `<thead><tr><th>Ranking</th><th>nDCG@10</th><th>@5</th><th>MAP</th><th>Top 100</th>${held ? "<th>Held out</th>" : ""}</tr></thead><tbody>` +
    rows.map((r) => {
      const t = m.table[r];
      return `<tr class="${t.ndcg10 === best ? "best" : ""}"><td><span class="swatch" style="background:var(${sw[r]})"></span>${NAMES[r]}</td>
        <td class="num">${num(t.ndcg10, 3)}</td><td class="num">${num(t.ndcg5, 3)}</td><td class="num">${num(t.ap, 3)}</td><td class="num">${pct(t.r100, 0)}</td>
        ${held ? `<td class="num">${num(m.held_table[r].ndcg10, 3)}</td>` : ""}</tr>`;
    }).join("") + "</tbody>";
}

function drawTables(M) {
  const cr = M.search.cranfield, sc = M.search.scifact;
  table($("t-cran"), cr, true);
  table($("t-sci"), sc, false);
  $("cap-cran").textContent =
    `Aeronautics, all ${cr.queries_eval} questions. BM25 beats TF-IDF on ${cr.wins.bm25_over_tfidf[0]} questions and loses on ${cr.wins.bm25_over_tfidf[1]} (${pval(cr.tests.bm25_vs_tfidf)}). ` +
    `Tuning settings used only the odd-numbered questions; the last column is the ${cr.queries_held} even-numbered ones. ` +
    `Adding LSA beats tuned BM25 there too (${pval(cr.tests.held_bm25_lsa_vs_bm25_tuned)}).`;
  $("cap-sci").textContent =
    `Medical claims, the ${sc.queries_eval} test claims; all settings were tuned on the ${sc.queries_tune} separate training claims. ` +
    `BM25 beats TF-IDF on ${sc.wins.bm25_over_tfidf[0]} claims and loses on ${sc.wins.bm25_over_tfidf[1]} (${pval(sc.tests.bm25_vs_tfidf)}). ` +
    `LSA on its own is poor here, but blending it in still helps on ${sc.wins.fusion_over_bm25[0]} claims and hurts on ${sc.wins.fusion_over_bm25[1]} (${pval(sc.tests.bm25_lsa_vs_bm25_tuned)}).`;
}

let M = null;

function drawGrid() {
  if (!M) return;
  const m = M.search[state.corpus];
  const g = m.bm25_grid;
  const cv = $("c-grid");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 44, r: 10, t: 22, b: 34 };
  const nx = g.b.length, ny = g.k1.length;
  const cw = (w - pad.l - pad.r) / nx, ch = (h - pad.t - pad.b) / ny;
  const flat = g.ndcg10.flat();
  const lo = Math.min(...flat), hi = Math.max(...flat);
  ctx.font = FONT(12);
  for (let i = 0; i < ny; i++) {
    for (let j = 0; j < nx; j++) {
      const v = g.ndcg10[i][j];
      const t = (v - lo) / (hi - lo || 1);
      ctx.globalAlpha = 0.12 + 0.88 * t;
      ctx.fillStyle = c.bm25;
      const x = pad.l + j * cw, y = pad.t + (ny - 1 - i) * ch;
      ctx.fillRect(x + 1, y + 1, cw - 2, ch - 2);
      ctx.globalAlpha = 1;
      ctx.fillStyle = t > 0.55 ? c.card : c.ink;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(num(v, 3).replace(/^0/, ""), x + cw / 2, y + ch / 2);
      if (g.k1[i] === m.bm25_best.k1 && g.b[j] === m.bm25_best.b) {
        ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.strokeRect(x + 2, y + 2, cw - 4, ch - 4); ctx.lineWidth = 1;
      }
    }
  }
  ctx.fillStyle = c.soft; ctx.textBaseline = "top"; ctx.textAlign = "center";
  g.b.forEach((b, j) => ctx.fillText(String(b), pad.l + (j + 0.5) * cw, h - pad.b + 6));
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  g.k1.forEach((k, i) => ctx.fillText(String(k), pad.l - 6, pad.t + (ny - 1 - i + 0.5) * ch));
  ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText("k1", 4, 2);
  ctx.textAlign = "right"; ctx.textBaseline = "bottom"; ctx.fillText("b", w - pad.r, h - 2);
  // the sliders' current setting, if it lies inside the grid
  const fx = (v, arr) => {
    for (let i = 0; i < arr.length - 1; i++) if (v >= arr[i] && v <= arr[i + 1]) return i + (v - arr[i]) / (arr[i + 1] - arr[i]);
    return null;
  };
  const jx = fx(state.b, g.b), iy = fx(state.k1, g.k1);
  if (jx !== null && iy !== null) {
    ctx.strokeStyle = c.stamp; ctx.lineWidth = 2; ctx.setLineDash([4, 3]);
    ctx.strokeRect(pad.l + jx * cw + 5, pad.t + (ny - 1 - iy) * ch + 5, cw - 10, ch - 10);
    ctx.setLineDash([]); ctx.lineWidth = 1;
  }
  const def = g.ndcg10[g.k1.indexOf(1.2)][g.b.indexOf(0.75)];
  $("cap-grid").textContent =
    `BM25's nDCG@10 on the ${m.queries_tune} tuning questions for each k1 and b (${state.corpus === "cranfield" ? "aeronautics" : "medical"} collection). ` +
    `The boxed cell is the best, ${num(Math.max(...flat), 3)} at k1 = ${m.bm25_best.k1}, b = ${m.bm25_best.b}; the textbook 1.2 and 0.75 score ${num(def, 3)}. ` +
    `The dashed red box is where the sliders are. The surface is flat near the top, and the tuned setting doesn't beat the default by a significant margin on the held-out questions (${pval(m.tests.bm25_tuned_vs_bm25)}).`;
}

function drawScatter() {
  if (!M) return;
  const s = M.search_scatter[state.corpus];
  const cv = $("c-scatter");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const side = Math.min(w, h);
  const pad = { l: 40, r: w - side + 14, t: 20, b: 42 };
  const { X, Y } = frame(ctx, w, h, pad, [0, 1], [0, 1], {
    yticks: [0, 0.25, 0.5, 0.75, 1], xticks: [0, 0.5, 1], ylabel: "BM25", xlabel: "TF-IDF", yfmt: (v) => num(v, 2), xfmt: (v) => num(v, 1),
  });
  ctx.strokeStyle = c.soft; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(1), Y(1)); ctx.stroke(); ctx.setLineDash([]);
  const n = s.tfidf.length;
  let above = 0, below = 0;
  for (let i = 0; i < n; i++) {
    const a = s.tfidf[i], b = s.bm25[i];
    if (b > a + 1e-9) above++; else if (b < a - 1e-9) below++;
    ctx.fillStyle = b > a + 1e-9 ? c.bm25 : b < a - 1e-9 ? c.tfidf : c.soft;
    ctx.globalAlpha = 0.7;
    ctx.beginPath(); ctx.arc(X(a), Y(b), 3.2, 0, 2 * Math.PI); ctx.fill();
  }
  ctx.globalAlpha = 1;
  $("cap-scatter").textContent =
    `Each dot is one ${state.corpus === "cranfield" ? "question" : "claim"}: its nDCG@10 under TF-IDF across, under BM25 up. ` +
    `Above the diagonal BM25 did better (${above}), below it worse (${below}), on it they tied (${n - above - below}). ` +
    `Averages hide how much each method's luck varies question by question.`;
}

function drawRank() {
  if (!M) return;
  const m = M.search[state.corpus];
  const L = m.lsa;
  const cv = $("c-rank");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const ranks = L.fusion.ranks;
  const alone = ranks.map((k) => L.alone[String(k)]);
  const fused = L.fusion.ndcg10.map((row) => Math.max(...row));
  const g = m.bm25_grid;
  const bm = g.ndcg10[g.k1.indexOf(m.bm25_best.k1)][g.b.indexOf(m.bm25_best.b)];
  const all = [...alone, ...fused, bm];
  const lo = Math.floor(Math.min(...all) * 20) / 20, hi = Math.ceil(Math.max(...all) * 20) / 20;
  const pad = { l: 40, r: 14, t: 22, b: 42 };
  const ticks = [];
  for (let v = lo; v <= hi + 1e-9; v += 0.05) ticks.push(Math.round(v * 100) / 100);
  const { X, Y } = frame(ctx, w, h, pad, [0, 300], [lo, hi], {
    yticks: ticks, xticks: [25, 100, 150, 200, 300], xlabel: "LSA dimensions k", ylabel: "nDCG@10, tuning questions", yfmt: (v) => num(v, 2),
  });
  line(ctx, [[X(0), Y(bm)], [X(300), Y(bm)]], c.bm25, 2, [5, 4]);
  line(ctx, ranks.map((k, i) => [X(k), Y(alone[i])]), c.lsa, 2.5, [2, 3]);
  line(ctx, ranks.map((k, i) => [X(k), Y(fused[i])]), c.lsa, 2.5);
  ctx.fillStyle = c.lsa;
  ranks.forEach((k, i) => { ctx.beginPath(); ctx.arc(X(k), Y(fused[i]), 3.5, 0, 2 * Math.PI); ctx.fill(); });
  ctx.font = FONT(12); ctx.textAlign = "right"; ctx.textBaseline = "bottom";
  ctx.fillStyle = c.bm25; ctx.fillText("tuned BM25", X(300), Y(bm) - 3);
  $("cap-rank").textContent =
    `Solid: BM25 blended with LSA at each number of dimensions (best blend weight for each). Dotted: LSA on its own. ` +
    (state.corpus === "cranfield"
      ? `On the aeronautics papers LSA alone already beats BM25 from about 100 dimensions; this small collection about one narrow field suits it. The page uses k = ${L.rank}, weight ${L.weight}.`
      : `On the medical abstracts LSA alone is far worse than BM25: the collection's 26,000 distinct words don't fold into 300 directions. A light blend (weight ${L.weight}, k = ${L.rank}) still adds a little.`);
}

function drawSigma() {
  if (!M) return;
  const L = M.search[state.corpus].lsa;
  const cv = $("c-sigma");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const s = L.sigma;
  const pad = { l: 34, r: 14, t: 20, b: 42 };
  const top = Math.ceil(s[0]);
  const { X, Y } = frame(ctx, w, h, pad, [1, s.length], [0, top], {
    yticks: [0, Math.round(top / 2), top], xticks: [1, 100, 200, 300], xlabel: "i", ylabel: "singular value σᵢ",
  });
  ctx.fillStyle = c.lsaFill;
  ctx.beginPath(); ctx.moveTo(X(1), Y(0));
  s.forEach((v, i) => ctx.lineTo(X(i + 1), Y(v)));
  ctx.lineTo(X(s.length), Y(0)); ctx.fill();
  line(ctx, s.map((v, i) => [X(i + 1), Y(v)]), c.lsa, 2);
  ctx.strokeStyle = c.ink; ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(X(L.rank), Y(0)); ctx.lineTo(X(L.rank), Y(top)); ctx.stroke(); ctx.setLineDash([]);
  $("cap-sigma").textContent =
    `The top ${s.length} singular values. After the first few the spectrum is nearly flat (σ₁ = ${num(s[0], 2)}, σ₃₀₀ = ${num(s[s.length - 1], 2)}), ` +
    `because TF-IDF vectors of different papers are close to perpendicular. That flatness is why the Lanczos iteration needed ${L.steps} steps for 300 values, and why it checks each one: ` +
    `the largest remaining error ‖Aᵀu − σv‖ is ${sci(L.resid)}. The dashed line is the k the page uses.`;
}

function drawLifted() {
  if (!M) return;
  const m = M.search[state.corpus];
  const ex = m.lifted.slice(0, 3);
  const label = state.corpus === "cranfield" ? "question" : "claim";
  $("lifted").innerHTML = `<h3>What the blend finds that BM25 misses</h3>
    <p>Across the ${m.queries_eval} test ${label}s, blending in LSA lifts <b>${m.lifted_count}</b> relevant papers from outside BM25's top ten into it, and pushes <b>${m.pushed_out}</b> out. These share the fewest words with their ${label}:</p>
    <ul class="mistakes">` +
    ex.map((r) => `<li class="ham"><b>${esc(r.query)}</b><span class="meta">Relevant paper: ${esc(r.title)}. Shares ${r.shared.length ? r.shared.map((t) => `<code>${esc(t)}</code>`).join(", ") : "nothing"}; lacks ${r.missing.map((t) => `<code>${esc(t)}</code>`).join(", ")}. BM25 rank ${r.rank_bm25 ?? "none"}, blended rank ${r.rank_fused}.</span></li>`).join("") +
    "</ul>";
}

function drawCorpusCharts() {
  drawGrid(); drawScatter(); drawRank(); drawSigma(); drawLifted();
}

// ---------------------------------------------------------------- neighbours

async function refreshNeighbours() {
  const word = $("nw").value.trim();
  if (!word) { $("near").innerHTML = ""; $("near-note").textContent = ""; return; }
  const r = await call("neighbours", { name: state.corpus, word });
  if (!r.near.length) {
    $("near").innerHTML = "";
    $("near-note").textContent = r.stem ? `“${r.stem}” isn't common enough in this collection to have a direction of its own.` : "";
    return;
  }
  $("near").innerHTML = r.near.map(([t, s]) => `<button type="button" data-t="${esc(t)}">${esc(t)}<i>${num(s, 2)}</i></button>`).join("");
  $("near-note").textContent = `Stems closest to “${r.stem}” by cosine in the ${M.search[state.corpus].lsa.rank}-dimensional LSA space of the ${state.corpus === "cranfield" ? "aeronautics" : "medical"} collection. Click one to look up its neighbours.`;
}
$("nw").addEventListener("input", debounce(refreshNeighbours, 200));
$("near").addEventListener("click", (e) => {
  const t = e.target.closest("button")?.dataset.t;
  if (t) { $("nw").value = t; refreshNeighbours(); }
});

// ---------------------------------------------------------------- spam

const EXAMPLES = [
  ["Dinner plans", "Are you still coming for dinner tonight? I'll save you a seat, just text me when you're close"],
  ["Prize", "Congratulations! You have been selected to receive a £500 gift card. Call 09061234567 now to claim, T&Cs apply"],
  ["Parcel scam", "Your parcel is waiting at our depot. Pay the £1.99 redelivery fee at www.parcel-redeliver.co.uk to rebook"],
  ["Free lunch", "Free for lunch tomorrow? Reply and tell me where"],
  ["Ringtone", "Get the latest ringtones FREE! Text TONE to 85023, 150p per msg, stop to unsubscribe"],
];
$("msg-examples").innerHTML = EXAMPLES.map(([n], i) => `<button type="button" data-i="${i}">${n}</button>`).join("");
$("msg-examples").addEventListener("click", (e) => {
  const i = e.target.closest("button")?.dataset.i;
  if (i !== undefined) { $("msg").value = EXAMPLES[i][1]; classify(); }
});

function fmtP(z) {
  if (z > 6.9) return "over 99.9%";
  if (z < -6.9) return "under 0.1%";
  return pct(1 / (1 + Math.exp(-z)), 1);
}
function fmtOdds(z) {
  const a = Math.abs(z) / Math.LN10;
  const side = z >= 0 ? "spam" : "not spam";
  if (a < 3) return `odds ${num(Math.exp(Math.abs(z)), Math.exp(Math.abs(z)) < 10 ? 1 : 0)} to 1 on ${side}`;
  return `odds about 10${String(Math.floor(a)).split("").map((d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("")} to 1 on ${side}`;
}

let spamReady = null;
let classifySeq = 0;
async function classify() {
  const seq = ++classifySeq;
  await spamReady;
  const r = await call("classify", { text: $("msg").value });
  if (seq !== classifySeq) return;
  const c = colors();
  for (const [id, k] of [["v-nb", "nb"], ["v-lr", "lr"]]) {
    const v = r[k];
    const el = $(id);
    el.querySelector(".p").textContent = `${fmtP(v.log_odds)} spam`;
    el.querySelector(".odds").textContent = fmtOdds(v.log_odds);
    el.querySelector(".stamp")?.remove();
    const s = document.createElement("span");
    s.className = `stamp ${v.log_odds > 0 ? "spam" : "ham"}`;
    s.textContent = v.log_odds > 0 ? "SPAM" : "OK";
    s.setAttribute("aria-hidden", "true");
    el.appendChild(s);
  }
  const lrOf = Object.fromEntries(r.rows.map((x) => [x.token, x.lr]));
  const maxLr = Math.max(...r.rows.map((x) => Math.abs(x.lr)), 0.5);
  $("tokens").innerHTML = r.tokens.map((t) => {
    if (!(t in lrOf)) return `<span class="tok unknown" title="never seen in training">${esc(t)}</span>`;
    const v = lrOf[t] / maxLr;
    const col = v > 0 ? c.stamp : c.ham;
    return `<span class="tok" style="background:${col}${Math.round(Math.min(1, Math.abs(v)) * 0.45 * 255).toString(16).padStart(2, "0")}">${esc(t)}</span>`;
  }).join("") || `<span class="soft small">Type a message.</span>`;
  const rows = r.rows.slice(0, 14);
  const mNb = Math.max(...rows.map((x) => Math.abs(x.nb)), 1), mLr = Math.max(...rows.map((x) => Math.abs(x.lr)), 0.5);
  const bar = (v, m) => {
    const wv = (Math.min(1, Math.abs(v) / m) * 50).toFixed(1);
    return `<div class="cbar"><span style="${v >= 0 ? "left:50%" : `left:${50 - wv}%`};width:${wv}%;background:${v >= 0 ? "var(--stamp)" : "var(--ham)"}"></span></div>`;
  };
  $("contrib").innerHTML = `<thead><tr><th>Token</th><th class="bar-cell"></th><th class="num">Naive Bayes</th><th class="bar-cell"></th><th class="num">Logistic regression</th></tr></thead><tbody>` +
    `<tr><td class="soft">starting odds</td><td class="bar-cell">${bar(r.nb.bias, mNb)}</td><td class="num">${num(r.nb.bias, 2)}</td><td class="bar-cell">${bar(r.lr.bias, mLr)}</td><td class="num">${num(r.lr.bias, 2)}</td></tr>` +
    rows.map((x) => `<tr><td class="mono">${esc(x.token)}</td><td class="bar-cell">${bar(x.nb, mNb)}</td><td class="num">${num(x.nb, 2)}</td><td class="bar-cell">${bar(x.lr, mLr)}</td><td class="num">${num(x.lr, 2)}</td></tr>`).join("") +
    `<tr><td><b>total log odds</b></td><td></td><td class="num"><b>${num(r.nb.log_odds, 2)}</b></td><td></td><td class="num"><b>${num(r.lr.log_odds, 2)}</b></td></tr></tbody>`;
}
$("msg").addEventListener("input", debounce(classify, 180));

function drawRoc() {
  if (!M) return;
  const S = M.spam.curves;
  const cv = $("c-roc");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 42, r: 14, t: 22, b: 42 };
  const { X, Y } = frame(ctx, w, h, pad, [0, 0.1], [0.7, 1], {
    yticks: [0.7, 0.8, 0.9, 1], xticks: [0, 0.025, 0.05, 0.075, 0.1], xlabel: "real messages wrongly flagged", ylabel: "spam caught",
    yfmt: (v) => pct(v), xfmt: (v) => pct(v, 1),
  });
  ctx.save(); ctx.beginPath(); ctx.rect(pad.l, pad.t - 4, w - pad.l - pad.r, h - pad.t - pad.b + 4); ctx.clip();
  for (const [k, col] of [["nb", c.tfidf], ["lr", c.bm25]]) {
    const pts = [];
    S[k].roc.forEach(([f, t], i) => { if (i) pts.push([X(f), Y(S[k].roc[i - 1][1])]); pts.push([X(f), Y(t)]); });
    line(ctx, pts, col, 2.5);
  }
  ctx.restore();
  $("cap-roc").textContent =
    `ROC curves on the held-out fifth (${M.spam.split.test} messages, ${M.spam.split.test_spam} spam), zoomed into the corner that matters. ` +
    `Area under the curve: Naive Bayes ${num(S.nb.auc, 4)}, logistic regression ${num(S.lr.auc, 4)}. ` +
    `Over 10-fold cross-validation the averages are ${num(M.spam.cv_mean.nb, 4)} and ${num(M.spam.cv_mean.lr, 4)}, and logistic regression wins in ${M.spam.lr_better_folds} of ${M.spam.folds} folds.`;
}

function drawPr() {
  if (!M) return;
  const S = M.spam.curves;
  const cv = $("c-pr");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  const c = colors();
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 42, r: 14, t: 22, b: 42 };
  const { X, Y } = frame(ctx, w, h, pad, [0.5, 1], [0.5, 1], {
    yticks: [0.5, 0.75, 1], xticks: [0.5, 0.75, 1], xlabel: "recall: share of spam caught", ylabel: "precision: share of flagged that is spam",
    yfmt: (v) => pct(v), xfmt: (v) => pct(v),
  });
  ctx.save(); ctx.beginPath(); ctx.rect(pad.l, pad.t - 4, w - pad.l - pad.r, h - pad.t - pad.b + 4); ctx.clip();
  for (const [k, col] of [["nb", c.tfidf], ["lr", c.bm25]]) line(ctx, S[k].pr.map(([r, p]) => [X(r), Y(p)]), col, 2.5);
  ctx.restore();
  $("cap-pr").textContent =
    `Precision against recall on the same held-out messages. With spam only ${pct(M.spam.spam / M.spam.messages)} of the traffic, this view is harsher than the ROC curve. ` +
    `Average precision: Naive Bayes ${num(S.nb.ap, 3)}, logistic regression ${num(S.lr.ap, 3)}.`;
}

function drawThreshold() {
  if (!M) return;
  const sc = M.spam.split_scores;
  const s = sc[state.thrModel];
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < s.length; i++) {
    const p = s[i] > state.thr;
    if (sc.y[i]) p ? tp++ : fn++; else p ? fp++ : tn++;
  }
  const prob = 1 / (1 + Math.exp(-state.thr));
  $("thr-out").textContent = prob > 0.999 ? `${pct(prob, 3)}` : prob < 0.001 ? `${pct(prob, 3)}` : pct(prob, 1);
  $("confusion").innerHTML = `<div class="h"></div><div class="h">Called spam</div><div class="h">Let through</div>
    <div class="h">Spam</div><div><b>${tp}</b>caught</div><div class="${fn ? "bad" : ""}"><b>${fn}</b>missed</div>
    <div class="h">Real</div><div class="${fp ? "bad" : ""}"><b>${fp}</b>lost</div><div><b>${tn}</b>delivered</div>`;
  const prec = tp + fp ? tp / (tp + fp) : 1, rec = tp / (tp + fn);
  $("thr-readout").innerHTML = `<span>Precision<b>${pct(prec, 1)}</b></span><span>Recall<b>${pct(rec, 1)}</b></span><span>Real messages lost<b>${pct(fp / (fp + tn), 2)}</b></span>`;
}
$("thr").addEventListener("input", (e) => { state.thr = Number(e.target.value); drawThreshold(); });
$("thr-model").addEventListener("click", (e) => {
  const v = e.target.closest("button")?.dataset.v;
  if (!v) return;
  state.thrModel = v; setPressed("thr-model", v); drawThreshold();
});

function drawWords() {
  const W = M.spam.words;
  const li = (rows) => rows.slice(0, 20).map(([t]) => `<li>${esc(t)}</li>`).join("");
  $("w-nb").innerHTML = li(W.nb_spam);
  $("w-lr").innerHTML = li(W.lr_spam);
  $("words-note").textContent =
    `Ranked by weight, among tokens in at least five training messages. Naive Bayes ranks by how much likelier a word is in spam than in ham, so it favours words that almost only ever appear in spam. ` +
    `Logistic regression spreads credit across correlated words and leans on the pattern tokens. Neither list was written by hand.`;
}

function drawMistakes() {
  const S = M.spam;
  // The collection is raw 2010 phone traffic; leave the explicit ones off the page.
  const clean = S.mistakes.filter((m) => !/xxx|sex|naked|porn|horny|babe|pics|dating|shit|fuck/i.test(m.text));
  const missed = clean.filter((m) => m.spam).sort((a, b) => a.lr - b.lr).slice(0, 4);
  const lost = clean.filter((m) => !m.spam).sort((a, b) => b.nb - a.nb).slice(0, 4);
  const list = [...missed, ...lost];
  $("mistakes-note").textContent =
    `Of the ${S.split.test} held-out messages, ${S.mistake_count} fool at least one model. Naive Bayes is often wrong with total confidence: it gives ${pct(S.extreme.nb)} of all held-out messages odds beyond a million to one, because it treats every word as independent evidence and multiplies them all. Logistic regression gives ${pct(S.extreme.lr)} such odds. Below: the spam logistic regression was surest was real, then the real messages Naive Bayes was surest were spam. A few explicit messages from the collection are left off the page.`;
  $("mistakes").innerHTML = list.map((m) => `<li class="${m.spam ? "" : "ham"}">${esc(m.text)}<span class="meta">Really ${m.spam ? "spam" : "a real message"}. Naive Bayes: ${fmtP(m.nb)} spam. Logistic regression: ${fmtP(m.lr)} spam.</span></li>`).join("");
}

// ---------------------------------------------------------------- start

metricsP.then((m) => {
  M = m;
  for (const el of document.querySelectorAll("[data-m]")) {
    const v = get(m, el.dataset.m);
    el.textContent = typeof v === "number" ? num(v) : v ?? "";
  }
  drawTables(m);
  drawSat();
  drawCorpusCharts();
  drawRoc(); drawPr(); drawThreshold(); drawWords(); drawMistakes();
  const S = m.spam;
  $("spam-verdict").textContent =
    `Logistic regression is the better filter here: cross-validated AUC ${num(S.cv_mean.lr, 4)} against ${num(S.cv_mean.nb, 4)}, ahead in all ${S.folds} folds. ` +
    `On the held-out messages, at the usual 50% line, it lost ${S.curves.lr.confusion.fp} real messages and caught ${pct(S.curves.lr.confusion.recall)} of spam; Naive Bayes lost ${S.curves.nb.confusion.fp} and caught ${pct(S.curves.nb.confusion.recall)}.`;
});

const ready = runtime.ready.then(() => call("warm_search", { name: "cranfield" }));
ready.then(async (w) => {
  await loadBench();
  await runSearch(true);
  $("search-stats").textContent += ` · index built in ${num(w.seconds, 1)} s`;
  refreshNeighbours();
  spamReady = call("warm_spam", {}).then((s) => {
    $("spam-status").textContent = `Both models trained in this tab on ${num(s.vocab)} distinct tokens: Naive Bayes in ${num(s.nb_seconds, 2)} s, logistic regression in ${num(s.lr_seconds, 1)} s (${num(s.iterations)} gradient steps).`;
  });
  classify();
}, () => {
  $("results").innerHTML = `<div class="empty">Python couldn't start, so the search can't run. The tables and charts below still work.</div>`;
});

onThemeChange(() => {
  drawSat(); drawCorpusCharts(); drawRoc(); drawPr();
  if (lastResults) renderResults(lastResults, $("q").value, false);
  if (spamReady) classify();
});
window.addEventListener("resize", debounce(() => { drawSat(); drawCorpusCharts(); drawRoc(); drawPr(); }, 150));
