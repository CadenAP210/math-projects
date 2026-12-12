import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const own = [
  "bluff/__init__.py", "bluff/game.py", "bluff/cfr.py", "bluff/analysis.py",
  "web/__init__.py", "web/bridge.py", "data/web/strategy.npz", "data/web/metrics.json",
].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files: own, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. The AI's moves are chosen there.");
const call = (fn, args) => runtime.call(fn, args);
const metricsP = fetch("../data/web/metrics.json").then((r) => r.json());

const num = (v, d = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }).replace("-", "−");
const signed = (v, d = 2) => (v > 0 ? "+" : "") + num(v, d);
const pct = (v, d = 0) => `${num(v * 100, d)}%`;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const sci = (v) => {
  const [m, e] = Number(v).toExponential(1).split("e");
  return `${m} × 10${e.startsWith("-") ? "⁻" : ""}${e.replace(/[-+]/, "").split("").map((d) => SUP[d]).join("")}`;
};
const chips = (n) => `${n} chip${Math.abs(n) === 1 ? "" : "s"}`;

function colors() {
  return {
    ink: cssColor("--ink"), soft: cssColor("--ink-soft"), rule: cssColor("--rule"), panel: cssColor("--panel"),
    you: cssColor("--you"), ai: cssColor("--ai"), jack: cssColor("--jack"), jackLo: cssColor("--jack-lo"),
    steel: cssColor("--steel"), call: cssColor("--call"), fold: cssColor("--fold"), gravelHi: cssColor("--gravel-hi"),
    shade: cssColor("--shade"),
  };
}
const FONT = (px, w = 400) => `${w} ${px}px system-ui, sans-serif`;
const MONO = (px) => `400 ${px}px ui-monospace, Menlo, monospace`;

/* ================================================================ the lane */

const LANE = { x0: 34, x1: 666, top: 54, bottom: 170 };
const posX = (card) => LANE.x0 + ((card + 0.5) / 13) * (LANE.x1 - LANE.x0); // card is 0-based
const SVG = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, parent) => {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
};

function drawLane(view) {
  const svg = $("lane");
  svg.textContent = "";
  // On a phone the 700-unit lane is drawn at half size; scale text and boules back up so they stay legible.
  const S = Math.min(1.7, Math.max(1, 520 / (svg.getBoundingClientRect().width || 700)));
  const defs = el("defs", {}, svg);
  const steel = (id, tone) => {
    const g = el("radialGradient", { id, cx: "35%", cy: "30%", r: "75%" }, defs);
    el("stop", { offset: "0%", "stop-color": "var(--steel-hi)" }, g);
    el("stop", { offset: "55%", "stop-color": tone }, g);
    el("stop", { offset: "100%", "stop-color": "var(--steel-lo)" }, g);
  };
  steel("g-you", "var(--steel)");
  steel("g-ai", "var(--steel)");
  const jg = el("radialGradient", { id: "g-jack", cx: "35%", cy: "30%", r: "75%" }, defs);
  el("stop", { offset: "0%", "stop-color": "#fff3c4" }, jg);
  el("stop", { offset: "60%", "stop-color": "var(--jack)" }, jg);
  el("stop", { offset: "100%", "stop-color": "var(--jack-lo)" }, jg);

  // the lane: a darker strip of raked gravel with board edges
  el("rect", { x: LANE.x0 - 14, y: LANE.top - 14, width: LANE.x1 - LANE.x0 + 28, height: LANE.bottom - LANE.top + 28, rx: 6, fill: "var(--gravel)", stroke: "var(--rule)", "stroke-width": 2 }, svg);
  for (let k = 0; k < 13; k++) {
    const x = posX(k);
    el("line", { x1: x, x2: x, y1: LANE.top - 6, y2: LANE.bottom + 6, stroke: "var(--rule)", "stroke-width": 1, "stroke-dasharray": "2 5" }, svg);
    const t = el("text", { x, y: LANE.bottom + 30 + 6 * S, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace", "font-size": 15 * S, fill: "var(--ink-soft)" }, svg);
    t.textContent = k + 1;
  }
  // a measuring tape along the bottom edge
  el("line", { x1: LANE.x0, x2: LANE.x1, y1: LANE.bottom + 14, y2: LANE.bottom + 14, stroke: "var(--jack-lo)", "stroke-width": 3 }, svg);
  for (let k = 0; k <= 13; k++) {
    const x = LANE.x0 + (k / 13) * (LANE.x1 - LANE.x0);
    el("line", { x1: x, x2: x, y1: LANE.bottom + 9, y2: LANE.bottom + 19, stroke: "var(--jack-lo)", "stroke-width": 2 }, svg);
  }

  if (!view) return;
  const cy = (LANE.top + LANE.bottom) / 2;
  const showdown = view.done && view.ai_card !== undefined;
  // distance strings at the end of the hand
  if (showdown && view.jack !== null) {
    for (const [card, y, col] of [[view.card, cy - 30, "var(--you)"], [view.ai_card, cy + 30, "var(--ai)"]]) {
      el("line", { x1: posX(view.jack), y1: cy, x2: posX(card), y2: y, stroke: col, "stroke-width": 2, "stroke-dasharray": "5 4" }, svg);
      const d = Math.abs(card - view.jack);
      // the measured distance: above your boule, below the AI's, clear of the strings
      const r = 21 * Math.min(S, 1.15);
      const lab = el("text", { x: posX(card), y: y < cy ? y - r - 8 : y + r + 12 * S, "text-anchor": "middle", "font-family": "ui-monospace, Menlo, monospace", "font-size": 12 * S, fill: col }, svg);
      lab.textContent = `${d} away`;
    }
  }
  const boule = (card, y, who) => {
    const g = el("g", { class: `boule ${who}` }, svg);
    const r = 21 * Math.min(S, 1.15);
    el("ellipse", { cx: posX(card) + 3, cy: y + r - 2, rx: r - 2, ry: 5, fill: "var(--shadow)" }, g);
    el("circle", { cx: posX(card), cy: y, r, fill: `url(#g-${who})`, stroke: who === "you" ? "var(--you)" : "var(--ai)", "stroke-width": 3 }, g);
    // engraved stripes, as real boules have
    el("path", { d: `M ${posX(card) - 15} ${y - 7} q 15 -6 30 0 M ${posX(card) - 15} ${y + 7} q 15 6 30 0`, fill: "none", stroke: "var(--steel-lo)", "stroke-width": 1, opacity: 0.6 }, g);
    const t = el("text", { x: posX(card), y: y + 6 * S, "text-anchor": "middle", "font-family": "system-ui, sans-serif", "font-weight": 700, "font-size": 17 * S, fill: "#1d211e" }, g);
    t.textContent = card + 1;
    return g;
  };
  boule(view.card, cy - 30, "you");
  if (showdown) {
    boule(view.ai_card, cy + 30, "ai");
  } else {
    // the AI's boule, still in its hand
    const g = el("g", {}, svg);
    el("circle", { cx: LANE.x1 + 2, cy: LANE.top - 30, r: 17, fill: "var(--steel-lo)", stroke: "var(--ai)", "stroke-width": 3, opacity: 0.85 }, g);
    const t = el("text", { x: LANE.x1 + 2, y: LANE.top - 24, "text-anchor": "middle", "font-family": "system-ui, sans-serif", "font-weight": 700, "font-size": 16, fill: "#eef" }, g);
    t.textContent = "?";
  }
  const jackAt = view.jack !== null ? view.jack : view.unseen_jack;
  if (jackAt !== null && jackAt !== undefined) {
    const real = view.jack !== null;
    const g = el("g", { class: "jack", opacity: real ? 1 : 0.45 }, svg);
    el("circle", { cx: posX(jackAt), cy, r: 10 * S, fill: "url(#g-jack)", stroke: "var(--jack-lo)", "stroke-width": 2, "stroke-dasharray": real ? "none" : "3 3" }, g);
    if (real && view.history.endsWith("/") && !prefersReducedMotion() && !view.done) {
      // the one moment that moves: the jack rolls in from the left
      const from = LANE.x0 - posX(jackAt);
      g.animate([{ transform: `translateX(${from}px)` }, { transform: "translateX(0)" }], { duration: 700, easing: "cubic-bezier(.2,.8,.3,1)" });
    }
  }
}

/* ================================================================ playing */

const game = { view: null, hands: 0, busy: false };

function actionLabel(a, view) {
  if (a.code === "k") return "Check";
  if (a.code === "f") return "Fold";
  if (a.code === "c") return `Call <span class="amt">${view.to_call}</span>`;
  const n = view.to_call + view.bet_size;
  return `${a.name === "raise" ? "Raise" : "Bet"} <span class="amt">${n}</span>`;
}

function renderActions() {
  const box = $("actions");
  const v = game.view;
  box.textContent = "";
  if (!v || v.done) {
    const b = document.createElement("button");
    b.className = "primary";
    b.textContent = v ? "Next hand" : "Deal";
    b.addEventListener("click", deal);
    box.appendChild(b);
    return;
  }
  for (const a of v.actions) {
    const b = document.createElement("button");
    b.innerHTML = actionLabel(a, v);
    b.addEventListener("click", () => play(a.code));
    box.appendChild(b);
  }
}

function cardName(c) { return c + 1; }

function renderLog() {
  const v = game.view;
  const log = $("log");
  log.textContent = "";
  if (!v) return;
  const line = (tag, cls, html) => {
    const li = document.createElement("li");
    li.innerHTML = `<span class="tag ${cls}">${tag}</span><span>${html}</span>`;
    log.appendChild(li);
  };
  line("You", "you", `hold <b>${cardName(v.card)}</b> and act ${v.seat === 0 ? "first" : "second"} this hand.`);
  for (const e of v.events) {
    if (e.who === "jack") line("Jack", "jack", `lands on <b>${e.jack + 1}</b>.`);
    else if (e.who === "ai") line("AI", "ai", `${e.action}s.`);
    else line("You", "you", `${e.action}.`);
  }
  if (v.done) {
    const li = document.createElement("li");
    li.className = "result";
    let how;
    if (v.end === "fold") how = v.folder === v.seat ? "You folded" : "The AI folded";
    else how = `Showdown: AI held ${v.ai_card + 1}`;
    const r = v.result;
    li.innerHTML = `<span class="tag">${r > 0 ? "Won" : r < 0 ? "Lost" : "Split"}</span><span>${how}. ${r === 0 ? "Nobody gains." : `You ${r > 0 ? "win" : "lose"} ${chips(Math.abs(r))}.`}${v.unseen_jack !== null && v.unseen_jack !== undefined ? ` The AI held ${v.ai_card + 1}; the jack would have landed on ${v.unseen_jack + 1}.` : ""}</span>`;
    log.appendChild(li);
  }
}

function renderBoard(st) {
  $("b-hands").textContent = st.hands;
  const net = $("b-net");
  net.textContent = (st.net > 0 ? "+" : "") + st.net;
  net.className = `board-n ${st.net > 0 ? "pos" : st.net < 0 ? "neg" : ""}`;
  $("b-cost").textContent = num(st.mistake_cost, 1);
}

function renderTable() {
  const v = game.view;
  drawLane(v);
  if (v) {
    const me = v.seat;
    $("pot").textContent = v.put[0] + v.put[1];
    $("put-me").textContent = v.put[me];
    $("put-ai").textContent = v.put[1 - me];
    $("seat-me").textContent = me === 0 ? "acts first" : "acts second";
    $("seat-ai").textContent = me === 0 ? "acts second" : "acts first";
    renderBoard(v.stats);
    renderLeaks(v.stats);
  }
  renderActions();
  renderLog();
  if (v && v.done) renderThinking(v);
}

async function deal() {
  if (game.busy) return;
  game.busy = true;
  try {
    game.view = await call("new_hand", { human_seat: game.hands % 2 });
    game.hands += 1;
    $("thinking").hidden = true;
    renderTable();
  } finally {
    game.busy = false;
  }
}

async function play(code) {
  if (game.busy) return;
  game.busy = true;
  for (const b of $("actions").querySelectorAll("button")) b.disabled = true;
  try {
    game.view = await call("act", { action: code });
    renderTable();
  } finally {
    game.busy = false;
  }
}

/* ================================================================ after the hand */

function evRows(e, chosenIdx, probs, who) {
  const vals = e.ev.map((x) => (x === null ? NaN : x));
  let html = `<div class="ev-rows"><span></span><span class="num" style="text-align:left">${who === "ai" ? "how often it plays this" : "how often the equilibrium plays it"}</span><span></span><span class="num">worth</span>`;
  e.actions.forEach((name, i) => {
    const v = vals[i];
    html += `<span class="${i === chosenIdx ? "chosen" : ""}">${name}</span><span class="bar"><i style="width:${Math.max(probs[i] * 100, probs[i] > 0 ? 1 : 0)}%"></i></span><span class="num">${pct(probs[i])}</span><span class="num ${i === chosenIdx ? "chosen" : ""}">${Number.isFinite(v) ? signed(v) : "–"}</span>`;
  });
  return `${html}</div>`;
}

function belief(b) {
  const max = Math.max(...b, 1e-9);
  return `<div class="belief" aria-hidden="true">${b.map((p) => `<i style="height:${(p / max) * 100}%"></i>`).join("")}</div><div class="belief-x">${b.map((_, i) => `<span>${i + 1}</span>`).join("")}</div>`;
}

function explainAI(e, v) {
  const card = v.ai_card + 1;
  const where = e.round === 1 ? `with the jack on ${v.jack + 1}` : "before the jack";
  const i = e.actions.indexOf(e.action);
  const used = e.probs.map((p, k) => [p, k]).filter(([p]) => p > 0.04);
  let say = `Holding <b>${card}</b> ${where}, it chose to <b>${e.action}</b>. It does that with this card here ${pct(e.probs[i])} of the time.`;
  if (e.bluff) {
    say += ` This bet was a bluff: once called, ${card} wins only ${pct(e.called_share)} of the time against the hands that call.`;
  } else if (e.called_share !== undefined) {
    say += ` A value bet: against the hands that call, it wins ${pct(e.called_share)} of the time.`;
  }
  if (used.length >= 2) {
    const evs = used.map(([, k]) => e.ev[k]).filter((x) => x !== null);
    const gap = Math.max(...evs) - Math.min(...evs);
    if (gap < 0.03) say += ` The actions it mixes are worth the same to this card (within ${num(Math.max(gap, 0.005), 2)} chips), so neither would gain it anything by being played more often. That balance is what makes it impossible to exploit.`;
  } else if (e.probs[i] > 0.995) {
    say += " It always plays this card this way here.";
  } else if (e.probs[i] > 0.9) {
    say += " It almost always plays this card this way here.";
  }
  return say;
}

function explainYou(e, v) {
  const i = e.actions.indexOf(e.action);
  const vals = e.ev.map((x) => (x === null ? -Infinity : x));
  const best = vals.indexOf(Math.max(...vals));
  const card = v.card + 1;
  if (e.cost < 0.02) {
    return `You chose to <b>${e.action}</b> with ${card}. That was the best choice${e.eq[i] < 0.97 && e.eq[i] > 0.03 ? " (the equilibrium mixes here, and your choice was as good as the alternatives)" : ""}.`;
  }
  return `You chose to <b>${e.action}</b> with ${card}. <b>${e.actions[best][0].toUpperCase() + e.actions[best].slice(1)}</b> was worth ${num(e.cost)} chips more on average. The equilibrium would ${e.actions.map((n, k) => (e.eq[k] > 0.03 ? `${n} ${pct(e.eq[k])}` : null)).filter(Boolean).join(", ")}.`;
}

function renderThinking(v) {
  const box = $("thinking-body");
  const cards = [];
  for (const e of v.events) {
    if (e.who === "ai") {
      const i = e.actions.indexOf(e.action);
      cards.push(`<div class="decision"><h4>AI ${e.action}s${e.bluff ? '<span class="tag-bluff">bluff</span>' : ""}</h4><p>${explainAI(e, v)}</p>${evRows(e, i, e.probs, "ai")}<p style="margin-top:10px;font-size:.85rem">What it believed you held at that moment:</p>${belief(e.belief)}</div>`);
    } else if (e.who === "you") {
      const i = e.actions.indexOf(e.action);
      cards.push(`<div class="decision you"><h4>You ${e.action === "check" || e.action === "fold" || e.action === "call" ? e.action : e.action}</h4><p>${explainYou(e, v)}</p>${evRows(e, i, e.eq, "you")}</div>`);
    }
  }
  box.innerHTML = `<p class="prose narrow">"Worth" is the expected number of chips won or lost over the whole hand, counting what's already in the pot, if both sides keep playing the equilibrium from that point on. Each AI card's beliefs come from the equilibrium too: which of your cards would have played the way you did.</p><div class="thinking-grid">${cards.join("")}</div>`;
  $("thinking").hidden = false;
}

/* ================================================================ your leaks */

function describeHistory(h) {
  if (!h) return "opening the betting";
  const parts = h.split("/");
  const words = (seg) => {
    let bets = 0;
    return seg.split("").map((c) => {
      if (c === "b") { bets += 1; return bets > 1 ? "raise" : "bet"; }
      return { k: "check", c: "call", f: "fold" }[c];
    });
  };
  const before = words(parts[0]);
  if (parts.length === 1) return `before the jack, after ${before.join(", ")}`;
  const after = words(parts[1]);
  return `after ${before.join(", ")}, jack, ${after.length ? after.join(", ") : "nothing yet"}`;
}

function renderLeaks(st) {
  const ol = $("leaks");
  if (!st.leaks.length) {
    ol.innerHTML = `<li class="empty">${st.decisions ? `No costly decisions yet in ${st.decisions} decisions. ` : ""}Decisions that cost more than 0.05 chips show up here.</li>`;
    return;
  }
  ol.innerHTML = st.leaks
    .map((L) => `<li>With <b>${L.card + 1}</b>${L.jack !== null ? ` and the jack on ${L.jack + 1}` : ""}, ${esc(describeHistory(L.history))}: you chose to ${L.chose} where ${L.best} was better. <span class="num">${num(L.cost)} chips${L.times > 1 ? ` over ${L.times} times` : ""}</span></li>`)
    .join("");
}

async function priceHabits() {
  const out = $("price-out");
  out.textContent = "Working out the best response to your play…";
  const r = await call("style_report", {});
  if (r.observed < 10) {
    out.innerHTML = `Only ${r.observed} decisions so far. The model still mostly assumes you play the equilibrium, so play some more hands for a meaningful number.`;
  }
  const br = (r.seats[0].best_response + r.seats[1].best_response) / 2;
  const fair = (r.seats[0].fair + r.seats[1].fair) / 2;
  const eqw = (r.seats[0].equilibrium + r.seats[1].equilibrium) / 2;
  out.innerHTML += `<p>From ${r.observed} decisions: an opponent playing the best response to your habits would win <span class="big">${signed(br - fair, 2)}</span> chips per hand more than against perfect play. The equilibrium AI wins ${signed(eqw - fair, 2)} more. Over both seats the game itself is even.</p>`;
}

/* ================================================================ charts */

function frame(ctx, w, h, pad, xr, yr, opt = {}) {
  const c = colors();
  const lx = opt.logx, ly = opt.logy;
  const tx = (x) => (lx ? Math.log10(x) : x);
  const ty = (y) => (ly ? Math.log10(y) : y);
  const X = (x) => pad.l + ((tx(x) - tx(xr[0])) / (tx(xr[1]) - tx(xr[0]))) * (w - pad.l - pad.r);
  const Y = (y) => h - pad.b - ((ty(y) - ty(yr[0])) / (ty(yr[1]) - ty(yr[0]))) * (h - pad.t - pad.b);
  ctx.font = FONT(12);
  ctx.lineWidth = 1;
  ctx.strokeStyle = c.rule;
  ctx.fillStyle = c.soft;
  for (const y of opt.yticks || []) {
    ctx.beginPath(); ctx.moveTo(pad.l, Y(y)); ctx.lineTo(w - pad.r, Y(y)); ctx.stroke();
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    ctx.fillText(opt.yfmt ? opt.yfmt(y) : y, pad.l - 6, Y(y));
  }
  for (const x of opt.xticks || []) {
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    ctx.fillText(opt.xfmt ? opt.xfmt(x) : x, X(x), h - pad.b + 6);
  }
  if (opt.xlabel) { ctx.textAlign = "right"; ctx.textBaseline = "bottom"; ctx.fillText(opt.xlabel, w - pad.r, h - 2); }
  if (opt.ylabel) { ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText(opt.ylabel, pad.l, 2); }
  return { X, Y };
}

function line(ctx, pts, color, width = 2, dash = []) {
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.stroke(); ctx.setLineDash([]);
}

function drawBluff(M) {
  const cv = $("c-bluff");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const c = colors();
  const pad = { l: 44, r: 16, t: 26, b: 44 };
  const { X, Y } = frame(ctx, w, h, pad, [0.18, 0.44], [0.18, 0.44], {
    xticks: [0.2, 0.25, 0.3, 0.35, 0.4], yticks: [0.2, 0.25, 0.3, 0.35, 0.4], xfmt: pct, yfmt: pct,
    xlabel: "pot odds say b / (p + 2b)", ylabel: "share of bets that are bluffs",
  });
  line(ctx, [[X(0.18), Y(0.18)], [X(0.44), Y(0.44)]], c.soft, 1.5, [5, 4]);
  // spread the points sharing a pot-odds value a little so they don't overlap
  const groups = {};
  for (const r of M.bluffs) (groups[r.bluff_theory.toFixed(3)] ||= []).push(r);
  for (const rows of Object.values(groups)) {
    rows.forEach((r, k) => {
      const dx = (k - (rows.length - 1) / 2) * 9;
      ctx.fillStyle = r.player === 0 ? c.jackLo : c.shade;
      ctx.beginPath();
      ctx.arc(X(r.bluff_theory) + dx, Y(r.bluff_share), 6, 0, 2 * Math.PI);
      ctx.fill();
    });
  }
  ctx.font = FONT(12);
  ctx.textAlign = "left"; ctx.textBaseline = "middle";
  const ly = pad.t + 10;
  ctx.fillStyle = c.jackLo; ctx.beginPath(); ctx.arc(pad.l + 14, ly + 16, 5, 0, 7); ctx.fill();
  ctx.fillStyle = c.ink; ctx.fillText("first to act", pad.l + 24, ly + 16);
  ctx.fillStyle = c.shade; ctx.beginPath(); ctx.arc(pad.l + 14, ly + 34, 5, 0, 7); ctx.fill();
  ctx.fillStyle = c.ink; ctx.fillText("second to act, after a check", pad.l + 24, ly + 34);
  const o = M.overall;
  $("cap-bluff").textContent =
    `Each dot is one spot after the jack where a player can open the betting; the dashed line is where the pot-odds rule would put it. Pots of 2, 6 and 10 chips give the three columns. Overall the AI opens the betting ${pct(o.bet)} of the times it can, and ${pct(o.bluff_of_bets)} of those bets are bluffs.`;
}

const ACTION_COLOR = (name, c) => ({ fold: c.fold, check: c.steel, call: c.call, bet: c.ai, raise: c.jackLo })[name];

let spotList = [];
async function drawSpot() {
  const h = $("spot").value;
  const jack = Number($("jack").value) - 1;
  $("jack-v").textContent = jack + 1;
  const s = await call("spot", { history: h, jack });
  const cv = $("c-spot");
  const { ctx, width: w, height: H } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, H);
  const c = colors();
  const pad = { l: 46, r: 12, t: 30, b: 34 };
  const top = pad.t, mid = pad.t + (H - pad.t - pad.b) * 0.42, gap = 22;
  const cw = (w - pad.l - pad.r) / 13;
  const after = s.round === 1;
  ctx.font = FONT(12);
  // stacked strategy bars
  for (let k = 0; k < 13; k++) {
    if (after && k === jack) continue;
    let y = mid;
    s.strategy[k].forEach((p, a) => {
      const hgt = p * (mid - top);
      ctx.fillStyle = ACTION_COLOR(s.names[a], c);
      ctx.fillRect(pad.l + k * cw + 3, y - hgt, cw - 6, hgt);
      y -= hgt;
    });
  }
  ctx.fillStyle = c.soft; ctx.textAlign = "left"; ctx.textBaseline = "top";
  ctx.fillText("how often each action is played", pad.l, 4);
  // legend
  let lx = w - pad.r;
  ctx.textAlign = "right";
  for (const name of [...s.names].reverse()) {
    const tw = ctx.measureText(name).width;
    ctx.fillStyle = c.ink; ctx.fillText(name, lx, 4);
    ctx.fillStyle = ACTION_COLOR(name, c); ctx.fillRect(lx - tw - 16, 6, 11, 11);
    lx -= tw + 30;
  }
  // EV lines
  const evs = s.ev.flat().filter((x) => x !== null);
  let lo = Math.min(...evs), hi = Math.max(...evs);
  if (!(hi > lo)) { lo -= 1; hi += 1; }
  const y0 = mid + gap, y1 = H - pad.b;
  const Y = (v) => y1 - ((v - lo) / (hi - lo)) * (y1 - y0);
  const X = (k) => pad.l + (k + 0.5) * cw;
  ctx.strokeStyle = c.rule; ctx.lineWidth = 1; ctx.fillStyle = c.soft; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  const step = (hi - lo) > 8 ? 4 : (hi - lo) > 4 ? 2 : 1;
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(w - pad.r, Y(v)); ctx.stroke();
    ctx.fillText(signed(v, 0), pad.l - 6, Y(v));
  }
  ctx.textAlign = "left"; ctx.textBaseline = "bottom";
  ctx.fillText("worth of each action, chips", pad.l, y0 - 2);
  s.names.forEach((name, a) => {
    const pts = [];
    for (let k = 0; k < 13; k++) {
      const v = s.ev[k][a];
      if (v === null || (after && k === jack)) { if (pts.length) { line(ctx, pts, ACTION_COLOR(name, c), 2.5); pts.length = 0; } continue; }
      pts.push([X(k), Y(v)]);
    }
    line(ctx, pts, ACTION_COLOR(name, c), 2.5);
    for (let k = 0; k < 13; k++) {
      const v = s.ev[k][a];
      if (v === null || (after && k === jack)) continue;
      ctx.fillStyle = ACTION_COLOR(name, c);
      ctx.beginPath(); ctx.arc(X(k), Y(v), s.strategy[k][a] > 0.04 ? 4 : 2, 0, 7); ctx.fill();
    }
  });
  // card labels and the jack
  ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.font = MONO(12);
  for (let k = 0; k < 13; k++) {
    ctx.fillStyle = after && k === jack ? c.jackLo : c.soft;
    ctx.fillText(after && k === jack ? "jack" : k + 1, X(k), H - pad.b + 8);
  }
  const who = s.player === 0 ? "first player" : "second player";
  const sh = s.called_share;
  let say = `The ${who} to act, ${describeHistory(h)}. Pot ${s.pot}.`;
  if (sh) {
    const bets = s.strategy.map((p, k) => [p[s.names.indexOf("bet")], k]).filter(([p, k]) => p > 0.04 && !(after && k === jack));
    const bluffs = bets.filter(([, k]) => sh[k] < 0.5).map(([, k]) => k + 1);
    const value = bets.filter(([, k]) => sh[k] >= 0.5).map(([, k]) => k + 1);
    say += ` Bets for value with ${value.length ? value.join(", ") : "nothing"}; bluffs with ${bluffs.length ? bluffs.join(", ") : "nothing"}.`;
  }
  $("spot-say").textContent = say;
  $("cap-spot").textContent = after
    ? "Top: the strategy for each card, which is what the AI plays. Bottom: each action's expected chips for the whole hand. Bigger dots mark actions the card actually uses. Where a card uses two actions, their dots sit at the same height."
    : "Before the jack every card is still a guess, so the middle numbers are the strongest: they're close to wherever the jack lands. Top: strategy; bottom: each action's expected chips. Bigger dots mark actions the card actually uses.";
}

function fillSpots(list) {
  spotList = list;
  const sel = $("spot");
  const label = (s) => `${s.player === 0 ? "First" : "Second"} player, ${describeHistory(s.history)}`;
  const groups = [["Before the jack", list.filter((s) => s.round === 0)], ["After the jack", list.filter((s) => s.round === 1)]];
  sel.innerHTML = groups.map(([g, items]) => `<optgroup label="${g}">${items.map((s) => `<option value="${s.history}">${esc(label(s))}</option>`).join("")}</optgroup>`).join("");
  sel.value = "bc/";
}

/* training */
const trainLive = {};
function drawTrain(M) {
  const cv = $("c-train");
  const { ctx, width: w, height: h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const c = colors();
  const pad = { l: 56, r: 30, t: 28, b: 44 };
  const { X, Y } = frame(ctx, w, h, pad, [1, 10000], [1e-6, 3], {
    logx: true, logy: true, xticks: [1, 10, 100, 1000, 10000], yticks: [1e-6, 1e-4, 1e-2, 1],
    xfmt: (x) => x.toLocaleString("en-US"), yfmt: (y) => (y >= 1 ? "1" : `10${"⁻" + String(-Math.log10(y)).split("").map((d) => SUP[d]).join("")}`),
    xlabel: "iterations", ylabel: "exploitability, chips per hand",
  });
  const col = { cfr: c.steel, "cfr+": c.ai, dcfr: c.you };
  for (const [v, rows] of Object.entries(M.convergence)) {
    ctx.globalAlpha = 0.35;
    line(ctx, rows.map(([n, e]) => [X(n), Y(Math.max(e, 1e-6))]), col[v], 2);
    ctx.globalAlpha = 1;
  }
  for (const [v, rows] of Object.entries(trainLive)) {
    line(ctx, rows.map(([n, e]) => [X(n), Y(Math.max(e, 1e-6))]), col[v], 3);
    for (const [n, e] of rows) { ctx.fillStyle = col[v]; ctx.beginPath(); ctx.arc(X(n), Y(Math.max(e, 1e-6)), 3, 0, 7); ctx.fill(); }
  }
  ctx.font = FONT(12); ctx.textAlign = "left"; ctx.textBaseline = "middle";
  [["vanilla CFR", "cfr"], ["CFR+", "cfr+"], ["discounted CFR", "dcfr"]].forEach(([name, v], i) => {
    const y = h - pad.b - 60 + i * 18;
    ctx.fillStyle = col[v]; ctx.fillRect(pad.l + 10, y - 2, 18, 4);
    ctx.fillStyle = c.ink; ctx.fillText(name, pad.l + 34, y);
  });
  const conv = M.convergence;
  const last = (v) => conv[v][conv[v].length - 1][1];
  $("cap-train").textContent =
    `After 10,000 iterations vanilla CFR is still ${sci(last("cfr"))} chips per hand from an equilibrium, while CFR+ and discounted CFR reach ${sci(last("cfr+"))} and ${sci(last("dcfr"))}. The AI you play uses 30,000 iterations of discounted CFR: ${sci(M.final.exploitability)} chips per hand.`;
}

async function runTraining(variant, button) {
  const status = $("train-status");
  for (const b of document.querySelectorAll(".train-buttons button")) b.disabled = true;
  trainLive[variant] = [];
  let done = 0;
  const t0 = performance.now();
  const targets = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 1500, 2000];
  try {
    for (const target of targets) {
      const r = await call("train", { variant, iterations: target - done, restart: done === 0 });
      done = r.iterations;
      trainLive[variant].push([r.iterations, r.exploitability]);
      drawTrain(await metricsP);
      status.textContent = `${button.textContent.replace("Run ", "")}: ${done.toLocaleString("en-US")} iterations in ${((performance.now() - t0) / 1000).toFixed(1)} s, exploitability ${sci(r.exploitability)} chips per hand.`;
    }
  } finally {
    for (const b of document.querySelectorAll(".train-buttons button")) b.disabled = false;
  }
}

/* tables */
function fillTables(M) {
  const lp = M.lp;
  $("t-lp").innerHTML =
    `<thead><tr><th class="num">cards</th><th class="num">sequences</th><th class="num">LP (HiGHS)</th><th class="num">CFR</th><th class="num">my IPM</th></tr></thead><tbody>` +
    lp.map((r) => `<tr><td class="num">${r.cards}</td><td class="num">${r.sequences.toLocaleString("en-US")}</td><td class="num">${num(r.lp, 6)}</td><td class="num">${num(r.cfr, 6)}</td><td class="num">${r.own_ipm !== undefined ? num(r.own_ipm, 6) : "–"}</td></tr>`).join("") +
    "</tbody>";
  const k = M.kuhn;
  $("kuhn-say").textContent =
    `The same code solves Kuhn poker (three cards, one round), whose value is known exactly: −1/18 ≈ −0.055556 for the first player. The LP gives ${num(k.lp, 6)} and CFR+ ${num(k.cfr, 6)}. For the 13-card game the two methods agree to six decimals, within the remaining exploitability; the first player loses ${num(-M.final.value, 3)} chips per hand. My interior-point solver matches exactly on 4 and 5 cards, but stalls on the larger sequence-form LPs, which are badly degenerate.`;
  const names = { station: ["Calling station", "never folds, never bets"], maniac: ["Maniac", "bets and raises whenever allowed"], scared: ["Scared of raises", "the equilibrium, but folds to every raise"], honest: ["Never bluffs", "the equilibrium, but checks every bluff after the jack"] };
  $("t-habits").innerHTML =
    `<thead><tr><th>habit</th><th class="num">equilibrium AI wins</th><th class="num">best response wins</th></tr></thead><tbody>` +
    Object.entries(M.styles).map(([k, r]) => `<tr><td><b>${names[k][0]}</b>: ${names[k][1]}</td><td class="num">${signed(r.equilibrium)}</td><td class="num">${signed(r.best_response)}</td></tr>`).join("") +
    "</tbody>";
}

/* ================================================================ start */

async function start() {
  drawLane(null);
  renderActions();
  const M = await metricsP;
  fillTables(M);
  drawBluff(M);
  drawTrain(M);
  await runtime.ready;
  await call("warm", {});
  fillSpots(await call("spots", {}));
  drawSpot();
  for (const b of document.querySelectorAll("button")) b.disabled = false;
  $("spot").addEventListener("change", drawSpot);
  $("jack").addEventListener("input", debounce(drawSpot, 60));
  $("price").addEventListener("click", priceHabits);
  for (const b of document.querySelectorAll(".train-buttons button")) b.addEventListener("click", () => runTraining(b.dataset.variant, b));
  const redraw = debounce(() => { drawBluff(M); drawTrain(M); drawSpot(); renderTable(); }, 120);
  window.addEventListener("resize", redraw);
  onThemeChange(redraw);
  await deal();
}

start();
