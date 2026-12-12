import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { cssColor, debounce, fitCanvas, formatNumber, hexToRgb, onThemeChange, prefersReducedMotion } from "../../shared/ui.js";

const files = ["route/__init__.py", "route/osm.py", "route/graph.py", "route/search.py", "route/ch.py", "route/tsp.py",
  "route/flood.py", "route/trips.py", "route/places.py", "web/__init__.py", "web/bridge.py"].map((path) => ({ url: `../${path}`, path }));

const $ = (id) => document.getElementById(id);
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (t) => onStatus(t) });
onStatus = trackRuntime(runtime, $("runtime"), "Python is running in this tab. Every route on this page is searched in it.");

const reduced = prefersReducedMotion();
const metricsP = fetch("../results/metrics.json").then((r) => r.json());
const tidesP = fetch("../data/web/tides.json").then((r) => r.json());
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const minus = (s) => String(s).replace(/-/g, "−");
const fmt = (x, d = 3) => minus(formatNumber(x, d));
const int = (x) => Math.round(x).toLocaleString("en-US");
const pct = (x, d = 1) => `${minus((100 * x).toFixed(d))}%`;
const mins = (m) => (m < 1 ? `${Math.round(m * 60)} s` : `${m < 10 ? m.toFixed(1) : Math.round(m)} min`);
const dist = (m) => (m < 1000 ? `${Math.round(m)} m` : `${(m / 1000).toFixed(m < 10000 ? 2 : 1)} km`);
const tally = (el, rows) => {
  el.innerHTML = rows.map(([k, v, cls]) => `<div><dt>${k}</dt><dd${cls ? ` class="${cls}"` : ""}>${v}</dd></div>`).join("");
};
const LABEL = { dijkstra: "Dijkstra", astar: "A*", bidirectional: "Bidirectional", ch: "Hierarchy" };
const METHODS = ["dijkstra", "astar", "bidirectional", "ch"];
const NAVD88_ABOVE_MLLW = 0.538;
const MHHW = 0.551;

const theme = () => ({
  ink: cssColor("--ink"), soft: cssColor("--ink-soft"), faint: cssColor("--ink-faint"), rule: cssColor("--rule"),
  street: cssColor("--street"), green: cssColor("--green"), yellow: cssColor("--yellow"), red: cssColor("--red"),
  blue: cssColor("--blue"), water: cssColor("--water"), flood: cssColor("--flood"), landLo: cssColor("--land-lo"),
  landHi: cssColor("--land-hi"), sheet: cssColor("--sheet"), amber: cssColor("--amber"),
});
let T = theme();

// ------------------------------------------------------------------------------------------- network data

const nets = {};
async function network(profile) {
  if (!nets[profile]) {
    const url = `../data/web/${profile}.json`;
    nets[profile] = (async () => {
      const d = await (await fetch(url)).json();
      const g = d.graph;
      const geoms = g.geometry.map((flat) => {
        const pts = [];
        for (let i = 0; i < flat.length; i += 2) pts.push([flat[i] / 1e6, flat[i + 1] / 1e6]);
        return pts;
      });
      // One drawn line per undirected street segment; the states of both directions share it.
      const segOf = Int32Array.from(g.segment);
      const info = await runtime.call("load", { profile, url: new URL(url, location.href).href });
      return { profile, geoms, segOf, name: g.name.map((i) => g.names[i]), info };
    })();
  }
  return nets[profile];
}

// ------------------------------------------------------------------------------------------- map

const view = {
  net: null,
  closed: [],
  settled: [], // [state, forward?] in the order settled, up to `shown`
  shown: 0,
  paths: [],
  stopsLegs: false,
};

const map = L.map("map", { zoomControl: true, attributionControl: true, minZoom: 12, maxZoom: 18, zoomSnap: 0.25 });
map.fitBounds([[24.5426, -81.813], [24.5859, -81.7296]]); // Key West, so the map has a view before its data arrives
map.attributionControl.setPrefix(false);
map.createPane("roads").style.zIndex = 450; // above the terrain image, below the pins
map.attributionControl.addAttribution("Roads © OpenStreetMap contributors · Heights USGS 3DEP");

// The terrain, recoloured in the browser at each water level: the image stores every cell's spill level.
const TerrainLayer = L.ImageOverlay.extend({
  _initImage() {
    this._image = this.options.canvas;
    L.DomUtil.addClass(this._image, "leaflet-image-layer");
    if (this._zoomAnimated) L.DomUtil.addClass(this._image, "leaflet-zoom-animated");
    this._image.onselectstart = L.Util.falseFn;
    this._image.onmousemove = L.Util.falseFn;
  },
});

const terrain = { canvas: document.createElement("canvas"), spill: null, elev: null, image: null };
let terrainLayer = null;

async function loadTerrain(meta) {
  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = () => reject(new Error("terrain image failed to load"));
    img.src = "../data/web/terrain.png";
  });
  const { width: w, height: h } = img;
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, w, h).data;
  terrain.spill = new Int16Array(w * h);
  terrain.elev = new Float32Array(w * h);
  for (let i = 0, j = 0; i < w * h; i++, j += 4) {
    terrain.spill[i] = px[j] * 256 + px[j + 1] - 1000;
    terrain.elev[i] = px[j + 2] / 20 - 2;
  }
  terrain.canvas.width = w;
  terrain.canvas.height = h;
  terrain.image = terrain.canvas.getContext("2d").createImageData(w, h);
  terrainLayer = new TerrainLayer("", meta.bounds, { canvas: terrain.canvas, interactive: false }).addTo(map);
  map.setMaxBounds(L.latLngBounds(meta.bounds).pad(0.3));
}

function paintTerrain(mllw) {
  if (!terrain.image) return;
  const waterCm = Math.round((mllw - NAVD88_ABOVE_MLLW) * 100);
  const seaCm = Math.round((MHHW - NAVD88_ABOVE_MLLW) * 100);
  const sea = hexToRgb(T.water);
  const flood = hexToRgb(T.flood);
  const lo = hexToRgb(T.landLo);
  const hi = hexToRgb(T.landHi);
  const d = terrain.image.data;
  const { spill, elev } = terrain;
  for (let i = 0, j = 0; i < spill.length; i++, j += 4) {
    let c;
    if (spill[i] <= seaCm) c = sea;
    else if (spill[i] <= waterCm) c = flood;
    else {
      const t = Math.min(1, Math.max(0, elev[i] / 4));
      d[j] = lo[0] + (hi[0] - lo[0]) * t;
      d[j + 1] = lo[1] + (hi[1] - lo[1]) * t;
      d[j + 2] = lo[2] + (hi[2] - lo[2]) * t;
      d[j + 3] = 255;
      continue;
    }
    d[j] = c[0];
    d[j + 1] = c[1];
    d[j + 2] = c[2];
    d[j + 3] = 255;
  }
  terrain.canvas.getContext("2d").putImageData(terrain.image, 0, 0);
}

// Streets, the search and the route, drawn on one canvas over the map and redrawn whenever anything changes.
const RoadLayer = L.Layer.extend({
  onAdd(m) {
    this.canvas = L.DomUtil.create("canvas", "leaflet-zoom-hide road-canvas");
    this.canvas.style.pointerEvents = "none";
    m.getPane("roads").appendChild(this.canvas);
    m.on("moveend zoomend resize", this.reset, this);
    this.reset();
  },
  onRemove(m) {
    this.canvas.remove();
    m.off("moveend zoomend resize", this.reset, this);
  },
  reset() {
    const size = map.getSize();
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = size.x * ratio;
    this.canvas.height = size.y * ratio;
    this.canvas.style.width = `${size.x}px`;
    this.canvas.style.height = `${size.y}px`;
    L.DomUtil.setPosition(this.canvas, map.containerPointToLayerPoint([0, 0]));
    this.projected = null;
    draw();
  },
});
const roads = new RoadLayer();
roads.addTo(map);


function project() {
  const net = view.net;
  if (!net) return null;
  if (roads.projected && roads.projected.net === net && roads.projected.zoom === map.getZoom()) return roads.projected;
  const origin = map.containerPointToLayerPoint([0, 0]);
  const zoom = map.getZoom();
  const pts = net.geoms.map((line) => {
    const out = new Float32Array(line.length * 2);
    line.forEach(([la, lo], i) => {
      const p = map.latLngToLayerPoint([la, lo]);
      out[2 * i] = p.x;
      out[2 * i + 1] = p.y;
    });
    return out;
  });
  roads.projected = { net, zoom, pts, origin };
  return roads.projected;
}

function draw() {
  const P = project();
  const canvas = roads.canvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const ratio = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!P) return;
  const o = map.containerPointToLayerPoint([0, 0]);
  ctx.setTransform(ratio, 0, 0, ratio, -o.x * ratio, -o.y * ratio);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  const z = map.getZoom();
  const w = Math.max(0.6, (z - 12) * 0.45);
  const stroke = (segs, color, width) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (const k of segs) {
      const p = P.pts[k];
      if (!p) continue;
      ctx.moveTo(p[0], p[1]);
      for (let i = 2; i < p.length; i += 2) ctx.lineTo(p[i], p[i + 1]);
    }
    ctx.stroke();
  };
  stroke(P.pts.keys(), T.street, w);
  const seg = view.net.segOf;
  if (view.shown) {
    const fwd = [];
    const back = [];
    for (let i = 0; i < view.shown; i++) {
      const s = view.settled[i];
      if (s >= 0) fwd.push(seg[s]);
      else back.push(seg[-s - 1]);
    }
    stroke(fwd, T.yellow, w + 1.4);
    stroke(back, T.blue, w + 1.4);
  }
  if (view.closed.length) stroke(view.closed.map((s) => seg[s]), T.red, w + 1.8);
  for (const path of view.paths) {
    stroke(path.map((s) => seg[s]), T.sheet, w + 6);
    stroke(path.map((s) => seg[s]), T.green, w + 3.2);
  }
}

// ------------------------------------------------------------------------------------------- pins

const icon = (cls, text) => L.divIcon({ className: "", html: `<div class="pin-marker ${cls}">${text}</div>`, iconSize: [26, 26], iconAnchor: [13, 13] });
const state = {
  profile: "car",
  mode: "route",
  a: null,
  b: null,
  stops: [],
  shape: "loop",
  water: MHHW,
  route: null,
  places: {},
};
const pinA = L.marker([0, 0], { icon: icon("a", "A"), draggable: true, keyboard: true, title: "Start", autoPan: true });
const pinB = L.marker([0, 0], { icon: icon("b", "B"), draggable: true, keyboard: true, title: "Destination", autoPan: true });
let stopMarkers = [];

function placeOptions(select, chosen) {
  const names = Object.keys(state.places).sort();
  select.innerHTML = `<option value="">Point on the map</option>${names.map((n) => `<option${n === chosen ? " selected" : ""}>${n}</option>`).join("")}`;
}

function setEnd(which, latlng, name = "") {
  state[which] = [latlng.lat ?? latlng[0], latlng.lng ?? latlng[1]];
  (which === "a" ? pinA : pinB).setLatLng(state[which]);
  $(which === "a" ? "from" : "to").value = name;
}

// ------------------------------------------------------------------------------------------- route mode

let animation = 0;
let routeToken = 0;

function waterArg() {
  return state.water - NAVD88_ABOVE_MLLW;
}

async function solveRoute() {
  const profile = state.profile; // fixed for this search, even if the reader switches mid-flight
  if (!state.a || !state.b) return;
  const token = ++routeToken;
  const net = await network(profile);
  const res = await runtime.call("compare", { profile, a: state.a, b: state.b, water: waterArg() });
  if (token !== routeToken || state.mode === "stops") return;
  if (profile !== state.profile) return; // answered for a profile the reader has left
  view.net = net;
  state.route = res;
  pinA.setLatLng(res.snapped[0]);
  pinB.setLatLng(res.snapped[1]);
  showRoute(true);
}

function showRoute(animate) {
  const res = state.route;
  if (!res) return;
  const m = radio("method");
  const r = res.results[m];
  cancelAnimationFrame(animation);
  view.paths = r.found ? [r.path] : [];
  view.settled = r.order;
  const dij = res.results.dijkstra;
  const rows = [
    ["Travel time", r.found ? mins(r.minutes) : "no way through", r.found ? "green" : "red"],
    ["Distance", r.found ? dist(r.meters) : "—"],
    ["Segments settled", `${int(r.settled)} <small>of ${int(view.net.info.states)}</small>`],
    ["Search time", `${fmt(r.ms, 2)} ms`],
  ];
  tally($("route-tally"), rows);
  const max = Math.max(...METHODS.map((k) => res.results[k].settled), 1);
  $("race").querySelector("tbody").innerHTML = METHODS.map((k) => {
    const x = res.results[k];
    return `<tr class="${k === m ? "on" : ""} ${k === "ch" ? "ch-row" : ""}" data-method="${k}"><td>${LABEL[k]}</td>
      <td class="bar">${int(x.settled)}<span class="meter" style="width:${Math.max(2, (100 * x.settled) / max)}%"></span></td>
      <td>${fmt(x.ms, 2)} ms</td></tr>`;
  }).join("");
  const steps = res.directions;
  $("directions").innerHTML = dij.found
    ? steps.map((s) => `<li>${s.name} <span>${dist(s.meters)}, ${mins(s.seconds / 60)}</span></li>`).join("")
    : "<li>No route: every way between these points is under water.</li>";
  const name = (id) => $(id).value || "the pin";
  $("flood-trip").innerHTML = dij.found
    ? `${name("from")} to ${name("to")}: <strong>${mins(dij.minutes)}</strong> by ${state.profile === "walk" ? "foot" : state.profile}.`
    : `${name("from")} to ${name("to")}: <strong class="cut">cut off</strong>. Every way between them is under water.`;
  const note = r.note && r.note !== "dry" ? r.note : "";
  $("click-hint").textContent = note
    ? `Water is closing ${res.closed} road segments: ${note}.`
    : "Click the map to move B, or drag either pin. Shift-click moves A.";
  if (!animate || reduced) {
    view.shown = view.settled.length;
    draw();
    return;
  }
  const n = view.settled.length;
  const duration = Math.min(2600, 500 + n * 0.7);
  const start = performance.now();
  view.paths = [];
  const step = (now) => {
    const t = Math.min(1, (now - start) / duration);
    view.shown = Math.round(n * t);
    if (t >= 1 && r.found) view.paths = [r.path];
    draw();
    if (t < 1) animation = requestAnimationFrame(step);
  };
  animation = requestAnimationFrame(step);
}

// ------------------------------------------------------------------------------------------- stops mode

const SIGHTS = ["Mallory Square", "Southernmost Point", "Hemingway Home", "Fort Zachary Taylor", "Truman Little White House",
  "Key West Cemetery", "Higgs Beach", "Smathers Beach", "Fort East Martello", "Botanical Garden", "Key West Bight Ferry Terminal",
  "Dog Beach"];

function drawStopMarkers(order) {
  stopMarkers.forEach((mk) => mk.remove());
  const rank = order ? Object.fromEntries(order.map((i, k) => [i, k + 1])) : null;
  stopMarkers = state.stops.map((s, i) => {
    const mk = L.marker(s.at, { icon: icon(`stop${i === 0 ? " first" : ""}`, rank ? rank[i] : i + 1), draggable: true, title: s.name || `Stop ${i + 1}` });
    mk.on("dragend", () => {
      state.stops[i] = { at: [mk.getLatLng().lat, mk.getLatLng().lng], name: "" };
      solveTrip();
    });
    mk.on("contextmenu", () => {
      state.stops.splice(i, 1);
      solveTrip();
    });
    return mk.addTo(map);
  });
}

let tripToken = 0;
async function solveTrip() {
  const profile = state.profile; // fixed for this search, even if the reader switches mid-flight
  view.settled = [];
  view.shown = 0;
  drawStopMarkers(null);
  if (state.stops.length < 2) {
    view.paths = [];
    draw();
    tally($("stops-tally"), [["Stops", String(state.stops.length)], ["Trip", "add at least two stops"]]);
    $("stop-list").innerHTML = state.stops.map((s) => `<li>${s.name || "Point on the map"}</li>`).join("");
    return;
  }
  const token = ++tripToken;
  const net = await network(profile);
  const res = await runtime.call("trip", { profile, stops: state.stops.map((s) => s.at), mode: state.shape, water: waterArg() });
  if (token !== tripToken || state.mode !== "stops") return;
  if (profile !== state.profile) return; // answered for a profile the reader has left
  view.net = net;
  if (!res.ok) {
    view.paths = [];
    draw();
    tally($("stops-tally"), [["Trip", "impossible", "red"], ["Cut off", res.unreachable.map((i) => i + 1).join(", ")]]);
    $("stop-list").innerHTML = res.unreachable.map((i) => `<li>${state.stops[i].name || `Stop ${i + 1}`} is cut off by water.</li>`).join("");
    return;
  }
  state.stops.forEach((s, i) => (s.at = res.snapped[i]));
  drawStopMarkers(res.order);
  view.paths = res.legs;
  draw();
  tally($("stops-tally"), [
    ["Total time", mins(res.minutes), "green"],
    ["Distance", dist(res.meters)],
    ["Nearest-neighbour order", `+${pct(res.nearest_cost / res.cost - 1)}`],
    ["After 2-opt and Or-opt", `+${pct(res.heuristic_cost / res.cost - 1)}`],
    ["Solved by", res.method],
    ["Time", `${fmt(res.ms, 2)} ms`],
  ]);
  $("stop-list").innerHTML = res.order.map((i) => `<li>${state.stops[i].name || "Point on the map"}</li>`).join("");
}

// ------------------------------------------------------------------------------------------- flood mode

let floodToken = 0;
async function solveFlood() {
  const profile = state.profile; // fixed for this search, even if the reader switches mid-flight
  const token = ++floodToken;
  const net = await network(profile);
  const res = await runtime.call("flood", { profile, water: waterArg() });
  if (token !== floodToken) return;
  if (profile !== state.profile) return; // answered for a profile the reader has left
  view.net = net;
  view.closed = res.closed;
  draw();
  tally($("flood-tally"), [
    ["Road length closed", pct(res.share), res.share > 0 ? "red" : ""],
    ["Segments closed", int(res.closed.length)],
    ["Above NAVD88", `${fmt(waterArg(), 3)} m`],
    ["Above mean higher high water", `${minus((state.water - MHHW).toFixed(2))} m`],
  ]);
}

function setWater(mllw, solve = true) {
  state.water = mllw;
  $("water").value = mllw;
  $("water-out").textContent = `${mllw.toFixed(2)} m`;
  document.querySelectorAll(".events button").forEach((b) => b.classList.toggle("on", Math.abs(+b.dataset.level - mllw) < 0.006));
  paintTerrain(mllw);
  floodChart.mark(mllw);
  if (solve) refreshWater();
}

const refreshWater = debounce(() => {
  solveFlood();
  if (state.mode !== "stops") solveRoute();
  if (state.mode === "stops") solveTrip();
}, 120);

// ------------------------------------------------------------------------------------------- modes

function setMode(mode) {
  state.mode = mode;
  for (const [m, tab] of [["route", "tab-route"], ["stops", "tab-stops"], ["flood", "tab-flood"]]) {
    const on = m === mode;
    $(tab).setAttribute("aria-selected", on);
    $(tab).tabIndex = on ? 0 : -1;
    $(`pane-${m}`).hidden = !on;
  }
  cancelAnimationFrame(animation);
  view.paths = [];
  view.settled = [];
  view.shown = 0;
  if (mode === "route") {
    pinA.addTo(map);
    pinB.addTo(map);
    stopMarkers.forEach((mk) => mk.remove());
    solveRoute();
  } else {
    pinA.remove();
    pinB.remove();
  }
  if (mode === "stops") solveTrip();
  if (mode === "flood") {
    stopMarkers.forEach((mk) => mk.remove());
    pinA.addTo(map);
    pinB.addTo(map);
    solveRoute();
  }
  draw();
}

const tabs = ["route", "stops", "flood"];
tabs.forEach((m, i) => {
  const tab = $(`tab-${m}`);
  tab.addEventListener("click", () => setMode(m));
  tab.addEventListener("keydown", (e) => {
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!d) return;
    const next = tabs[(i + d + tabs.length) % tabs.length];
    setMode(next);
    $(`tab-${next}`).focus();
  });
});

map.on("click", (e) => {
  if (state.mode === "stops") {
    if (state.stops.length >= 20) return;
    state.stops.push({ at: [e.latlng.lat, e.latlng.lng], name: "" });
    solveTrip();
  } else {
    setEnd(e.originalEvent.shiftKey ? "a" : "b", e.latlng);
    solveRoute();
  }
});
pinA.on("dragend", () => {
  setEnd("a", pinA.getLatLng());
  solveRoute();
});
pinB.on("dragend", () => {
  setEnd("b", pinB.getLatLng());
  solveRoute();
});
for (const [id, which] of [["from", "a"], ["to", "b"]]) {
  $(id).addEventListener("change", (e) => {
    const name = e.target.value;
    if (!name) return;
    setEnd(which, state.places[name], name);
    solveRoute();
  });
}
document.querySelectorAll('input[name="method"]').forEach((el) => el.addEventListener("change", () => showRoute(true)));
$("race").addEventListener("click", (e) => {
  const row = e.target.closest("tr[data-method]");
  if (!row) return;
  document.querySelector(`input[name="method"][value="${row.dataset.method}"]`).checked = true;
  showRoute(true);
});
$("replay").addEventListener("click", () => showRoute(true));
$("swap").addEventListener("click", () => {
  const [a, b] = [state.a, state.b];
  const [fa, fb] = [$("from").value, $("to").value];
  setEnd("a", b, fb);
  setEnd("b", a, fa);
  solveRoute();
});
document.querySelectorAll('input[name="profile"]').forEach((el) =>
  el.addEventListener("change", async () => {
    state.profile = radio("profile");
    $("runtime").textContent = `Loading the ${state.profile === "walk" ? "walking" : state.profile === "bike" ? "cycling" : "driving"} network…`;
    const net = await network(state.profile);
    // State ids belong to one profile's graph, so nothing drawn for the old profile can be kept.
    Object.assign(view, { net, closed: [], paths: [], settled: [], shown: 0 });
    $("runtime").textContent = readyLine(net.info);
    refreshWater();
    draw();
  }),
);
document.querySelectorAll('input[name="shape"]').forEach((el) =>
  el.addEventListener("change", () => {
    state.shape = radio("shape");
    solveTrip();
  }),
);
$("tour").addEventListener("click", () => {
  state.stops = SIGHTS.map((name) => ({ at: state.places[name], name }));
  solveTrip();
});
$("clear-stops").addEventListener("click", () => {
  state.stops = [];
  solveTrip();
});
$("water").addEventListener("input", (e) => setWater(+e.target.value));

const readyLine = (info) =>
  `Python is running in this tab: ${int(info.states)} directed road segments, ${int(info.turns)} turns and ${int(info.shortcuts)} hierarchy shortcuts, loaded in ${Math.round(info.ms)} ms.`;

// ------------------------------------------------------------------------------------------- charts

function lineChart(canvas, { xs, series, xLabel, yLabel, yMax = 100, marks = [], cursor = null, xTicks, legendAt = 0 }) {
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const pad = { l: 44, r: 12, t: marks.length ? 44 : 22, b: 38 };
  const x0 = Math.min(...xs);
  const x1 = Math.max(...xs);
  const X = (x) => pad.l + ((x - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const Y = (y) => height - pad.b - (y / yMax) * (height - pad.t - pad.b);
  ctx.font = "500 11px system-ui, sans-serif";
  ctx.strokeStyle = T.rule;
  ctx.fillStyle = T.soft;
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const y = (yMax * k) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, Y(y));
    ctx.lineTo(width - pad.r, Y(y));
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.fillText(`${Number(y.toFixed(1))}%`, pad.l - 6, Y(y) + 4);
  }
  ctx.textAlign = "center";
  for (const x of xTicks) ctx.fillText(minus(String(x)), X(x), height - pad.b + 15);
  ctx.fillText(xLabel, (pad.l + width - pad.r) / 2, height - 6);
  marks.forEach(({ x, label }, k) => {
    // Labels sit above the plot on two staggered rows, so neighbours don't collide on a narrow screen.
    const row = k % 2 ? 0 : 1;
    ctx.strokeStyle = T.faint;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(X(x), pad.t - 14 + row * 14 - 10);
    ctx.lineTo(X(x), height - pad.b);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.textAlign = X(x) > width - 60 ? "right" : X(x) < pad.l + 40 ? "left" : "center";
    ctx.fillStyle = T.soft;
    ctx.fillText(label, X(x), 12 + row * 14);
  });
  if (cursor !== null) {
    ctx.strokeStyle = T.flood;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(X(cursor), pad.t);
    ctx.lineTo(X(cursor), height - pad.b);
    ctx.stroke();
  }
  for (const { ys, color, label } of series) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    let started = false;
    ys.forEach((y, i) => {
      if (y === null) return;
      if (started) ctx.lineTo(X(xs[i]), Y(Math.min(y, yMax)));
      else ctx.moveTo(X(xs[i]), Y(Math.min(y, yMax)));
      started = true;
    });
    ctx.stroke();
  }
  ctx.textAlign = "left";
  const ly = pad.t + 4 + legendAt * (height - pad.t - pad.b - 16 * series.length);
  series.forEach(({ color, label }, k) => {
    ctx.fillStyle = color;
    ctx.fillRect(pad.l + 8, ly + k * 16, 12, 3);
    ctx.fillStyle = T.ink;
    ctx.fillText(label, pad.l + 26, ly + 5 + k * 16);
  });
  ctx.save();
  ctx.translate(12, (pad.t + height - pad.b) / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.fillStyle = T.soft;
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
}

const floodChart = {
  curve: null,
  level: MHHW,
  mark(level) {
    this.level = level;
    this.draw();
  },
  draw() {
    if (!this.curve) return;
    const c = this.curve.filter((r) => r.mllw >= 0.4 && r.mllw <= 1.7);
    lineChart($("flood-chart"), {
      xs: c.map((r) => r.mllw),
      xTicks: [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
      series: [
        { ys: c.map((r) => 100 * r.closed_length), color: T.flood, label: "road length closed" },
        { ys: c.map((r) => 100 * r.connected), color: T.green, label: "random trips still possible" },
        { ys: c.map((r) => 100 * r.hospital_reachable), color: T.red, label: "landmarks that can reach the hospital" },
      ],
      marks: this.events,
      cursor: this.level,
      legendAt: 0.45,
      xLabel: "water at the Key West gauge (m above mean lower low water)",
      yLabel: "share",
    });
  },
};

function gapChart(tsp) {
  const ns = Object.keys(tsp).map(Number).sort((a, b) => a - b);
  const top = Math.max(...ns.map((n) => 100 * tsp[n].nearest.mean));
  lineChart($("gap-chart"), {
    xs: ns,
    xTicks: ns.filter((n) => n % 2 === 0 || n === 15),
    yMax: Math.ceil(top / 2) * 2,
    series: [
      { ys: ns.map((n) => 100 * tsp[n].nearest.mean), color: T.faint, label: "nearest neighbour" },
      { ys: ns.map((n) => 100 * tsp[n].two_opt.mean), color: T.blue, label: "then 2-opt" },
      { ys: ns.map((n) => 100 * tsp[n].local.mean), color: T.green, label: "then 2-opt and Or-opt" },
    ],
    xLabel: "stops on the trip",
    yLabel: "extra time over the optimum",
  });
}

// ------------------------------------------------------------------------------------------- static results

function benchTables(m) {
  const kw = m.bench_keywest;
  const mi = m.bench_miami;
  $("bench").innerHTML = `<caption>Average over random trips</caption>
    <thead><tr><th scope="col">Algorithm</th><th scope="col">Key West settled</th><th scope="col">ms</th>
    <th scope="col">Miami settled</th><th scope="col">ms</th></tr></thead><tbody>${METHODS.map(
      (k) => `<tr><th scope="row">${k === "ch" ? "Contraction hierarchy" : LABEL[k]}</th><td>${int(kw[k].settled.mean)}</td>
      <td>${kw[k].ms.mean.toFixed(2)}</td><td>${int(mi[k].settled.mean)}</td><td>${mi[k].ms.mean.toFixed(1)}</td></tr>`,
    ).join("")}</tbody>`;
  $("bench-note").textContent =
    `${int(kw.queries)} trips across Key West (${int(m.keywest_car.states)} road segments) and ${int(mi.queries)} across Miami ` +
    `(${int(m.miami_car.states)}). All four returned the same travel time on every trip. In Miami the hierarchy settles ` +
    `${Math.round(mi.ch.settled_speedup)} times fewer segments than Dijkstra; it runs ${Math.round(mi.ch.time_speedup)} times ` +
    `faster, the rest being Python's overhead per step. Building it took ${Math.round(m.miami_car.ch_seconds)} s and added ` +
    `${int(m.miami_car.shortcuts)} shortcuts.`;
  const w = m.weighted_astar;
  $("weighted").innerHTML = `<caption>A* with an inflated guess, 300 Key West trips</caption>
    <thead><tr><th scope="col">Guess × </th><th scope="col">Settled</th><th scope="col">Trips made slower</th><th scope="col">Worst</th></tr></thead>
    <tbody>${Object.entries(w).map(([s, r]) => `<tr><th scope="row">${s}</th><td>${int(r.settled)}</td><td>${pct(r.suboptimal, 0)}</td><td>+${pct(r.max_gap)}</td></tr>`).join("")}</tbody>`;

  const kc = m.keywest_car;
  const mc = m.miami_car;
  $("turn-facts").innerHTML = [
    ["Key West intersections", int(kc.intersections)],
    ["Directed segments, the vertices", int(kc.states)],
    ["Allowed turns, the edges", int(kc.turns)],
    ["Turns banned in Key West", int(kc.restricted_turns)],
    ["Turns banned in Miami", int(mc.restricted_turns)],
    ["Multi-junction bans in Miami", int(mc.banned_sequences)],
  ].map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("");

  const t15 = m.tsp[15];
  $("gap-caption").textContent =
    `Random trips between Key West intersections, compared with the exact Held–Karp order. At 15 stops Held–Karp takes ` +
    `${fmt(t15.ms.exact, 2)} ms; 2-opt with Or-opt is ${pct(t15.local.mean, 2)} slower on average and finds the optimum ` +
    `in ${pct(t15.local.optimal, 0)} of trips.`;

  const ev = m.events;
  const major = ev["NWS major flooding"];
  const wilma = ev["Hurricane Wilma, 24 Oct 2005 (record)"];
  $("flood-caption").textContent =
    `150 random car trips and the routes from 19 landmarks to the hospital, re-solved at every 2 cm of water. At the ` +
    `Weather Service's major-flood level ${pct(major.closed_length)} of road length is closed and ${pct(major.connected, 0)} of ` +
    `trips can still be made. At Wilma's record ${wilma.mllw.toFixed(2)} m, ${pct(wilma.closed_length, 0)} is closed and ` +
    `${pct(wilma.connected, 0)} of trips are possible. The cliff near 1.3 m is the sea reaching the low ground by the airport and ` +
    `the salt ponds, which cuts the roads between the east of the island and Old Town.`;
}

function eventButtons(events) {
  const short = {
    "Mean higher high water": "Ordinary high tide",
    "NWS minor flooding": "Minor flood",
    "NWS moderate flooding": "Moderate flood",
    "NWS major flooding": "Major flood",
    "Hurricane Wilma, 24 Oct 2005 (record)": "Wilma, 2005",
  };
  $("events").innerHTML = Object.entries(events)
    .map(([name, h]) => `<button type="button" data-level="${h}" title="${name}: ${h.toFixed(2)} m">${short[name]}</button>`)
    .join("");
  $("events").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-level]");
    if (b) setWater(+b.dataset.level);
  });
  floodChart.events = Object.entries(events).map(([name, h]) => ({ x: h, label: { "Ordinary high tide": "High tide", "Minor flood": "Minor", "Moderate flood": "Moderate", "Major flood": "Major" }[short[name]] ?? short[name] }));
}

function tideList(highs) {
  const top = [...highs].sort((a, b) => b.mllw - a.mllw).slice(0, 8);
  const date = (d) => new Date(`${d}T12:00:00Z`).toLocaleDateString("en-US", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
  $("highs").innerHTML = top
    .map((h) => `<li><button type="button" data-level="${h.mllw}"><span>${date(h.date)}, ${h.time} EST</span><span>${h.mllw.toFixed(2)} m</span></button></li>`)
    .join("");
  $("highs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-level]");
    if (b) setWater(+b.dataset.level);
  });
}

// ------------------------------------------------------------------------------------------- start

(async () => {
  const [metrics, tides] = await Promise.all([metricsP, tidesP]);
  state.places = Object.fromEntries(Object.entries(tides.places).map(([k, v]) => [k, v]));
  placeOptions($("from"), tides.default_trip[0]);
  placeOptions($("to"), tides.default_trip[1]);
  benchTables(metrics);
  eventButtons(tides.events);
  tideList(tides.highs);
  floodChart.curve = metrics.flood_curve;
  gapChart(metrics.tsp);
  // The terrain and the road network load side by side; neither waits for the other.
  loadTerrain(metrics.terrain).then(() => paintTerrain(state.water));
  setWater(state.water, false); // keep a level the reader chose while the page was loading
  setEnd("a", state.places[tides.default_trip[0]], tides.default_trip[0]);
  setEnd("b", state.places[tides.default_trip[1]], tides.default_trip[1]);
  try {
    view.net = await network(state.profile);
    $("runtime").textContent = readyLine(view.net.info);
    setMode(state.mode); // the reader may have switched tabs while Python was starting
    if (state.water !== MHHW) solveFlood();
  } catch (err) {
    $("runtime").dataset.state = "failed";
    $("runtime").textContent = `Python didn't start: ${err.message}`;
  }
})();

const redraw = () => {
  T = theme();
  paintTerrain(state.water);
  draw();
  floodChart.draw();
  metricsP.then((m) => gapChart(m.tsp));
};
onThemeChange(redraw);
new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
new ResizeObserver(debounce(() => {
  floodChart.draw();
  metricsP.then((m) => gapChart(m.tsp));
}, 150)).observe($("gap-chart"));
