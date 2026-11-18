import { PyRuntime, trackRuntime } from "../../shared/runtime.js";
import { debounce, onThemeChange } from "../../shared/ui.js";
import { drawOutlook, drawSeries, drawSpark, drawTide, formatAmplitude, formatHeight } from "./charts.js";
import { isBundled, loadRecent, loadStation } from "./stations.js";
import { formatters, isoDate, localMidnight, msToHours, todayIn, zoneFor } from "./time.js";

const MODULES = [
  "__init__.py",
  "astro.py",
  "extrema.py",
  "flood.py",
  "harmonic.py",
  "linalg.py",
  "surge.py",
  "timeutil.py",
  "weather.py",
];
const files = [
  ...MODULES.map((name) => ({ url: `../tides/${name}`, path: `tides/${name}` })),
  { url: "./bridge.py", path: "web/bridge.py" },
];

const $ = (id) => document.getElementById(id);
const status = $("runtime");
let onStatus = () => {};
const runtime = new PyRuntime({ files, entry: "web.bridge", onStatus: (text) => onStatus(text) });
onStatus = trackRuntime(runtime, status, "Python is running in this tab, with the tide code loaded.");

const DAYS_SHOWN = 3;
const OUTLOOK_HOURS = 72;
const COMPONENTS_SHOWN = 8;
const KNOT = 0.514444; // m/s
const RECENT_MAX_AGE_MS = 10 * 60 * 1000;
const CALM = { speed: 0, direction: 0, pressure: 1013.25 };

const state = {
  station: null,
  zone: "America/New_York",
  fmt: formatters("America/New_York"),
  units: "ft",
  date: null,
  fit: null,
  curve: null,
  nowCurve: null,
  hindcast: null,
  surge: null,
  outlook: null,
  recent: null,
  mode: "now",
  trainDays: 0,
  off: new Set(),
  week: 0,
};

const signed = (m, units) => {
  const text = formatHeight(m, units);
  return /^−?0(\.0+)? /.test(text) ? text.replace("−", "") : (m >= 0 ? "+" : "") + text;
};

/* ----- loading ----- */

function setLoad(text, error = false) {
  const el = $("load-status");
  el.textContent = text;
  el.dataset.state = error ? "error" : "";
}

function dms(value, pos, neg) {
  const a = Math.abs(Number(value));
  const d = Math.floor(a);
  const m = Math.round((a - d) * 60);
  return `${d}°${String(m).padStart(2, "0")}′ ${value >= 0 ? pos : neg}`;
}

async function selectStation(id) {
  setLoad(isBundled(id) ? "Loading…" : "Fetching from NOAA…");
  try {
    const bundle = await loadStation(id, (text) => setLoad(`${text}…`));
    setLoad("Fitting the constituents…");
    await runtime.ready;
    const fit = await runtime.call("load", { bundle });
    state.station = bundle.station;
    state.zone = zoneFor(bundle.station);
    state.fmt = formatters(state.zone);
    state.trainDays = fit.train_days;
    state.date = todayIn(state.zone);
    state.recent = null;
    $("date").value = state.date;
    $("station-name").textContent = bundle.station.name;
    const where = bundle.station.lat ? `, ${dms(bundle.station.lat, "N", "S")} ${dms(bundle.station.lng, "E", "W")}` : "";
    $("station-coords").textContent = `NOAA station ${bundle.station.id}${where}`;
    $("record-all").textContent = `${Math.round(fit.train_days / 365)} years`;
    document.querySelector('input[name="record"][value="all"]').checked = true;
    state.off.clear();
    await applyFit(fit);
    const missing = fit.missing > 0.005 ? ` ${(fit.missing * 100).toFixed(1)}% of hours were missing and skipped.` : "";
    setLoad(`Fitted ${fit.n_constituents} constituents to ${fit.n_obs.toLocaleString()} hourly readings.${missing}`);
  } catch (err) {
    setLoad(err.message, true);
  }
}

async function applyFit(fit) {
  state.fit = fit;
  renderFit();
  [state.hindcast, state.surge] = await Promise.all([
    runtime.call("hindcast", { stride: 1 }),
    runtime.call("surge_info", {}),
  ]);
  await refreshCurve();
  renderTest();
  renderScores();
  await refreshOutlook();
}

async function refreshCurve() {
  const start = localMidnight(state.date, state.zone);
  const now = msToHours(Date.now());
  [state.curve, state.nowCurve] = await Promise.all([
    runtime.call("curve", { start, hours: DAYS_SHOWN * 24, components: COMPONENTS_SHOWN }),
    runtime.call("curve", { start: now - 14, hours: 28, components: 0 }),
  ]);
  renderTides();
  renderComponents();
}

/* ----- the chart and tide table ----- */

function renderNowLine() {
  const c = state.nowCurve;
  const now = msToHours(Date.now());
  const next = c.extrema.find((e) => e.t > now);
  if (!next) {
    $("now-line").textContent = "";
    return;
  }
  const i = Math.round((now - c.start) / c.step);
  const here = c.height[Math.min(Math.max(i, 0), c.height.length - 1)];
  const { fmt, units } = state;
  const verb = next.type === "H" ? "Rising" : "Falling";
  const kind = next.type === "H" ? "High" : "Low";
  $("now-line").innerHTML =
    `${verb}, <span class="sounding">${formatHeight(here, units)}</span> now. ` +
    `${kind} tide at ${fmt.time(next.t)}, <span class="sounding">${formatHeight(next.h, units)}</span>.`;
}

function renderTides() {
  const { curve, fmt, units } = state;
  drawTide($("tide-chart"), curve, {
    units,
    fmt,
    zone: state.zone,
    now: msToHours(Date.now()),
    levels: state.surge?.flood_levels,
  });
  renderNowLine();

  const rows = [];
  let lastDay = "";
  for (const e of curve.extrema) {
    const day = fmt.day(e.t);
    const first = day !== lastDay;
    lastDay = day;
    rows.push(
      `<tr${first ? ' class="is-day-start"' : ""}><td>${first ? day : ""}</td>` +
        `<td>${fmt.time(e.t)}</td>` +
        `<td class="kind-${e.type}">${e.type === "H" ? "High" : "Low"}</td>` +
        `<td class="num height">${formatHeight(e.h, units)}</td></tr>`,
    );
  }
  $("tide-rows").innerHTML =
    rows.join("") || '<tr><td colspan="4" class="placeholder">No turning points in this window.</td></tr>';
  const minor = state.surge?.flood_levels?.minor;
  $("tides-note").textContent =
    `Heights above mean lower low water (MLLW). Times in ${fmt.zone(curve.start)}, the station's local time.` +
    (minor !== undefined ? ` The dashed line is minor flood stage, ${formatHeight(minor, units)}.` : "");
  const summary = curve.extrema.map((e) => `${e.type === "H" ? "high" : "low"} ${fmt.day(e.t)} ${fmt.time(e.t)}`);
  $("tide-chart").setAttribute("aria-label", `Predicted water level. ${summary.join(", ")}.`);
}

/* ----- will it flood? ----- */

const STAGE_TEXT = {
  none: "Below flood stage",
  near: "Near flood stage",
  minor: "Minor flooding",
  moderate: "Moderate flooding",
  major: "Major flooding",
  unknown: "No flood stages",
};
const STAGE_RANK = { unknown: -1, none: 0, near: 1, minor: 2, moderate: 3, major: 4 };

function compass(deg) {
  const names = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"];
  return names[Math.round(deg / 45) % 8];
}

function whatIfConditions() {
  const knots = Number($("wind-speed").value);
  const dir = Number($("wind-dir").value);
  const pressure = Number($("pressure").value);
  const running = Number($("anomaly").value) / 100;
  $("wind-speed-out").textContent = `${knots} knots`;
  $("wind-dir-out").textContent = `the ${compass(dir)} (${dir}°)`;
  $("pressure-out").textContent = `${pressure} hPa`;
  $("anomaly-out").textContent =
    running === 0 ? "on the tide" : `${signed(running, state.units)} ${running > 0 ? "above" : "below"} the tide`;
  const max = state.surge?.max_training_wind;
  const beyond = max && knots * KNOT > max;
  const note = $("whatif-note");
  note.classList.toggle("is-beyond", Boolean(beyond));
  note.textContent = beyond
    ? `Stronger than any hourly wind in the training record (${Math.round(max / KNOT)} knots). The model is extrapolating, and a hurricane's surge depends on its track, which this model can't see.`
    : "The wind starts now and holds. The sea keeps building for about three days, so later high tides rise more.";
  return { speed: knots * KNOT, direction: dir, pressure, anomaly: running };
}

async function getRecent() {
  const id = state.station.id;
  if (state.recent && state.recent.id === id && Date.now() - state.recent.at < RECENT_MAX_AGE_MS) return state.recent;
  try {
    const data = await loadRecent(id);
    state.recent = { id, at: Date.now(), ...data };
  } catch (err) {
    state.recent = { id, at: Date.now(), error: err.message };
  }
  return state.recent;
}

async function refreshOutlook() {
  if (!state.fit) return;
  const start = Math.floor(msToHours(Date.now()));
  let call;
  let note = "";
  if (state.mode === "whatif") {
    call = { start, hours: OUTLOOK_HOURS, ...whatIfConditions(), use_recent: false };
  } else {
    $("alert-head").textContent = "Reading the gauge…";
    const recent = await getRecent();
    if (recent.error) {
      call = { start, hours: OUTLOOK_HOURS, ...CALM, anomaly: 0, use_recent: false };
      note = `Live readings aren't available (${recent.error}) This shows the tide with calm weather.`;
    } else {
      const now = await runtime.call("nowcast", {
        hours: recent.level.hours,
        heights: recent.level.heights,
        wind: state.surge?.available ? recent.weather : null,
      });
      const weather = now.speed !== undefined;
      call = {
        start,
        hours: OUTLOOK_HOURS,
        speed: weather ? now.speed : 0,
        direction: weather ? now.direction : 0,
        pressure: weather ? now.pressure : CALM.pressure,
        anomaly: now.anomaly,
        use_recent: weather,
      };
      const { fmt, units } = state;
      note =
        `Gauge read ${formatHeight(now.latest.h, units)} at ${fmt.time(now.latest.t)}. ` +
        `Over the last day the sea ran ${signed(now.anomaly, units)} against the tide` +
        (weather
          ? `, after the wind and pressure are accounted for. Wind ${Math.round(now.speed / KNOT)} knots from the ` +
            `${compass(now.direction)}, pressure ${now.pressure.toFixed(0)} hPa, held steady from here.`
          : state.surge?.available
            ? ". The station's wind sensor isn't reporting, so no weather surge is added."
            : ". This station has no wind or pressure record, so no weather surge is added.");
    }
  }
  $("now-note").textContent = note;
  state.outlook = await runtime.call("outlook", call);
  renderOutlook();
}

function renderOutlook() {
  const o = state.outlook;
  if (!o) return;
  const { fmt, units } = state;
  drawOutlook($("outlook-chart"), o, { units, fmt, zone: state.zone });

  $("outlook-rows").innerHTML = o.highs
    .map(
      (h) =>
        `<tr><td>${fmt.weekday(h.t)} ${fmt.time(h.t)}</td>` +
        `<td class="num height">${formatHeight(h.tide, units)}</td>` +
        `<td class="num">${signed(h.anomaly, units)}</td>` +
        `<td class="num">${signed(h.surge, units)}</td>` +
        `<td class="num height">${formatHeight(h.height, units)}</td>` +
        `<td><span class="stage stage--${h.level}">${STAGE_TEXT[h.level]}</span></td></tr>`,
    )
    .join("");

  const alert = $("alert");
  if (!o.levels) {
    alert.dataset.level = "none";
    $("alert-head").textContent = "NOAA hasn't published flood stages for this station.";
    $("alert-body").textContent = "The outlook still shows the expected water level at each high tide.";
    return;
  }
  const worst = o.highs.reduce((a, b) => (STAGE_RANK[b.level] > STAGE_RANK[a.level] ? b : a), o.highs[0]);
  const top = o.highs.reduce((a, b) => (b.height > a.height ? b : a), o.highs[0]);
  const flooding = STAGE_RANK[worst.level] >= STAGE_RANK.minor;
  const shown = top;
  alert.dataset.level = worst.level;
  const when = `${fmt.weekday(shown.t)} ${fmt.time(shown.t)}`;
  // Name the first high tide that reaches the worst stage; the details describe the highest one.
  $("alert-head").textContent = flooding
    ? `${STAGE_TEXT[worst.level]} expected, starting with high tide ${fmt.weekday(worst.t)} ${fmt.time(worst.t)}.`
    : worst.level === "near"
      ? `No flooding expected, but high tide ${when} comes close.`
      : "No flooding expected in the next three days.";
  const gap = o.levels.minor - shown.height;
  $("alert-body").textContent =
    `Highest water ${formatHeight(shown.height, units)} at ${when}, ` +
    (gap > 0
      ? `${formatHeight(gap, units)} below minor flood stage (${formatHeight(o.levels.minor, units)}). `
      : `${formatHeight(-gap, units)} above minor flood stage (${formatHeight(o.levels.minor, units)}). `) +
    `Tide ${formatHeight(shown.tide, units)}, sea running ${signed(shown.anomaly, units)}, ` +
    `wind and pressure ${signed(shown.surge, units)}.`;
  $("outlook-chart").setAttribute(
    "aria-label",
    `Water level outlook for three days. ${$("alert-head").textContent} ${$("alert-body").textContent}`,
  );
}

const SCHEMES = [
  ["tide", "Tide alone"],
  ["weather", "Tide + wind and pressure"],
  ["anomaly", "Tide + the last day's anomaly"],
  ["anomaly_weather", "Tide + anomaly + wind and pressure"],
];

function renderScores() {
  const s = state.surge;
  const table = $("score-table");
  if (!s?.scores) {
    table.tBodies[0].innerHTML =
      '<tr><td colspan="4" class="placeholder">NOAA hasn\'t published flood stages for this station, so there is nothing to score.</td></tr>';
    $("physics").textContent = "";
    return;
  }
  const days = s.flood_days;
  const scale = Math.max(1, days);
  table.tBodies[0].innerHTML = SCHEMES.filter(([key]) => s.scores[key])
    .map(([key, label]) => {
      const r = s.scores[key];
      const bar = (n, cls) => `<span class="bar ${cls}" style="width:${(n / scale) * 90}px" aria-hidden="true"></span>`;
      return (
        `<tr${key === "anomaly_weather" ? ' class="is-best"' : ""}><th scope="row">${label}</th>` +
        `<td class="num">${bar(r.hits, "")}${r.hits} of ${days}</td>` +
        `<td class="num">${bar(r.misses, "bar--miss")}${r.misses}</td>` +
        `<td class="num">${bar(r.false_alarms, "bar--false")}${r.false_alarms}</td></tr>`
      );
    })
    .join("");
  const year = new Date(state.hindcast.start * 3_600_000).getUTCFullYear();
  $("physics").textContent = s.available
    ? `${days} days in ${year} reached minor flood stage. ` +
      `The fitted pressure response is ${s.inverse_barometer_cm_per_hpa.toFixed(2).replace("-", "−")} cm per hPa; ` +
      `a sea in hydrostatic balance would give −0.99, the inverse barometer. Wind and pressure explain ` +
      `${Math.round(s.test_explained * 100)}% of what the tide leaves unexplained in ${year} ` +
      `(${(s.test_rms_before * 100).toFixed(1)} to ${(s.test_rms_after * 100).toFixed(1)} cm RMS).`
    : `${days} days in ${year} reached minor flood stage. This station has no wind or pressure record, so only the tide and anomaly schemes are scored.`;
}

/* ----- constituents ----- */

function renderComponents() {
  const { curve, units } = state;
  const box = $("components");
  // A refit on a short record can change which constituents are largest, so key on the names.
  const key = `${state.station.id}:${curve.components.map((c) => c.name).join(",")}`;
  if (box.dataset.key !== key) {
    box.dataset.key = key;
    box.innerHTML = curve.components
      .map(
        (c, i) => `
        <div class="component" data-name="${c.name}">
          <input type="checkbox" id="c-${i}" checked />
          <label for="c-${i}"><span class="name">${c.name}</span>
            <span class="meta">${c.description.toLowerCase()}, every ${c.period_h < 48 ? `${c.period_h} h` : `${(c.period_h / 24).toFixed(1)} days`}</span>
            <span class="meta amp"></span></label>
          <canvas aria-hidden="true"></canvas>
        </div>`,
      )
      .join("");
    box.querySelectorAll("input").forEach((input) =>
      input.addEventListener("change", () => {
        const name = input.closest(".component").dataset.name;
        if (input.checked) state.off.delete(name);
        else state.off.add(name);
        drawComponents();
      }),
    );
  }
  curve.components.forEach((c) => {
    const el = box.querySelector(`[data-name="${c.name}"]`);
    if (el) el.querySelector(".amp").textContent = `amplitude ${formatAmplitude(c.amplitude, units)}`;
  });
  drawComponents();
}

function drawComponents() {
  const { curve, units, fmt } = state;
  const scale = Math.max(...curve.components.map((c) => c.amplitude)) * 1.15;
  const partial = curve.height.map((_, i) =>
    curve.components.reduce((sum, c) => (state.off.has(c.name) ? sum : sum + c.values[i]), curve.z0),
  );
  for (const c of curve.components) {
    const el = $("components").querySelector(`[data-name="${c.name}"]`);
    const on = !state.off.has(c.name);
    el.classList.toggle("is-off", !on);
    el.querySelector("input").checked = on;
    drawSpark(el.querySelector("canvas"), c.values, scale, on);
  }
  const x0 = curve.start;
  const x1 = curve.start + (curve.height.length - 1) * curve.step;
  drawSeries(
    $("sum-chart"),
    [
      { start: x0, step: curve.step, values: curve.height, color: "--ink-soft", width: 5, alpha: 0.35 },
      { start: x0, step: curve.step, values: partial, color: "--sea", width: 2 },
    ],
    { x0, x1, units, fmt, zone: state.zone },
  );
  const on = curve.components.length - [...state.off].filter((n) => curve.components.some((c) => c.name === n)).length;
  $("sum-chart").setAttribute(
    "aria-label",
    `Full prediction from all ${state.fit.n_constituents} constituents, and the sum of the ${on} checked ones.`,
  );
}

/* ----- fit ----- */

function stat(label, value, cls = "") {
  return `<div class="${cls}"><dt>${label}</dt><dd>${value}</dd></div>`;
}

const cm = (m) => (m === null || m === undefined ? "none" : `${(m * 100).toFixed(1)} cm`);

function renderFit() {
  const { fit, units } = state;
  $("fit-stats").innerHTML =
    stat("Hourly readings used", fit.n_obs.toLocaleString()) +
    stat("Constituents fitted", fit.n_constituents) +
    stat("Left unexplained by the fit (RMS)", cm(fit.fit_rms)) +
    stat("Error on the held-out year (RMS)", cm(fit.test.rms_vs_observed), "is-ours");

  $("dropped").innerHTML = fit.dropped.length
    ? `This record is too short to resolve ${fit.dropped.length} constituents. ` +
      fit.dropped
        .slice(0, 6)
        .map((d) =>
          d.clash === "Z0"
            ? `<strong>${d.name}</strong> needs ${d.days_needed} days to separate from the mean level`
            : `<strong>${d.name}</strong> needs ${d.days_needed} days to separate from <strong>${d.clash}</strong>`,
        )
        .join("; ") +
      (fit.dropped.length > 6 ? `; and ${fit.dropped.length - 6} more.` : ".")
    : "The record is long enough to separate every constituent in the model.";

  const angle = (a, b) => (((a - b + 180) % 360) + 360) % 360 - 180;
  $("fit-table").tBodies[0].innerHTML = fit.rows
    .filter((r) => (r.noaa_amplitude ?? r.amplitude) >= 0.003)
    .slice(0, 14)
    .map((r) => {
      const hasNoaa = r.noaa_amplitude !== null;
      const ampOff = hasNoaa && Math.abs(r.amplitude - r.noaa_amplitude) > Math.max(0.005, 0.15 * r.noaa_amplitude);
      const phaseOff = hasNoaa && Math.abs(angle(r.phase, r.noaa_phase)) > 10;
      const period = r.period_h < 48 ? `${r.period_h.toFixed(2)} h` : `${(r.period_h / 24).toFixed(1)} d`;
      return (
        `<tr><th scope="row">${r.name} <span class="desc">${r.description}</span></th>` +
        `<td class="num">${period}</td>` +
        `<td class="num${ampOff ? " off" : ""}">${formatAmplitude(r.amplitude, units)}</td>` +
        `<td class="num">${hasNoaa ? formatAmplitude(r.noaa_amplitude, units) : "none"}</td>` +
        `<td class="num${phaseOff ? " off" : ""}">${r.phase.toFixed(1)}°</td>` +
        `<td class="num">${hasNoaa ? `${r.noaa_phase.toFixed(1)}°` : "none"}</td></tr>`
      );
    })
    .join("");
}

/* ----- held-out year ----- */

function renderTest() {
  const h = state.hindcast;
  const { fmt, units } = state;
  const year = new Date(h.start * 3_600_000).getUTCFullYear();
  const noaaKnown = h.rms_noaa_vs_observed !== null;
  $("test-stats").innerHTML =
    stat(`This fit vs the gauge, ${year} (RMS)`, cm(h.rms_vs_observed), "is-ours") +
    (noaaKnown
      ? stat("NOAA's prediction vs the gauge (RMS)", cm(h.rms_noaa_vs_observed), "is-official") +
        stat("This fit vs NOAA, mean level removed", cm(h.rms_vs_noaa_shape))
      : "");
  const rise = state.fit.msl_epoch !== null ? state.fit.z0 - state.fit.msl_epoch : null;
  $("test-lede").textContent =
    `The model never saw ${year}. ` +
    (noaaKnown && rise !== null && rise > 0.03
      ? `NOAA predicts around a mean sea level set by its 1983–2001 datum epoch; this fit measures today's, ` +
        `which is ${formatHeight(rise, units)} higher. That offset, not the timing, is most of NOAA's error.`
      : "Compare its prediction with what the gauge measured, and with NOAA's official prediction.");

  const weeks = Math.floor(h.observed.length / (7 * 24));
  $("week").max = String(Math.max(0, weeks - 1));
  state.week = Math.min(state.week, weeks - 1);
  $("week").value = String(state.week);
  drawWeek();

  state.resid = h.observed.map((o, i) => (o === null || h.ours[i] === null ? null : o - h.ours[i]));
  drawResidual();

  $("surges").innerHTML = h.surges.length
    ? h.surges
        .map(
          (s) =>
            `<button type="button" class="surge" data-t="${s.time}">${fmt.date(s.time)} ` +
            `<span class="height">${s.peak > 0 ? "+" : "−"}${formatHeight(Math.abs(s.peak), units)}</span></button>`,
        )
        .join("")
    : '<p class="fine">No residual crossed 15 cm this year.</p>';
  $("surges")
    .querySelectorAll(".surge")
    .forEach((b) =>
      b.addEventListener("click", () => {
        const t = Number(b.dataset.t);
        state.week = Math.min(Number($("week").max), Math.max(0, Math.floor((t - h.start - 72) / (7 * 24))));
        $("week").value = String(state.week);
        drawWeek();
        drawResidual();
      }),
    );
}

function weekWindow() {
  // Weeks start at the station's local midnight, so the label names the first day shown.
  const first = localMidnight(isoDate(state.hindcast.start + 24, state.zone), state.zone);
  const x0 = localMidnight(isoDate(first + state.week * 7 * 24 + 12, state.zone), state.zone);
  return [x0, x0 + 7 * 24];
}

function drawWeek() {
  const h = state.hindcast;
  const [x0, x1] = weekWindow();
  $("week-label").textContent = state.fmt.date(x0);
  drawSeries(
    $("week-chart"),
    [
      { start: h.start, step: h.step, values: h.observed, color: "--ink-soft", width: 5, alpha: 0.4 },
      { start: h.start, step: h.step, values: h.ours, color: "--sea", width: 1.75 },
      { start: h.start, step: h.step, values: h.noaa, color: "--official", width: 1.5, dash: [5, 4] },
    ],
    { x0, x1, units: state.units, fmt: state.fmt, zone: state.zone },
  );
}

function drawResidual() {
  const h = state.hindcast;
  const [from, to] = weekWindow();
  const series = [{ start: h.start, step: h.step, values: state.resid, color: "--ink-soft", width: 1, alpha: 0.7 }];
  if (state.surge?.surge) {
    series.push({ start: h.start, step: h.step, values: state.surge.surge, color: "--sea", width: 1.25 });
  }
  drawSeries($("resid-chart"), series, {
    x0: h.start,
    x1: h.start + (h.observed.length - 1) * h.step,
    units: state.units,
    fmt: state.fmt,
    zone: state.zone,
    pad: 0.05,
    zeroLine: true,
    marks: [{ from, to }],
  });
}

/* ----- controls ----- */

function redrawAll() {
  if (!state.curve) return;
  renderTides();
  renderComponents();
  renderFit();
  renderTest();
  renderScores();
  renderOutlook();
}

$("station").addEventListener("change", (e) => {
  const other = e.target.value === "other";
  $("other-field").hidden = !other;
  if (other) $("other-id").focus();
  else selectStation(e.target.value);
});

function loadOther() {
  selectStation($("other-id").value.trim());
}
$("other-go").addEventListener("click", loadOther);
$("other-id").addEventListener("keydown", (e) => {
  if (e.key === "Enter") loadOther();
});

$("date").addEventListener("change", async (e) => {
  if (!e.target.value || !state.fit) return;
  state.date = e.target.value;
  await refreshCurve();
});

$("units").addEventListener("change", (e) => {
  state.units = e.target.value;
  if (state.mode === "whatif") whatIfConditions();
  redrawAll();
});

$("mode").addEventListener("change", (e) => {
  state.mode = e.target.value;
  $("whatif").hidden = state.mode !== "whatif";
  $("now-note").hidden = state.mode === "whatif";
  refreshOutlook();
});

const outlookSoon = debounce(refreshOutlook, 60);
$("whatif").addEventListener("input", () => {
  whatIfConditions();
  outlookSoon();
});

$("record").addEventListener("change", async (e) => {
  if (!state.fit) return;
  const days = e.target.value === "all" ? state.trainDays : Number(e.target.value);
  setLoad(`Refitting on the last ${e.target.parentElement.textContent.trim()}…`);
  const fit = await runtime.call("fit", { days });
  await applyFit(fit);
  setLoad(`Fitted ${fit.n_constituents} constituents to ${fit.n_obs.toLocaleString()} hourly readings.`);
});

$("week").addEventListener("input", (e) => {
  state.week = Number(e.target.value);
  drawWeek();
  drawResidual();
});

window.addEventListener("resize", debounce(redrawAll, 120));
onThemeChange(() => requestAnimationFrame(redrawAll));
// Fonts change text widths on the canvases; redraw once they arrive.
document.fonts?.ready.then(() => requestAnimationFrame(redrawAll));

selectStation($("station").value);
