/* Station data in the bundle format bridge.load() expects.
 * Key West ships with the page (built by scripts/analyze.py). Any other station is
 * fetched live from NOAA CO-OPS, which allows cross-origin requests. Every request
 * pins UTC, MLLW and metric units so nothing depends on NOAA's defaults. */

const DATA_API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter";
const META_API = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations";
const BUNDLED = new Set(["8724580"]);

async function getJson(url) {
  let response;
  try {
    response = await fetch(url);
  } catch {
    // NOAA's 404 pages carry no CORS header, so a wrong ID looks like a network failure.
    throw new Error("NOAA didn't answer. Check the station ID and your connection, then try again.");
  }
  if (!response.ok) throw new Error(`NOAA answered ${response.status}.`);
  const payload = await response.json();
  if (payload.error) throw new Error(payload.error.message ?? "NOAA returned an error.");
  return payload;
}

function dataUrl(station, product, year, extra = {}) {
  const query = new URLSearchParams({
    product,
    application: "math_projects_tides",
    station,
    begin_date: `${year}0101`,
    end_date: `${year}1231`,
    datum: "MLLW",
    time_zone: "gmt",
    units: "metric",
    format: "json",
    ...extra,
  });
  return `${DATA_API}?${query}`;
}

/** NOAA rows on a complete hourly grid for one year, scaled to integers, null where missing. */
function toGrid(rows, year, field = "v", scale = 1000) {
  const start = Date.UTC(year, 0, 1);
  const n = (Date.UTC(year + 1, 0, 1) - start) / 3_600_000;
  const out = new Array(n).fill(null);
  for (const row of rows) {
    const v = row[field];
    if (v === "" || v === undefined || v === null) continue;
    const i = Math.round((Date.parse(`${row.t.replace(" ", "T")}:00Z`) - start) / 3_600_000);
    if (i >= 0 && i < n) out[i] = Math.round(Number(v) * scale);
  }
  return out;
}

/** One year of hourly wind and pressure in the bundle's integer units. Stations without a weather sensor give nulls. */
async function weatherYear(id, year) {
  const [wind, pressure] = await Promise.all([
    getJson(dataUrl(id, "wind", year, { interval: "h" })).catch(() => ({ data: [] })),
    getJson(dataUrl(id, "air_pressure", year, { interval: "h" })).catch(() => ({ data: [] })),
  ]);
  return {
    wind_dms: toGrid(wind.data ?? [], year, "s", 10),
    wind_dir: toGrid(wind.data ?? [], year, "d", 1),
    pressure_dhpa: toGrid(pressure.data ?? [], year, "v", 10),
  };
}

function recentUrl(id, product, hours, extra = {}) {
  const query = new URLSearchParams({
    product,
    application: "math_projects_tides",
    station: id,
    range: String(hours),
    datum: "MLLW",
    time_zone: "gmt",
    units: "metric",
    format: "json",
    ...extra,
  });
  return `${DATA_API}?${query}`;
}

const toHours = (stamp) => Date.parse(`${stamp.replace(" ", "T")}:00Z`) / 3_600_000;

/**
 * The gauge's last three days: six-minute water levels, and hourly wind and pressure when the
 * station has the sensors. Returns null for weather it can't get; throws if the water level is missing.
 */
export async function loadRecent(id, hours = 72) {
  const [water, wind, pressure] = await Promise.all([
    getJson(recentUrl(id, "water_level", hours)),
    getJson(recentUrl(id, "wind", hours, { interval: "h" })).catch(() => null),
    getJson(recentUrl(id, "air_pressure", hours, { interval: "h" })).catch(() => null),
  ]);
  const rows = (water.data ?? []).filter((r) => r.v !== "");
  if (rows.length < 20) throw new Error("The gauge hasn't reported recently.");
  const level = { hours: rows.map((r) => toHours(r.t)), heights: rows.map((r) => Number(r.v)) };

  let weather = null;
  if (wind?.data?.length && pressure?.data?.length) {
    const end = Math.floor(toHours(wind.data[wind.data.length - 1].t));
    const start = end - hours + 1;
    const grid = () => new Array(hours).fill(null);
    weather = { hours: grid().map((_, i) => start + i), speed: grid(), direction: grid(), pressure: grid() };
    const put = (key, t, v) => {
      const i = Math.round(toHours(t)) - start;
      if (i >= 0 && i < hours && v !== "" && v !== undefined) weather[key][i] = Number(v);
    };
    for (const r of wind.data) {
      put("speed", r.t, r.s);
      put("direction", r.t, r.d);
    }
    for (const r of pressure.data) put("pressure", r.t, r.v);
    if (weather.speed.filter((v) => v !== null).length < 12) weather = null;
  }
  return { level, weather };
}

export function isBundled(id) {
  return BUNDLED.has(id);
}

export async function loadStation(id, onProgress = () => {}) {
  if (BUNDLED.has(id)) {
    onProgress("Loading the bundled record");
    const response = await fetch(`./data/${id}.json`);
    if (!response.ok) throw new Error("The bundled data file is missing. Run scripts/analyze.py.");
    return response.json();
  }

  if (!/^\d{7}$/.test(id)) throw new Error("NOAA station IDs are seven digits, like 8443970.");
  onProgress("Looking up the station");
  const meta = (await getJson(`${META_API}/${id}.json?expand=details`)).stations?.[0];
  if (!meta) throw new Error(`NOAA has no station ${id}.`);

  // Three complete years to fit, the year after that to test.
  const last = new Date().getUTCFullYear() - 1;
  const trainYears = [last - 3, last - 2, last - 1];
  const train = [];
  for (const [i, year] of trainYears.entries()) {
    onProgress(`Downloading ${year} water levels (${i + 1} of 4)`);
    const rows = (await getJson(dataUrl(id, "hourly_height", year))).data ?? [];
    train.push(...toGrid(rows, year));
  }
  onProgress(`Downloading ${last} water levels (4 of 4)`);
  const testRows = (await getJson(dataUrl(id, "hourly_height", last))).data ?? [];
  onProgress("Downloading wind, pressure and NOAA's predictions");
  const allYears = [...trainYears, last];
  const [weather, flood] = await Promise.all([
    Promise.all(allYears.map((year) => weatherYear(id, year))),
    getJson(`${META_API}/${id}/floodlevels.json?units=metric`).catch(() => ({})),
  ]);
  const trainWeather = Object.fromEntries(
    ["wind_dms", "wind_dir", "pressure_dhpa"].map((k) => [k, weather.slice(0, 3).flatMap((w) => w[k])]),
  );
  const [predictions, harcon, datums] = await Promise.all([
    getJson(dataUrl(id, "predictions", last, { interval: "h" })).catch(() => ({ predictions: [] })),
    getJson(`${META_API}/${id}/harcon.json?units=metric`).catch(() => ({ HarmonicConstituents: [] })),
    getJson(`${META_API}/${id}/datums.json?units=metric`).catch(() => ({ datums: [] })),
  ]);

  if (train.filter((v) => v !== null).length < 24 * 60) {
    throw new Error(`Station ${id} has too few hourly water levels from ${trainYears[0]} to ${trainYears[2]} to fit.`);
  }

  return {
    station: {
      id: meta.id,
      name: meta.name,
      state: meta.state ?? "",
      lat: meta.lat,
      lng: meta.lng,
      utc_offset: meta.timezonecorr,
      observes_dst: meta.observedst,
    },
    datums: Object.fromEntries((datums.datums ?? []).map((d) => [d.name, d.value])),
    harcon: Object.fromEntries(
      (harcon.HarmonicConstituents ?? []).map((c) => [c.name, [c.amplitude, c.phase_GMT]]),
    ),
    flood: { nws_minor: flood.nws_minor ?? null, nws_moderate: flood.nws_moderate ?? null, nws_major: flood.nws_major ?? null },
    train: { start: `${trainYears[0]}-01-01 00:00`, mm: train, ...trainWeather },
    test: {
      start: `${last}-01-01 00:00`,
      mm: toGrid(testRows, last),
      noaa_mm: toGrid(predictions.predictions ?? [], last),
      ...weather[3],
    },
  };
}
