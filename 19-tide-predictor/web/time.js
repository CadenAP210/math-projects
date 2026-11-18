/* Time on this page: Python works in hours since 1970-01-01 UTC; people read station local time.
 * NOAA gives each station's standard offset and whether it observes daylight saving time,
 * which maps onto an IANA zone so the browser can handle DST transitions correctly. */

const MS_PER_HOUR = 3_600_000;

const ZONES = {
  "-4,false": "America/Puerto_Rico",
  "-5,true": "America/New_York",
  "-6,true": "America/Chicago",
  "-7,true": "America/Denver",
  "-7,false": "America/Phoenix",
  "-8,true": "America/Los_Angeles",
  "-9,true": "America/Anchorage",
  "-10,true": "America/Adak",
  "-10,false": "Pacific/Honolulu",
  "-11,false": "Pacific/Pago_Pago",
  "10,false": "Pacific/Guam",
};

export function zoneFor(station) {
  const offset = Number(station.utc_offset ?? 0);
  const known = ZONES[`${offset},${Boolean(station.observes_dst)}`];
  if (known) return known;
  // Etc/GMT zones have inverted signs: UTC−5 is "Etc/GMT+5".
  if (Number.isInteger(offset)) return offset === 0 ? "UTC" : `Etc/GMT${offset < 0 ? "+" : "-"}${Math.abs(offset)}`;
  return "UTC";
}

export const hoursToMs = (h) => h * MS_PER_HOUR;
export const msToHours = (ms) => ms / MS_PER_HOUR;

/** "YYYY-MM-DD HH:MM" in UTC, NOAA's format, to hours since the epoch. */
export function noaaToHours(stamp) {
  return msToHours(Date.parse(`${stamp.replace(" ", "T")}:00Z`));
}

/** Offset of `zone` from UTC at an instant, in milliseconds. */
function offsetMs(zone, ms) {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone: zone,
    hourCycle: "h23",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).formatToParts(new Date(ms));
  const get = (type) => Number(parts.find((p) => p.type === type).value);
  return Date.UTC(get("year"), get("month") - 1, get("day"), get("hour"), get("minute"), get("second")) - ms;
}

/** Local midnight of a "YYYY-MM-DD" date in `zone`, as hours since the epoch. */
export function localMidnight(dateText, zone) {
  const [y, m, d] = dateText.split("-").map(Number);
  const guess = Date.UTC(y, m - 1, d);
  let ms = guess - offsetMs(zone, guess);
  ms = guess - offsetMs(zone, ms);
  return msToHours(ms);
}

/** The station-local calendar date of an instant, as "YYYY-MM-DD". */
export function isoDate(hours, zone) {
  return new Intl.DateTimeFormat("en-CA", { timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit" }).format(
    hoursToMs(hours),
  );
}

export function todayIn(zone) {
  return new Intl.DateTimeFormat("en-CA", { timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit" }).format(
    new Date(),
  );
}

export function formatters(zone) {
  const make = (options) => new Intl.DateTimeFormat(undefined, { timeZone: zone, ...options });
  const time = make({ hour: "numeric", minute: "2-digit" });
  const day = make({ weekday: "short", month: "short", day: "numeric" });
  const date = make({ month: "short", day: "numeric", year: "numeric" });
  const hour = make({ hour: "numeric" });
  const weekday = make({ weekday: "short" });
  const zoneName = make({ timeZoneName: "short" });
  return {
    time: (h) => time.format(hoursToMs(h)),
    day: (h) => day.format(hoursToMs(h)),
    date: (h) => date.format(hoursToMs(h)),
    hour: (h) => hour.format(hoursToMs(h)),
    weekday: (h) => weekday.format(hoursToMs(h)),
    zone: (h) => zoneName.formatToParts(hoursToMs(h)).find((p) => p.type === "timeZoneName")?.value ?? zone,
    dayKey: (h) => day.format(hoursToMs(h)),
  };
}

/** Local midnights in [start, end], for axis ticks. */
export function midnightsBetween(start, end, zone) {
  const out = [];
  const iso = new Intl.DateTimeFormat("en-CA", { timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit" });
  let text = iso.format(hoursToMs(start));
  for (let i = 0; i < 400; i++) {
    const h = localMidnight(text, zone);
    if (h > end) break;
    if (h >= start) out.push(h);
    text = iso.format(hoursToMs(h + 30));
  }
  return out;
}
