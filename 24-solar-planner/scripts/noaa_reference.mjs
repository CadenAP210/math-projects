// Opens NOAA's solar calculator page in headless Chrome and evaluates its own functions there on a grid of
// places and times. Writes the results to the path given as the first argument.
import puppeteer from "puppeteer-core";
import fs from "node:fs";
const out = process.argv[2];
const b = await puppeteer.launch({ executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", headless: "new", args: ["--no-first-run"] });
const p = await b.newPage();
await p.goto("https://gml.noaa.gov/grad/solcalc/", { waitUntil: "load", timeout: 90000 });
const cases = await p.evaluate(() => {
  const places = [["Miami", 25.75, -80.33], ["Sunrise FL", 26.1795, -80.2718], ["Quito", -0.18, -78.47],
    ["Sydney", -33.87, 151.21], ["Fairbanks", 64.84, -147.72], ["Tromso", 69.65, 18.96]];
  let seed = 12345;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const cases = [];
  for (const [name, lat, lon] of places) for (let i = 0; i < 400; i++) {
    const unix = Math.floor(631152000 + rand() * 1577836800);
    const d = new Date(unix * 1000);
    const minutes = d.getUTCHours() * 60 + d.getUTCMinutes() + d.getUTCSeconds() / 60;
    const jday = getJD(d.getUTCFullYear(), d.getUTCMonth() + 1, d.getUTCDate());
    const T = calcTimeJulianCent(jday + minutes / 1440.0);
    const azel = calcAzEl(T, minutes, lat, lon, 0);
    const rise = calcSunriseSet(1, jday, lat, lon, 0), set = calcSunriseSet(0, jday, lat, lon, 0);
    cases.push({ place: name, lat, lon, unix, azimuth: azel.azimuth, elevation: azel.elevation,
      eot: calcEquationOfTime(T), declination: calcSunDeclination(T), noon_utc_min: calcSolNoon(jday, lon, 0),
      sunrise_utc_min: rise.azimuth >= 0 && rise.jday === jday ? rise.timelocal : null,
      sunset_utc_min: set.azimuth >= 0 && set.jday === jday ? set.timelocal : null });
  }
  return cases;
});
fs.writeFileSync(out, JSON.stringify(cases));
console.log("wrote", cases.length, "cases from", await p.url());
await b.close();
