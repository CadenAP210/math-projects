/* Canvas charts in the nautical-chart style. x values are hours since 1970 UTC;
 * y values are metres, converted to the display unit at draw time. */

import { cssColor, fitCanvas, hexToRgb } from "../../shared/ui.js";
import { midnightsBetween } from "./time.js";

export const UNITS = {
  ft: { scale: 3.28084, digits: 1, label: "ft", band: 1 / 3.28084 },
  cm: { scale: 100, digits: 0, label: "cm", band: 0.25 },
};

export function formatHeight(metres, units) {
  const u = UNITS[units];
  return `${(metres * u.scale).toFixed(u.digits).replace("-", "−")} ${u.label}`;
}

/** Finer format for constituent amplitudes and model terms, which differ by millimetres. */
export function formatAmplitude(metres, units) {
  const text = units === "ft" ? `${(metres * 3.28084).toFixed(3)} ft` : `${(metres * 100).toFixed(1)} cm`;
  return text.replace("-", "−");
}

const FLOOD_LABELS = { minor: "Minor flooding", moderate: "Moderate", major: "Major" };

function rgba(token, alpha) {
  const [r, g, b] = hexToRgb(cssColor(token));
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

const textFont = (size = 12, weight = 500) => `${weight} ${size}px Archivo, system-ui, sans-serif`;
const soundingFont = (size = 13) => `italic 600 ${size}px "Source Serif 4", Georgia, serif`;

function niceStep(span, target) {
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const unit = [1, 2, 2.5, 5, 10].find((s) => s * mag >= raw) ?? 10;
  return unit * mag;
}

function extent(arrays, pad = 0.08, extra = []) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const values of [...arrays, extra]) {
    for (const v of values) {
      if (v === null || v === undefined || Number.isNaN(v)) continue;
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  if (!Number.isFinite(lo)) return [0, 1];
  const span = hi - lo || 1;
  return [lo - span * pad, hi + span * pad];
}

function frame(canvas, { x0, x1, y0, y1, units, fmt, zone, gutter = 46, bottom = 26, top = 12, days = true }) {
  const { ctx, width, height } = fitCanvas(canvas);
  const u = UNITS[units];
  const left = gutter;
  const right = width - 10;
  const plotBottom = height - bottom;
  const X = (h) => left + ((h - x0) / (x1 - x0)) * (right - left);
  const Y = (m) => plotBottom - ((m - y0) / (y1 - y0)) * (plotBottom - top);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = cssColor("--surface");
  ctx.fillRect(0, 0, width, height);
  const rule = cssColor("--rule");
  const soft = cssColor("--ink-soft");

  ctx.font = textFont(11);
  ctx.textBaseline = "middle";
  const step = niceStep((y1 - y0) * u.scale, height > 200 ? 5 : 3);
  for (let v = Math.ceil((y0 * u.scale) / step) * step; v <= y1 * u.scale + 1e-9; v += step) {
    const y = Math.round(Y(v / u.scale)) + 0.5;
    ctx.strokeStyle = rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
    ctx.stroke();
    ctx.fillStyle = soft;
    ctx.textAlign = "right";
    ctx.fillText(`${Number(v.toFixed(2))}`.replace("-", "−"), left - 8, y);
  }
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(u.label, 4, 2);

  if (days) {
    const marks = midnightsBetween(x0, x1, zone);
    const every = Math.max(1, Math.ceil(marks.length / Math.max(1, (right - left) / 80)));
    const narrow = ((right - left) / Math.max(1, x1 - x0)) * 24 * every < 120;
    marks.forEach((h, i) => {
      const x = Math.round(X(h)) + 0.5;
      ctx.strokeStyle = rule;
      ctx.beginPath();
      ctx.moveTo(x, top);
      ctx.lineTo(x, plotBottom);
      ctx.stroke();
      if (i % every === 0 && x < right - 40) {
        ctx.fillStyle = soft;
        ctx.fillText(narrow ? fmt.weekday(h) : fmt.day(h), x + 4, plotBottom + 7);
      }
    });
  }
  return { ctx, X, Y, left, right, top, bottom: plotBottom, width, height };
}

function trace(ctx, start, step, values, X, Y) {
  ctx.beginPath();
  let pen = false;
  values.forEach((v, i) => {
    if (v === null) {
      pen = false;
      return;
    }
    const x = X(start + i * step);
    const y = Y(v);
    if (pen) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
    pen = true;
  });
}

/** Flood stages as magenta lines with chart-note labels. */
function floodLines(f, levels, units, which = ["minor", "moderate", "major"]) {
  if (!levels) return;
  const { ctx, Y, left, right, top, bottom } = f;
  ctx.font = textFont(11, 600);
  for (const name of which) {
    const y = Y(levels[name]);
    if (y < top || y > bottom) continue;
    ctx.strokeStyle = cssColor("--official");
    ctx.lineWidth = name === "minor" ? 1.5 : 1;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(left, Math.round(y) + 0.5);
    ctx.lineTo(right, Math.round(y) + 0.5);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = cssColor("--official");
    ctx.textAlign = "right";
    ctx.textBaseline = "bottom";
    ctx.fillText(`${FLOOD_LABELS[name]} ${formatHeight(levels[name], units)}`, right - 4, y - 3);
  }
}

/** Water under a curve, tinted in depth bands with a contour at each band edge, as on a chart. */
function bandedWater(f, start, step, values, units) {
  const { ctx, X, Y, bottom, left, right } = f;
  const finite = values.filter((v) => v !== null);
  if (!finite.length) return;
  const x1 = start + (values.length - 1) * step;
  ctx.save();
  trace(ctx, start, step, values, X, Y);
  ctx.lineTo(X(x1), bottom);
  ctx.lineTo(X(start), bottom);
  ctx.closePath();
  ctx.clip();
  const band = UNITS[units].band;
  const lowest = Math.floor(Math.min(...finite) / band) - 3;
  const highest = Math.ceil(Math.max(...finite) / band) + 1;
  for (let k = lowest; k <= highest; k++) {
    const yTop = Y((k + 1) * band);
    const yBot = Y(k * band);
    ctx.fillStyle = k % 2 === 0 ? cssColor("--shoal") : rgba("--shoal-2", 0.7);
    ctx.fillRect(left, yTop, right - left, yBot - yTop);
    ctx.strokeStyle = rgba("--sea", 0.35);
    ctx.lineWidth = 0.75;
    ctx.beginPath();
    ctx.moveTo(left, Math.round(yBot) + 0.5);
    ctx.lineTo(right, Math.round(yBot) + 0.5);
    ctx.stroke();
  }
  ctx.restore();
}

/** The hero: the water level as a chart, with highs and lows set as soundings. */
export function drawTide(canvas, curve, { units, fmt, zone, now, levels }) {
  const x0 = curve.start;
  const x1 = curve.start + (curve.height.length - 1) * curve.step;
  const extra = levels ? [levels.minor] : [];
  const [y0, y1] = extent([curve.height], 0.2, extra);
  const f = frame(canvas, { x0, x1, y0, y1, units, fmt, zone });
  const { ctx, X, Y } = f;

  bandedWater(f, curve.start, curve.step, curve.height, units);
  trace(ctx, curve.start, curve.step, curve.height, X, Y);
  ctx.strokeStyle = cssColor("--sea");
  ctx.lineWidth = 2.5;
  ctx.stroke();
  floodLines(f, levels, units, ["minor"]);

  if (now >= x0 && now <= x1) {
    const x = Math.round(X(now)) + 0.5;
    ctx.strokeStyle = cssColor("--ink");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, f.top);
    ctx.lineTo(x, f.bottom);
    ctx.stroke();
    ctx.font = textFont(11, 700);
    ctx.fillStyle = cssColor("--ink");
    ctx.textBaseline = "top";
    const flip = x > f.right - 40;
    ctx.textAlign = flip ? "right" : "left";
    ctx.fillText("Now", x + (flip ? -5 : 5), f.top + 2);
  }

  const lastRight = { H: -Infinity, L: -Infinity }; // highs label above, lows below: separate rows
  for (const e of curve.extrema) {
    const x = X(e.t);
    const y = Y(e.h);
    ctx.fillStyle = cssColor(e.type === "H" ? "--sea" : "--ink");
    ctx.beginPath();
    ctx.arc(x, y, 3.5, 0, Math.PI * 2);
    ctx.fill();
    const height = (e.h * UNITS[units].scale).toFixed(UNITS[units].digits).replace("-", "−");
    const time = fmt.time(e.t);
    ctx.font = soundingFont(15);
    const wh = ctx.measureText(height).width;
    ctx.font = textFont(11);
    const w = Math.max(wh, ctx.measureText(time).width);
    if (x - w / 2 < lastRight[e.type] + 8) continue;
    const cx = Math.min(Math.max(x, f.left + w / 2 + 2), f.right - w / 2 - 2);
    ctx.textAlign = "center";
    if (e.type === "H") {
      ctx.textBaseline = "bottom";
      ctx.font = soundingFont(15);
      ctx.fillStyle = cssColor("--sea");
      ctx.fillText(height, cx, y - 20);
      ctx.font = textFont(11);
      ctx.fillStyle = cssColor("--ink-soft");
      ctx.fillText(time, cx, y - 7);
    } else {
      ctx.textBaseline = "top";
      ctx.font = textFont(11);
      ctx.fillStyle = cssColor("--ink-soft");
      ctx.fillText(time, cx, y + 7);
      ctx.font = soundingFont(15);
      ctx.fillStyle = cssColor("--ink");
      ctx.fillText(height, cx, y + 21);
    }
    lastRight[e.type] = cx + w / 2;
  }
}

/** The flood outlook: tide alone, the forecast total, and the flood stages it is measured against. */
export function drawOutlook(canvas, outlook, { units, fmt, zone }) {
  const x0 = outlook.start;
  const x1 = outlook.start + (outlook.total.length - 1) * outlook.step;
  const lv = outlook.levels;
  const extra = lv ? [lv.minor + 0.05] : [];
  const [y0, y1] = extent([outlook.total, outlook.tide], 0.12, extra);
  const f = frame(canvas, { x0, x1, y0, y1, units, fmt, zone });
  const { ctx, X, Y } = f;

  if (lv) {
    const y = Math.max(f.top, Y(lv.minor));
    ctx.fillStyle = rgba("--official", 0.08);
    ctx.fillRect(f.left, f.top, f.right - f.left, y - f.top);
  }
  bandedWater(f, outlook.start, outlook.step, outlook.total, units);
  trace(ctx, outlook.start, outlook.step, outlook.tide, X, Y);
  ctx.strokeStyle = cssColor("--ink-soft");
  ctx.lineWidth = 1.25;
  ctx.setLineDash([3, 3]);
  ctx.stroke();
  ctx.setLineDash([]);
  trace(ctx, outlook.start, outlook.step, outlook.total, X, Y);
  ctx.strokeStyle = cssColor("--sea");
  ctx.lineWidth = 2.5;
  ctx.stroke();
  floodLines(f, lv, units);

  for (const h of outlook.highs) {
    const over = h.level === "minor" || h.level === "moderate" || h.level === "major";
    ctx.fillStyle = cssColor(over ? "--official" : "--sea");
    ctx.beginPath();
    ctx.arc(X(h.t), Y(h.height), over ? 5 : 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.font = textFont(11);
  ctx.fillStyle = cssColor("--ink-soft");
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText("dotted: tide alone", f.left + 6, f.bottom - 4);
}

/** Several series against time. */
export function drawSeries(canvas, series, { x0, x1, units, fmt, zone, pad = 0.1, zeroLine = false, marks = [] }) {
  const inWindow = series.map((s) => {
    const i0 = Math.max(0, Math.floor((x0 - s.start) / s.step));
    const i1 = Math.min(s.values.length, Math.ceil((x1 - s.start) / s.step) + 1);
    return { ...s, i0, slice: s.values.slice(i0, i1) };
  });
  const [y0, y1] = extent(
    inWindow.map((s) => s.slice),
    pad,
  );
  const long = x1 - x0 >= 24 * 40;
  const f = frame(canvas, { x0, x1, y0, y1, units, fmt, zone, days: !long });
  const { ctx, X, Y } = f;

  if (long) {
    ctx.font = textFont(11);
    ctx.fillStyle = cssColor("--ink-soft");
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    const month = new Intl.DateTimeFormat(undefined, { timeZone: zone, month: "short" });
    let previous = "";
    for (let h = x0; h <= x1; h += 24) {
      const name = month.format(h * 3_600_000);
      if (name !== previous) {
        if (previous) {
          const x = Math.round(X(h)) + 0.5;
          ctx.strokeStyle = cssColor("--rule");
          ctx.beginPath();
          ctx.moveTo(x, f.top);
          ctx.lineTo(x, f.bottom);
          ctx.stroke();
          ctx.fillText(name, x + 4, f.bottom + 7);
        }
        previous = name;
      }
    }
  }
  for (const m of marks) {
    ctx.fillStyle = cssColor("--shoal");
    ctx.fillRect(X(m.from), f.top, Math.max(3, X(m.to) - X(m.from)), f.bottom - f.top);
  }
  if (zeroLine) {
    ctx.strokeStyle = cssColor("--ink-soft");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(f.left, Math.round(Y(0)) + 0.5);
    ctx.lineTo(f.right, Math.round(Y(0)) + 0.5);
    ctx.stroke();
  }
  for (const s of inWindow) {
    ctx.save();
    ctx.globalAlpha = s.alpha ?? 1;
    ctx.strokeStyle = cssColor(s.color);
    ctx.lineWidth = s.width ?? 1.5;
    ctx.setLineDash(s.dash ?? []);
    ctx.lineJoin = "round";
    trace(ctx, s.start + s.i0 * s.step, s.step, s.slice, X, Y);
    ctx.stroke();
    ctx.restore();
  }
  return f;
}

/** A small trace for one constituent, on a shared vertical scale. */
export function drawSpark(canvas, values, scale, on) {
  const { ctx, width, height } = fitCanvas(canvas);
  ctx.clearRect(0, 0, width, height);
  const mid = height / 2;
  ctx.strokeStyle = cssColor("--rule");
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, Math.round(mid) + 0.5);
  ctx.lineTo(width, Math.round(mid) + 0.5);
  ctx.stroke();
  ctx.strokeStyle = cssColor(on ? "--sea" : "--ink-soft");
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  values.forEach((v, i) => {
    const x = (i / (values.length - 1)) * width;
    const y = mid - (v / scale) * (height / 2 - 3);
    if (i) ctx.lineTo(x, y);
    else ctx.moveTo(x, y);
  });
  ctx.stroke();
}
