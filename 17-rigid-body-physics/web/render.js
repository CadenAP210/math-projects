/* Draws the world on a Muybridge-style plate: a lamp-black backdrop with a chalk grid,
 * bodies lit like a photograph, and earlier exposures left on the plate as ghosts.
 *
 * Pure canvas 2D with a small perspective camera. Every body is convex and bodies
 * rarely interpenetrate, so back-face culling plus sorting faces far to near is enough.
 */

const STRIDE = 7; // per body in a frame: x, y, z, qw, qx, qy, qz
const LIGHT = normalize([-0.45, 0.8, 0.55]);
const BACKDROP_Z = -2.2;

export const PLATE = {
  black: "#1c1b18",
  chalk: [236, 232, 220],
  stone: [92, 89, 83],
  thrown: [222, 196, 150],
  mark: "#f0c03a",
};

function normalize(v) {
  const n = Math.hypot(...v);
  return v.map((x) => x / n);
}

function rotate([w, x, y, z], [vx, vy, vz]) {
  // v + 2w (u x v) + 2 u x (u x v), u = (x, y, z)
  const cx = y * vz - z * vy;
  const cy = z * vx - x * vz;
  const cz = x * vy - y * vx;
  return [
    vx + 2 * (w * cx + y * cz - z * cy),
    vy + 2 * (w * cy + z * cx - x * cz),
    vz + 2 * (w * cz + x * cy - y * cx),
  ];
}

export function pose(frame, i) {
  const o = i * STRIDE;
  return { p: [frame[o], frame[o + 1], frame[o + 2]], q: [frame[o + 3], frame[o + 4], frame[o + 5], frame[o + 6]] };
}

export function bodyCount(frame) {
  return Math.floor(frame.length / STRIDE);
}

export class Camera {
  constructor({ center, height, yaw = 0, pitch = 0.22, distance = 28 }) {
    Object.assign(this, { center, height, distance });
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    // M = Rx(pitch) Ry(yaw): world offsets to view space, camera looking down -z.
    this.m = [
      [cy, 0, sy],
      [sp * sy, cp, -sp * cy],
      [-cp * sy, sp, cp * cy],
    ];
    const m = this.m;
    const d = distance;
    this.eye = [center[0] + m[2][0] * d, center[1] + m[2][1] * d, center[2] + m[2][2] * d];
  }

  resize(width, height) {
    this.width = width;
    this.heightPx = height;
    this.f = (height / this.height) * this.distance;
  }

  view([x, y, z]) {
    const q = [x - this.center[0], y - this.center[1], z - this.center[2]];
    const m = this.m;
    return [
      m[0][0] * q[0] + m[0][1] * q[1] + m[0][2] * q[2],
      m[1][0] * q[0] + m[1][1] * q[1] + m[1][2] * q[2],
      m[2][0] * q[0] + m[2][1] * q[1] + m[2][2] * q[2],
    ];
  }

  /** World point to [screen x, screen y, depth]. */
  project(p) {
    const [vx, vy, vz] = this.view(p);
    const depth = this.distance - vz;
    return [this.width / 2 + (this.f * vx) / depth, this.heightPx / 2 - (this.f * vy) / depth, depth];
  }

  /** The world point under a screen point, on the plane z = z0. */
  unproject(sx, sy, z0 = 0) {
    const dv = [(sx - this.width / 2) / this.f, -(sy - this.heightPx / 2) / this.f, -1];
    const m = this.m;
    const dir = [0, 1, 2].map((k) => m[0][k] * dv[0] + m[1][k] * dv[1] + m[2][k] * dv[2]);
    const t = (z0 - this.eye[2]) / dir[2];
    return [this.eye[0] + t * dir[0], this.eye[1] + t * dir[1], z0];
  }
}

const FACES = [
  [0, 1],
  [0, -1],
  [1, 1],
  [1, -1],
  [2, 1],
  [2, -1],
];

/** Visible faces of a box as {points (screen), depth, shade}. */
function boxFaces(camera, body, { p, q }) {
  let half = body.half;
  if (body.name === "ground") half = [Math.min(half[0], 14), half[1], Math.min(half[2], 2.5)];
  const out = [];
  for (const [k, s] of FACES) {
    const n = [0, 0, 0];
    n[k] = s;
    const wn = rotate(q, n);
    const centerLocal = n.map((v, i) => v * half[i]);
    const c = rotate(q, centerLocal).map((v, i) => v + p[i]);
    const toEye = camera.eye.map((e, i) => e - c[i]);
    if (wn[0] * toEye[0] + wn[1] * toEye[1] + wn[2] * toEye[2] <= 0) continue;
    const [u, v] = [0, 1, 2].filter((i) => i !== k);
    const corners = [
      [1, 1],
      [-1, 1],
      [-1, -1],
      [1, -1],
    ].map(([a, b]) => {
      const local = centerLocal.slice();
      local[u] = a * half[u];
      local[v] = b * half[v];
      return camera.project(rotate(q, local).map((x, i) => x + p[i]));
    });
    const shade = 0.34 + 0.66 * Math.max(0, wn[0] * LIGHT[0] + wn[1] * LIGHT[1] + wn[2] * LIGHT[2]);
    out.push({ points: corners, depth: camera.project(c)[2], shade });
  }
  return out;
}

/** Visible faces of a convex polyhedron, from the face lists the bridge sends. */
function convexFaces(camera, body, { p, q }) {
  if (!body._normals) {
    // Outward normals in the body frame, from each face's first three vertices (counter-clockwise outside).
    body._normals = body.faces.map((f) => {
      const [a, b, c] = f.slice(0, 3).map((i) => body.vertices[i]);
      const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
      const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      return normalize([u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]);
    });
  }
  const world = body.vertices.map((v) => rotate(q, v).map((x, i) => x + p[i]));
  const out = [];
  body.faces.forEach((face, k) => {
    const wn = rotate(q, body._normals[k]);
    const a = world[face[0]];
    const toEye = camera.eye.map((e, i) => e - a[i]);
    if (wn[0] * toEye[0] + wn[1] * toEye[1] + wn[2] * toEye[2] <= 0) return;
    const centre = [0, 1, 2].map((i) => face.reduce((s, j) => s + world[j][i], 0) / face.length);
    const shade = 0.34 + 0.66 * Math.max(0, wn[0] * LIGHT[0] + wn[1] * LIGHT[1] + wn[2] * LIGHT[2]);
    out.push({ points: face.map((j) => camera.project(world[j])), depth: camera.project(centre)[2], shade });
  });
  return out;
}

function tone(body) {
  if (body.static) return PLATE.stone;
  if (body.name === "thrown") return PLATE.thrown;
  return PLATE.chalk;
}

function fillPolygon(ctx, points) {
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
  ctx.closePath();
  ctx.fill();
}

/** Every drawable piece of the frame, sorted far to near. The ground always goes first. */
function items(camera, bodies, frame) {
  const n = Math.min(bodies.length, bodyCount(frame));
  const list = [];
  for (let i = 0; i < n; i++) {
    const body = bodies[i];
    const pz = pose(frame, i);
    if (body.kind === "box" || body.kind === "convex") {
      const faces = body.kind === "box" ? boxFaces(camera, body, pz) : convexFaces(camera, body, pz);
      for (const face of faces) list.push({ type: "face", body, index: i, ...face });
    } else {
      const [x, y, depth] = camera.project(pz.p);
      list.push({ type: "sphere", body, index: i, x, y, r: (camera.f * body.radius) / depth, depth });
    }
  }
  list.sort((a, b) => {
    const ga = a.body.name === "ground" ? 1 : 0;
    const gb = b.body.name === "ground" ? 1 : 0;
    return gb - ga || b.depth - a.depth;
  });
  return list;
}

function drawItems(ctx, list, ghost = 0) {
  for (const it of list) {
    const [r, g, b] = tone(it.body);
    if (it.type === "face") {
      const k = ghost ? 1 : it.shade;
      ctx.fillStyle = `rgba(${Math.round(r * k)}, ${Math.round(g * k)}, ${Math.round(b * k)}, ${ghost || 1})`;
      fillPolygon(ctx, it.points);
      if (!ghost) {
        ctx.strokeStyle = "rgba(28, 27, 24, 0.55)";
        ctx.lineWidth = 0.75;
        ctx.stroke();
      }
    } else if (ghost) {
      ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${ghost})`;
      ctx.beginPath();
      ctx.arc(it.x, it.y, it.r, 0, 2 * Math.PI);
      ctx.fill();
    } else {
      const off = it.r * 0.4;
      const grad = ctx.createRadialGradient(it.x - off, it.y - off, it.r * 0.1, it.x, it.y, it.r);
      grad.addColorStop(0, `rgb(${r}, ${g}, ${b})`);
      grad.addColorStop(1, `rgb(${Math.round(r * 0.3)}, ${Math.round(g * 0.3)}, ${Math.round(b * 0.3)})`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(it.x, it.y, it.r, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
}

function drawGrid(ctx, camera, { labels = true, floor = true } = {}) {
  const left = camera.unproject(0, camera.heightPx, BACKDROP_Z);
  const right = camera.unproject(camera.width, 0, BACKDROP_Z);
  const x0 = Math.floor(left[0] * 2) / 2;
  const x1 = Math.ceil(right[0] * 2) / 2;
  const yTop = Math.ceil(right[1] * 2) / 2;
  const yBottom = floor ? Math.max(0, Math.floor(left[1] * 2) / 2) : Math.floor(left[1] * 2) / 2;
  const [r, g, b] = PLATE.chalk;
  ctx.lineWidth = 1;
  for (let x = x0; x <= x1 + 1e-9; x += 0.5) {
    const major = Math.abs(x - Math.round(x)) < 1e-9;
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${major ? 0.32 : 0.13})`;
    const a = camera.project([x, yBottom, BACKDROP_Z]);
    const c = camera.project([x, yTop, BACKDROP_Z]);
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(c[0], c[1]);
    ctx.stroke();
  }
  for (let y = yBottom; y <= yTop + 1e-9; y += 0.5) {
    const major = Math.abs(y - Math.round(y)) < 1e-9;
    ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${major ? 0.32 : 0.13})`;
    const a = camera.project([x0, y, BACKDROP_Z]);
    const c = camera.project([x1, y, BACKDROP_Z]);
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(c[0], c[1]);
    ctx.stroke();
  }
  if (!labels) return;
  // Muybridge numbered his backdrop's lines; these count metres.
  ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.55)`;
  ctx.font = "500 12px 'Barlow Condensed', sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let x = Math.ceil(x0); x <= x1; x++) {
    const [sx, sy] = camera.project([x, Math.max(yTop - 0.5, yBottom), BACKDROP_Z]);
    ctx.fillText(String(x).replace("-", "−"), sx, sy + 4);
  }
}

function drawStrings(ctx, camera, joints, bodies, frame) {
  const n = bodyCount(frame);
  ctx.strokeStyle = "rgba(236, 232, 220, 0.45)";
  ctx.lineWidth = 1;
  for (const [a, b] of joints) {
    if (a >= n || b >= n) continue;
    if (bodies[a].kind !== "sphere" || bodies[b].kind !== "sphere") continue; // hinges are drawn by their bodies
    const pa = camera.project(pose(frame, a).p);
    const pb = camera.project(pose(frame, b).p);
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.stroke();
  }
}

/**
 * Draw one plate. `ghosts` are earlier frames, oldest first, drawn as faint exposures
 * of the moving bodies only (still things would just get brighter).
 */
export function drawPlate(ctx, camera, scene, frame, { ghosts = [], labels = true, drag = null } = {}) {
  ctx.fillStyle = PLATE.black;
  ctx.fillRect(0, 0, camera.width, camera.heightPx);
  drawGrid(ctx, camera, { labels, floor: scene.bodies.some((b) => b.name === "ground") });
  const moving = scene.bodies.map((b) => !b.static);
  ghosts.forEach((g, k) => {
    const strength = 0.06 + (0.16 * (k + 1)) / ghosts.length;
    const list = items(camera, scene.bodies, g).filter((it) => moving[it.index]);
    drawItems(ctx, list, strength);
  });
  drawStrings(ctx, camera, scene.joints, scene.bodies, frame);
  drawItems(ctx, items(camera, scene.bodies, frame));
  if (drag) drawArrow(ctx, drag.from, drag.to);
}

function drawArrow(ctx, [x0, y0], [x1, y1]) {
  const len = Math.hypot(x1 - x0, y1 - y0);
  if (len < 4) return;
  const ux = (x1 - x0) / len;
  const uy = (y1 - y0) / len;
  ctx.strokeStyle = PLATE.mark;
  ctx.fillStyle = PLATE.mark;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1 - ux * 8, y1 - uy * 8);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - ux * 11 - uy * 5, y1 - uy * 11 + ux * 5);
  ctx.lineTo(x1 - ux * 11 + uy * 5, y1 - uy * 11 - ux * 5);
  ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  ctx.arc(x0, y0, 3, 0, 2 * Math.PI);
  ctx.fill();
}

function inside(points, x, y) {
  let hit = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [xi, yi] = points[i];
    const [xj, yj] = points[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

/** Index of the nearest moving body under a screen point, or -1. */
export function pick(camera, scene, frame, x, y) {
  let best = -1;
  let bestDepth = Infinity;
  for (const it of items(camera, scene.bodies, frame)) {
    if (it.body.static || it.depth >= bestDepth) continue;
    const hit = it.type === "face" ? inside(it.points, x, y) : Math.hypot(it.x - x, it.y - y) <= it.r;
    if (hit) {
      best = it.index;
      bestDepth = it.depth;
    }
  }
  return best;
}
