// The texture, skeleton binding and transparent-cell map only change on reference upload.
const bindings = new WeakMap();
const mix = (a, b, weight = 0.5) => a && b && ({
  x: a.x + (b.x - a.x) * weight,
  y: a.y + (b.y - a.y) * weight,
  z: a.z + (b.z - a.z) * weight,
});
const length = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const clamp = (v, min, max) => Math.max(min, Math.min(max, v));

function skeleton(landmarks, w, h, xOffset = 0, yOffset = 0) {
  const points = Array.from({ length: 33 }, (_, i) => {
    const p = landmarks[i];
    if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y) ||
        Math.abs(p.x) > 4 || Math.abs(p.y) > 4 || p.visibility < 0.25 || p.presence < 0.25) return null;
    return { x: xOffset + p.x * w, y: yOffset + p.y * h, z: Number.isFinite(p.z) ? p.z : 0 };
  });
  points[33] = mix(points[11], points[12]);
  points[34] = mix(points[23], points[24]);
  points[35] = mix(points[7], points[8]) || points[0];
  points[36] = mix(points[11], points[12], 0.18);
  points[37] = mix(points[23], points[24], 0.18);
  points[38] = mix(points[11], points[12], 0.82);
  points[39] = mix(points[23], points[24], 0.82);
  return points;
}

// Each segment owns a softly blended region of the image. The optional parent
// carries a segment forward when, for example, a wrist drops out of the frame.
const bones = [
  { ends: [34, 33], radius: 0.35 }, { ends: [36, 37], radius: 0.23 },
  { ends: [38, 39], radius: 0.23 }, { ends: [11, 12], radius: 0.22 },
  { ends: [23, 24], radius: 0.24 }, { ends: [33, 35], radius: 0.42 },
  { ends: [11, 13], radius: 0.18 }, { ends: [13, 15], radius: 0.15, parent: 6 },
  { ends: [15, 19], radius: 0.13, parent: 7 },
  { ends: [12, 14], radius: 0.18 }, { ends: [14, 16], radius: 0.15, parent: 9 },
  { ends: [16, 20], radius: 0.13, parent: 10 },
  { ends: [23, 25], radius: 0.25 }, { ends: [25, 27], radius: 0.18, parent: 12 },
  { ends: [27, 31], radius: 0.15, parent: 13 },
  { ends: [24, 26], radius: 0.25 }, { ends: [26, 28], radius: 0.18, parent: 15 },
  { ends: [28, 32], radius: 0.15, parent: 16 },
];

function boneWeight(x, y, a, b, radius) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const t = clamp(((x - a.x) * dx + (y - a.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
  const distance2 = (x - a.x - t * dx) ** 2 + (y - a.y - t * dy) ** 2;
  return 1 / (0.22 + distance2 / (radius * radius)) ** 2;
}

function occupancy(image, cols, rows) {
  // A low-resolution alpha map lets the frame loop skip empty texture cells.
  if (typeof OffscreenCanvas === 'undefined') return null;
  try {
    const scratch = new OffscreenCanvas(cols, rows);
    const ctx = scratch.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(image, 0, 0, cols, rows);
    return ctx.getImageData(0, 0, cols, rows).data;
  } catch {
    // Images without pixel-read access can still be rendered on a 2D canvas.
    return null;
  }
}

function bind(image, landmarks, w, h) {
  const ref = skeleton(landmarks, w, h);
  const widthPair = ref[33] ? [11, 12] : [23, 24];
  if (!ref[widthPair[0]] || !ref[widthPair[1]]) return null;
  const bodyWidth = length(ref[widthPair[0]], ref[widthPair[1]]);
  if (bodyWidth < 1) return null;

  const step = Math.max(Math.max(w, h) / 42, bodyWidth / 8);
  const cols = Math.max(2, Math.ceil(w / step));
  const rows = Math.max(2, Math.ceil(h / step));
  let texture = image;
  if (typeof OffscreenCanvas !== 'undefined') {
    // Rasterize vector references once; replaying an SVG for every triangle is expensive.
    const bitmap = new OffscreenCanvas(w, h);
    const context = bitmap.getContext('2d');
    if (context) {
      context.drawImage(image, 0, 0, w, h);
      texture = bitmap;
    }
  }
  const alpha = occupancy(texture, cols, rows);
  const vertices = [];
  const seams = [mix(ref[11], ref[23], 0.67), mix(ref[12], ref[24], 0.67)];
  for (let row = 0; row <= rows; row++) {
    for (let col = 0; col <= cols; col++) {
      const x = col * w / cols;
      const y = row * h / rows;
      const influences = [];
      for (const [i, { ends: [j, k], radius }] of bones.entries()) {
        if (ref[j] && ref[k]) influences.push({ i, w: boneWeight(x, y, ref[j], ref[k], bodyWidth * radius) });
      }
      influences.sort((a, b) => b.w - a.w);
      influences.length = Math.min(4, influences.length);
      const total = influences.reduce((sum, inf) => sum + inf.w, 0);
      for (const inf of influences) inf.w /= total;
      const seamWeights = seams.map(seam => seam
        ? Math.max(0, 1 - Math.hypot(x - seam.x, y - seam.y) / bodyWidth) ** 2 : 0);
      vertices.push({ x, y, influences, seamWeights });
    }
  }

  const triangles = [];
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      // Keep a one-cell margin around alpha to preserve thin moving outlines.
      if (alpha) {
        let visible = false;
        for (let dy = -1; dy <= 1 && !visible; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const x = col + dx, y = row + dy;
            if (x >= 0 && x < cols && y >= 0 && y < rows && alpha[4 * (y * cols + x) + 3]) {
              visible = true;
              break;
            }
          }
        }
        if (!visible) continue;
      }
      const a = row * (cols + 1) + col, b = a + 1, c = a + cols + 1, d = c + 1;
      // Vertex 0 is always the right-angle corner; 1 and 2 are its horizontal and vertical neighbors.
      triangles.push([a, b, c], [d, c, b]);
    }
  }
  return { landmarks, w, h, ref, vertices, triangles, texture };
}

function affine(a, b, u, v, thickness) {
  const sx = b.x - a.x, sy = b.y - a.y;
  const tx = v.x - u.x, ty = v.y - u.y;
  const sl = Math.hypot(sx, sy), tl = Math.hypot(tx, ty);
  if (sl < 0.01 || tl < 0.01) return null;
  const widthScale = thickness ?? tl / sl;
  const a00 = tx * sx / (sl * sl) + ty * sy * widthScale / (tl * sl);
  const a01 = tx * sy / (sl * sl) - ty * sx * widthScale / (tl * sl);
  const a10 = ty * sx / (sl * sl) - tx * sy * widthScale / (tl * sl);
  const a11 = ty * sy / (sl * sl) + tx * sx * widthScale / (tl * sl);
  return { a00, a01, a10, a11, dx: u.x - a00 * a.x - a01 * a.y,
    dy: u.y - a10 * a.x - a11 * a.y, z: (u.z + v.z) / 2 };
}

function transforms(ref, live) {
  let global;
  for (const [a, b] of [[34, 33], [11, 12], [23, 24]]) {
    if (ref[a] && ref[b] && live[a] && live[b]) global = affine(ref[a], ref[b], live[a], live[b]);
    if (global) break;
  }
  if (!global) return null;
  const scale = Math.hypot(global.a00, global.a10);
  const result = [];
  for (const { ends: [a, b], parent } of bones) {
    let m;
    if (ref[a] && ref[b] && live[a] && live[b]) m = affine(ref[a], ref[b], live[a], live[b], scale);
    if (!m) {
      m = result[parent] || global;
      const anchor = ref[a] && live[a] ? a : b;
      if (ref[anchor] && live[anchor]) {
        const r = ref[anchor], l = live[anchor];
        m = { ...m, dx: l.x - m.a00 * r.x - m.a01 * r.y,
          dy: l.y - m.a10 * r.x - m.a11 * r.y, z: l.z };
      }
    }
    result.push(m);
  }
  return result;
}

// How high the wrists are relative to the torso, independent of screen rotation.
function lift(points, wrist) {
  const hip = points[34], neck = points[33], hand = points[wrist];
  if (!hip || !neck || !hand) return null;
  const x = neck.x - hip.x, y = neck.y - hip.y;
  return ((hand.x - hip.x) * x + (hand.y - hip.y) * y) / (x * x + y * y || 1);
}

// Express the wrist's offset from its side seam in torso-local coordinates.
function seamContact(points, shoulderIndex, hipIndex, wristIndex) {
  const neck = points[33], hip = points[34], hand = points[wristIndex];
  const seam = mix(points[shoulderIndex], points[hipIndex], 0.67);
  if (!neck || !hip || !hand || !seam) return null;
  const torsoHeight = length(neck, hip), torsoWidth = length(points[11], points[12]);
  if (torsoHeight < 1 || torsoWidth < 1) return null;
  const upX = (neck.x - hip.x) / torsoHeight, upY = (neck.y - hip.y) / torsoHeight;
  const dx = (hand.x - seam.x) / torsoWidth, dy = (hand.y - seam.y) / torsoWidth;
  // A hand beyond roughly half a shoulder span from the seam releases the fabric.
  const contact = Math.max(0, 1 - Math.hypot(dx, dy) / 0.55);
  return { across: (-upY * dx + upX * dy) * contact,
    along: (upX * dx + upY * dy) * contact, upX, upY, torsoWidth };
}

function seamDisplacement(ref, live, indices, strength) {
  const start = seamContact(ref, ...indices), now = seamContact(live, ...indices);
  if (!start || !now) return { x: 0, y: 0 };
  const across = now.across - start.across, along = now.along - start.along;
  const scale = now.torsoWidth * strength * 0.72;
  return { x: (-now.upY * across + now.upX * along) * scale,
    y: (now.upX * across + now.upY * along) * scale };
}

function fabricPull(binding, live, strength) {
  const shoulder = live[33], hip = live[34];
  if (!strength || !shoulder || !hip) return null;
  const delta = (wrist) => {
    const from = lift(binding.ref, wrist), to = lift(live, wrist);
    return from == null || to == null ? 0 : clamp(to - from, -1, 1) * strength;
  };
  const seams = [[11, 23, 15], [12, 24, 16]].map(indices =>
    seamDisplacement(binding.ref, live, indices, strength));
  return { seams, left: delta(15), right: delta(16), dx: (shoulder.x - hip.x) * 0.1, dy: (shoulder.y - hip.y) * 0.1 };
}

function deform(v, matrices, pull) {
  let x = 0, y = 0, z = 0, tug = 0, torsoWeight = 0;
  for (const inf of v.influences) {
    const m = matrices[inf.i], w = inf.w;
    x += w * (m.a00 * v.x + m.a01 * v.y + m.dx);
    y += w * (m.a10 * v.x + m.a11 * v.y + m.dy);
    z += w * m.z;
    if (pull && inf.i <= 4) {
      torsoWeight += w;
      const side = inf.i === 1 ? pull.left : inf.i === 2 ? pull.right : (pull.left + pull.right) / 2;
      tug += w * side * (inf.i === 3 ? 0.3 : 1);
    }
  }
  if (pull) {
    x += tug * pull.dx;
    y += tug * pull.dy;
    for (let i = 0; i < 2; i++) {
      const weight = v.seamWeights[i] * torsoWeight;
      x += weight * pull.seams[i].x;
      y += weight * pull.seams[i].y;
    }
  }
  return { x, y, z };
}

// Face Mesh indices for temples, forehead, chin, nose, brows, eyelids and lips.
// Use a sparse set: rigid tilt/scale moves the entire head, while differences
// from that fit move local features without importing a second face texture.
const faceIndices = [
  234, 454, 10, 152, 1, 168, 61, 291, 0, 13, 14, 17,
  33, 133, 159, 145, 362, 263, 386, 374, 70, 105, 334, 300, 172, 397,
];

function faceFrame(face, width, height, offsetX = 0, offsetY = 0) {
  if (!face || face.length < 468) return null;
  const points = [];
  for (const index of faceIndices) {
    const point = face[index];
    if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y) ||
        Math.abs(point.x) > 2 || Math.abs(point.y) > 2) return null;
    points.push({ x: offsetX + point.x * width, y: offsetY + point.y * height, z: 0 });
  }
  const [left, right, forehead, chin] = points;
  const span = length(left, right), tall = length(forehead, chin);
  if (span < 2 || tall < 2 || tall / span < 0.45 || tall / span > 4) return null;
  return { points, span, tall, center: mix(forehead, chin),
    ux: (right.x - left.x) / span, uy: (right.y - left.y) / span };
}

function faceInfluence(point, face) {
  const { center, ux, uy, span, tall } = face;
  const dx = point.x - center.x, dy = point.y - center.y;
  const r = Math.hypot((dx * ux + dy * uy) / (span / 2), (-dx * uy + dy * ux) / (tall / 2));
  if (r >= 1.6) return null;
  const t = clamp((1.6 - r) / 0.7, 0, 1);
  // Only the rigid fit affects the hair. Inside the contour use the nearest
  // features so closing an eye does not drag the lips along with it.
  const nearby = r < 1.05 ? face.points.map((p, i) => ({ i,
    weight: 1 / Math.max(0.00001, (length(p, point) / span) ** 2) ** 1.5,
  })).sort((a, b) => b.weight - a.weight).slice(0, 4) : [];
  const sum = nearby.reduce((total, p) => total + p.weight, 0);
  const expression = clamp((1.05 - r) / 0.25, 0, 1);
  for (const p of nearby) p.weight = p.weight / sum * expression;
  return { blend: t * t * (3 - 2 * t), nearby };
}

function facialMesh(binding, face) {
  const source = binding.vertices.slice(), triangles = [], subdivisions = [];
  const influences = source.map(p => faceInfluence(p, face));
  const radius = 0.8 * Math.max(face.span, face.tall);
  for (const triangle of binding.triangles) {
    // Subdivide only occupied cells near the head. New points interpolate
    // the existing body's triangle, so the outer patch edges meet exactly.
    const [a, b, c] = triangle.map(i => source[i]);
    const dx = b.x - a.x, dy = c.y - a.y;
    const near = Math.abs((a.x + b.x) / 2 - face.center.x) <= radius + Math.abs(dx) / 2 &&
      Math.abs((a.y + c.y) / 2 - face.center.y) <= radius + Math.abs(dy) / 2;
    const n = near ? clamp(Math.ceil(Math.max(Math.abs(dx), Math.abs(dy)) / (face.span / 14)), 1, 5) : 1;
    if (n === 1) {
      triangles.push(triangle);
      continue;
    }
    const grid = [];
    for (let v = 0; v <= n; v++) {
      grid[v] = [];
      for (let u = 0; u <= n - v; u++) {
        const known = (u === 0 && v === 0) ? 0 : (u === n ? 1 : (v === n ? 2 : -1));
        if (known >= 0) {
          grid[v].push(triangle[known]);
          continue;
        }
        const point = { x: a.x + dx * u / n, y: a.y + dy * v / n };
        grid[v].push(source.length);
        source.push(point);
        influences.push(faceInfluence(point, face));
        subdivisions.push({ triangle, u: u / n, v: v / n });
      }
    }
    for (let v = 0; v < n; v++) {
      for (let u = 0; u < n - v; u++) {
        triangles.push([grid[v][u], grid[v][u + 1], grid[v + 1][u]]);
        if (u + v < n - 1) triangles.push([grid[v + 1][u + 1], grid[v + 1][u], grid[v][u + 1]]);
      }
    }
  }
  return { source, triangles, subdivisions, influences, face };
}

function alignFace(mesh, target, liveFace) {
  const ref = mesh.face, p = ref.points, q = liveFace.points;
  const m = affine(p[0], p[1], q[0], q[1]);
  const project = v => ({ x: m.a00 * v.x + m.a01 * v.y + m.dx, y: m.a10 * v.x + m.a11 * v.y + m.dy });
  const residuals = p.map((point, i) => {
    const projected = project(point), dx = q[i].x - projected.x, dy = q[i].y - projected.y;
    // Bound extreme profile/occlusion estimates in units of live head width.
    const limit = Math.min(1, liveFace.span * 0.18 / (Math.hypot(dx, dy) || 1));
    return { x: dx * limit, y: dy * limit };
  });
  for (const { triangle: [ia, ib, ic], u, v } of mesh.subdivisions) {
    const a = target[ia], b = target[ib], c = target[ic];
    target.push({ x: a.x + (b.x - a.x) * u + (c.x - a.x) * v,
      y: a.y + (b.y - a.y) * u + (c.y - a.y) * v,
      z: a.z + (b.z - a.z) * u + (c.z - a.z) * v });
  }
  for (const [i, influence] of mesh.influences.entries()) {
    if (!influence) continue;
    const projected = project(mesh.source[i]);
    for (const { i: j, weight } of influence.nearby) {
      projected.x += residuals[j].x * weight;
      projected.y += residuals[j].y * weight;
    }
    const body = target[i];
    body.x += (projected.x - body.x) * influence.blend;
    body.y += (projected.y - body.y) * influence.blend;
  }
}

function drawTriangle(ctx, image, source, target, [i, j, k]) {
  const a = target[i], b = target[j], c = target[k], o = source[i];
  const dx = source[j].x - o.x, dy = source[k].y - o.y;
  const ax = (b.x - a.x) / dx, ay = (b.y - a.y) / dx;
  const bx = (c.x - a.x) / dy, by = (c.y - a.y) / dy;
  if (Math.abs(ax * by - ay * bx) < 1e-6) return;
  const bc = length(b, c), ca = length(c, a), ab = length(a, b);
  const perimeter = bc + ca + ab;
  const cx = (bc * a.x + ca * b.x + ab * c.x) / perimeter;
  const cy = (bc * a.y + ca * b.y + ab * c.y) / perimeter;
  const twiceArea = Math.abs(dx * dy * (ax * by - ay * bx));
  const grow = Math.min(0.25, 0.65 * perimeter / twiceArea);
  ctx.save();
  ctx.beginPath();
  for (const [idx, p] of [a, b, c].entries()) {
    // Half a pixel of overlap covers clip-path antialiasing seams.
    const px = p.x + (p.x - cx) * grow, py = p.y + (p.y - cy) * grow;
    if (idx === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.clip();
  ctx.transform(ax, ay, bx, by, a.x - ax * o.x - bx * o.y, a.y - ay * o.x - by * o.y);
  const left = Math.max(0, Math.min(o.x, source[j].x) - 2);
  const top = Math.max(0, Math.min(o.y, source[k].y) - 2);
  const width = Math.abs(dx) + 4, height = Math.abs(dy) + 4;
  ctx.drawImage(image, left, top, width, height, left, top, width, height);
  ctx.restore();
}

/**
 * Warp one fixed reference texture from MediaPipe's 33 normalized landmarks.
 * For best results use a person cutout. Keep the image and reference array stable
 * between frames. Coordinates are normalized against each original, uncropped frame.
 * liveAspect fits that frame inside the canvas. mirror reflects the output. fabric
 * (0–1) controls additional shirt/hem displacement in response to wrist elevation and movement near a side seam.
 * referenceFace and liveFace optionally align the head and local facial features using
 * normalized Face Landmarker arrays in the same frames as their respective poses.
 * Leaves existing canvas pixels in place. Returns false on missing body calibration.
 */
export function renderPose(ctx, image, referenceLandmarks, liveLandmarks, options = {}) {
  if (!ctx || !image || !referenceLandmarks || !liveLandmarks) return false;
  const w = image.naturalWidth || image.videoWidth || image.width;
  const h = image.naturalHeight || image.videoHeight || image.height;
  const cw = ctx.canvas.width, ch = ctx.canvas.height;
  if (!(cw > 0 && ch > 0 && w > 0 && h > 0)) return false;
  let binding = bindings.get(image);
  if (binding?.landmarks !== referenceLandmarks || binding.w !== w || binding.h !== h) {
    binding = bind(image, referenceLandmarks, w, h);
    if (!binding) return false;
    bindings.set(image, binding);
  }
  const ar = Number.isFinite(options.liveAspect) && options.liveAspect > 0 ? options.liveAspect : cw / ch;
  const tw = Math.min(cw, ch * ar), th = tw / ar;
  const live = skeleton(liveLandmarks, tw, th, (cw - tw) / 2, (ch - th) / 2);
  const matrices = transforms(binding.ref, live);
  if (!matrices) return false;
  const fabric = Number.isFinite(options.fabric) ? clamp(options.fabric, 0, 1) : 0.65;
  const pull = fabricPull(binding, live, fabric);
  const target = binding.vertices.map(v => deform(v, matrices, pull));
  let source = binding.vertices, triangles = binding.triangles;
  if (options.referenceFace && options.liveFace) {
    const liveFace = faceFrame(options.liveFace, tw, th, (cw - tw) / 2, (ch - th) / 2);
    if (liveFace && binding.faceInput !== options.referenceFace) {
      const ref = faceFrame(options.referenceFace, w, h);
      binding.faceInput = options.referenceFace;
      binding.faceMesh = ref && facialMesh(binding, ref);
    }
    if (liveFace && binding.faceMesh) {
      alignFace(binding.faceMesh, target, liveFace);
      source = binding.faceMesh.source;
      triangles = binding.faceMesh.triangles;
    }
  }
  const depth = ([a, b, c]) => target[a].z + target[b].z + target[c].z;
  triangles.sort((a, b) => depth(b) - depth(a));
  ctx.save();
  if (options.mirror) ctx.transform(-1, 0, 0, 1, cw, 0);
  for (const tri of triangles) drawTriangle(ctx, binding.texture, source, target, tri);
  ctx.restore();
  return true;
}
