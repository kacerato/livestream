import { drawTextureMesh } from './texture-mesh.js';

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
  points[40] = mix(points[17], points[19]) || points[19] || points[17] || points[21];
  points[41] = mix(points[18], points[20]) || points[20] || points[18] || points[22];
  return points;
}

// Each segment owns a softly blended region of the image. The optional parent
// carries a segment forward when, for example, a wrist drops out of the frame.
const bones = [
  { ends: [34, 33], radius: 0.35 }, { ends: [36, 37], radius: 0.23 },
  { ends: [38, 39], radius: 0.23 }, { ends: [11, 12], radius: 0.22 },
  { ends: [23, 24], radius: 0.24 }, { ends: [33, 35], radius: 0.42 },
  { ends: [11, 13], radius: 0.18 }, { ends: [13, 15], radius: 0.15, parent: 6 },
  { ends: [15, 40], radius: 0.16, parent: 7, tips: [17, 19, 21] },
  { ends: [12, 14], radius: 0.18 }, { ends: [14, 16], radius: 0.15, parent: 9 },
  { ends: [16, 41], radius: 0.16, parent: 10, tips: [18, 20, 22] },
  { ends: [23, 25], radius: 0.25 }, { ends: [25, 27], radius: 0.18, parent: 12 },
  { ends: [27, 31], radius: 0.18, parent: 13, tips: [29, 31] },
  { ends: [24, 26], radius: 0.25 }, { ends: [26, 28], radius: 0.18, parent: 15 },
  { ends: [28, 32], radius: 0.18, parent: 16, tips: [30, 32] },
];

// Parent bone, child bone, proximal landmark, hinge, distal landmark, blend
// radius in shoulder spans. At the roots the collarbone/pelvis starts at its midpoint.
const hinges = [
  [3, 6, 33, 11, 13, 0.235], [3, 9, 33, 12, 14, 0.235],
  [4, 12, 34, 23, 25, 0.54], [4, 15, 34, 24, 26, 0.54],
  [6, 7, 11, 13, 15, 0.22], [7, 8, 13, 15, 40, 0.13],
  [9, 10, 12, 14, 16, 0.22], [10, 11, 14, 16, 41, 0.13],
  [12, 13, 23, 25, 27, 0.25], [13, 14, 25, 27, 31, 0.17],
  [15, 16, 24, 26, 28, 0.25], [16, 17, 26, 28, 32, 0.17],
];

function smooth(t) {
  const x = clamp(t, 0, 1);
  return x * x * (3 - 2 * x);
}

function jointRegions(ref, width) {
  const regions = [];
  for (const [parent, child, a, j, b, r] of hinges) {
    if (!ref[a] || !ref[j] || !ref[b]) continue;
    const pa = length(ref[a], ref[j]), pb = length(ref[b], ref[j]);
    if (pa < 0.5 || pb < 0.5) continue;
    const sx = (ref[j].x - ref[a].x) / pa, sy = (ref[j].y - ref[a].y) / pa;
    let tx = sx + (ref[b].x - ref[j].x) / pb;
    let ty = sy + (ref[b].y - ref[j].y) / pb;
    const norm = Math.hypot(tx, ty);
    if (norm < 0.12) { tx = sx; ty = sy; } else { tx /= norm; ty /= norm; }
    regions.push({ parent, child, joint: ref[j], tx, ty, radius: Math.min(width * r, pa * (parent <= 4 ? 1.3 : 0.56), pb * (parent <= 4 ? 0.87 : 0.56)) });
  }
  return regions;
}

function sourceBones(ref, bodyWidth) {
  return bones.flatMap(({ ends: [a, b], radius }, i) => {
    if (!ref[a] || !ref[b]) return [];
    const start = ref[a], dx = ref[b].x - start.x, dy = ref[b].y - start.y;
    return [{ i, start, dx, dy, dz: ref[b].z - start.z,
      invLength2: 1 / (dx * dx + dy * dy || 1), invRadius2: 1 / (radius * bodyWidth) ** 2 }];
  });
}

function locate(x, y, bone) {
  const dx = x - bone.start.x, dy = y - bone.start.y;
  const t = clamp((dx * bone.dx + dy * bone.dy) * bone.invLength2, 0, 1);
  const d = ((dx - t * bone.dx) ** 2 + (dy - t * bone.dy) ** 2) * bone.invRadius2;
  const z = bone.start.z + t * bone.dz;
  // Break close, overlapping capsule assignments in favor of the foreground
  // surface in the reference, without attracting distant pixels to the hands.
  const score = d + clamp(z, -1, 1) * 0.35 / (1 + d);
  return { t, d, score };
}

function ownerAt(x, y, segments) {
  let score = Infinity, owner = 0;
  for (const bone of segments) {
    const hit = locate(x, y, bone);
    if (score > hit.score) {
      score = hit.score;
      owner = bone.i;
    }
  }
  return owner;
}

function pelvisFrame(ref, width) {
  if (!ref[33] || !ref[34] || !ref[25] || !ref[26]) return null;
  const dy = length(ref[33], ref[34]), dx = length(ref[23], ref[24]);
  if (Math.min(dx, dy) < 1) return null;
  const downX = (ref[34].x - ref[33].x) / dy, downY = (ref[34].y - ref[33].y) / dy;
  for (const [hip, knee] of [[23, 25], [24, 26]]) {
    const leg = length(ref[hip], ref[knee]);
    if ((ref[knee].x - ref[hip].x) * downX + (ref[knee].y - ref[hip].y) * downY < 0.42 * leg) return null;
  }
  return { center: ref[34], left: ref[23], right: ref[24], width, downX, downY,
    acrossX: (ref[23].x - ref[24].x) / dx, acrossY: (ref[23].y - ref[24].y) / dx };
}

function pelvicBlend(x, y, pelvis) {
  const { center, downX, downY, acrossX, acrossY, width } = pelvis;
  const px = (x - center.x) / width, py = (y - center.y) / width;
  const down = px * downX + py * downY, across = px * acrossX + py * acrossY;
  if (down < -0.37 || down >= 1.15 || Math.abs(across) > 0.83) return null;
  // The upper trousers stay connected over the pelvis. The blend between
  // thighs narrows continuously to the inseam and ends before the knees.
  const band = Math.max(0.008, 0.38 * (1 - smooth((down - 0.2) / 0.75)));
  const side = smooth(0.5 + across / (2 * band));
  const flex = smooth((down + 0.27) / 1.05);
  return { side, flex, left: pelvis.left, right: pelvis.right };
}

function bindPoint(x, y, owner, segments, regions, seams, bodyWidth, pelvis) {
  let nearest = null, dist = 1.5;
  for (const region of regions) {
    // The visible trunk forms one continuous surface under a lifted arm.
    // Apply root rotation to the sleeve/leg chart only.
    const matchesParent = owner >= 6 && owner === region.parent;
    if (!matchesParent && owner !== region.child) continue;
    const ratio = Math.hypot(x - region.joint.x, y - region.joint.y) / region.radius;
    if (ratio < dist) {
      nearest = region;
      dist = ratio;
    }
  }
  let influences, pivot;
  if (nearest) {
    const { parent, child, tx, ty, joint, radius } = nearest;
    // Both parts meet at the same point. Vary the joint angle across the bend
    // and stay on this anatomical chain even if another limb touches it.
    let blend = smooth(0.5 + ((x - joint.x) * tx + (y - joint.y) * ty) / (2 * radius));
    const edge = smooth((dist - 0.9) / 0.6);
    blend += ((owner === child ? 1 : 0) - blend) * edge;
    influences = [{ i: parent, w: 1 - blend }, { i: child, w: blend }];
    pivot = joint;
  } else if (owner <= 5) {
    influences = segments.filter(bone => bone.i <= 5).map(bone => ({
      i: bone.i, w: 1 / (0.16 + locate(x, y, bone).d) ** 2,
    }));
    const total = influences.reduce((sum, item) => sum + item.w, 0);
    for (const inf of influences) inf.w /= total;
  } else {
    influences = [{ i: owner, w: 1 }];
  }
  for (const inf of influences) inf.t = locate(x, y, segments.find(s => s.i === inf.i)).t;
  const seamWeights = seams.map(seam => seam
    ? Math.max(0, 1 - Math.hypot(x - seam.x, y - seam.y) / bodyWidth) ** 2 : 0);
  const garment = pelvis && (owner <= 4 || owner === 12 || owner === 15)
    ? pelvicBlend(x, y, pelvis) : null;
  return { x, y, influences, pivot, seamWeights, garment };
}

// Grow centerline labels through connected foreground, with a higher traversal
// cost across color edges. A nearby hand cannot borrow a strip of pants through
// transparent space, even when they almost touch in the reference.
function anatomicalMap(image, w, h, segments) {
  const factor = Math.min(1, 360 / Math.max(w, h));
  const cols = Math.ceil(w * factor), rows = Math.ceil(h * factor);
  const rgba = occupancy(image, cols, rows);
  if (!rgba) return null;
  const count = cols * rows, labels = new Int8Array(count).fill(-1);
  const costs = new Float32Array(count).fill(Infinity);
  const radii = [];
  for (const bone of segments) radii[bone.i] = Math.sqrt(bone.invRadius2);
  // Bucketed shortest paths: edge lengths are positive integer costs.
  const buckets = [];
  let last = 0;
  const queue = (p, cost, bone) => {
    labels[p] = bone;
    costs[p] = cost;
    (buckets[cost] ??= []).push(p);
    last = Math.max(last, cost);
  };
  for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
    const p = y * cols + x;
    if (rgba[p * 4 + 3] < 48) continue;
    const px = (x + 0.5) * w / cols, py = (y + 0.5) * h / rows;
    let best = Infinity, owner = -1;
    for (const bone of segments) {
      const hit = locate(px, py, bone);
      if (hit.d < 0.14 && hit.score < best) { best = hit.score; owner = bone.i; }
    }
    if (owner >= 0) queue(p, Math.round(16 * Math.max(0, best)), owner);
  }
  const neighbors = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  for (let cost = 0; cost <= last; cost++) {
    for (const p of buckets[cost] || []) {
      if (cost !== costs[p]) continue;
      const x = p % cols, y = Math.floor(p / cols), owner = labels[p];
      for (const [dx, dy] of neighbors) {
        const xx = x + dx, yy = y + dy;
        if (xx < 0 || xx >= cols || yy < 0 || yy >= rows) continue;
        const q = yy * cols + xx;
        if (rgba[q * 4 + 3] < 48) continue;
        let contrast = 0;
        for (let k = 0; k < 3; k++) contrast += Math.abs(rgba[4 * p + k] - rgba[4 * q + k]);
        const step = Math.max(1, Math.round((2 + contrast * 0.08) * w / cols * radii[owner] * 28));
        if (cost + step < costs[q]) queue(q, cost + step, owner);
      }
    }
  }
  const at = (x, y) => {
    const col = clamp(Math.floor(x * cols / w), 0, cols - 1);
    const row = clamp(Math.floor(y * rows / h), 0, rows - 1);
    const index = row * cols + col;
    if (labels[index] >= 0) return labels[index];
    // Allow triangles straddling the silhouette to inherit the adjacent visible
    // surface. Their centers often lie in a thin transparent gap between parts.
    let distance = 10, nearest = -1;
    for (let yy = Math.max(0, row - 3); yy <= Math.min(rows - 1, row + 3); yy++) {
      for (let xx = Math.max(0, col - 3); xx <= Math.min(cols - 1, col + 3); xx++) {
        const d = (xx - col) ** 2 + (yy - row) ** 2, part = labels[yy * cols + xx];
        if (part >= 0 && d < distance) { nearest = part; distance = d; }
      }
    }
    return nearest;
  };
  return { at, cols, rows, labels, rgba };
}

const family = bone => bone < 6 ? 0 : 1 + Math.floor((bone - 6) / 3);

// Use pixel masks in a common atlas instead of cutting the texture at triangle
// edges. Each chart can move independently without leaving triangular notches.
function makeAtlas(image, map, width, height, pelvis, padding) {
  if (!map) return null;
  const { cols, rows, labels, rgba } = map;
  const charts = [];
  for (let part = 0; part < 5; part++) {
    const mask = new OffscreenCanvas(cols, rows);
    const ctx = mask.getContext('2d');
    const matte = ctx.createImageData(cols, rows);
    const coverage = new Uint8Array(cols * rows);
    let minCol = cols, maxCol = -1, minRow = rows, maxRow = -1;
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) {
        let selected = 0, total = 0;
        for (let j = Math.max(0, y - 1); j <= Math.min(rows - 1, y + 1); j++) {
          for (let i = Math.max(0, x - 1); i <= Math.min(cols - 1, x + 1); i++) {
            const index = j * cols + i;
            if (labels[index] < 0) continue;
            const weight = (x === i ? 2 : 1) * (y === j ? 2 : 1) * rgba[4 * index + 3];
            if (family(labels[index]) === part) selected += weight;
            total += weight;
          }
        }
        const index = y * cols + x;
        const owner = labels[index];
        // The pelvis continues underneath both upper legs. Preserve that shared
        // piece of fabric so separating the thighs does not uncover a V-shaped gap.
        if (part === 0 && pelvis && (owner === 12 || owner === 15)) {
          const px = ((x + 0.5) * width / cols - pelvis.center.x) / pelvis.width;
          const py = ((y + 0.5) * height / rows - pelvis.center.y) / pelvis.width;
          const along = px * pelvis.downX + py * pelvis.downY;
          const across = Math.abs(px * pelvis.acrossX + py * pelvis.acrossY);
          const overlap = smooth((1 - along) / 0.27) * smooth((0.84 - across) / 0.15);
          selected = Math.max(selected, total * overlap);
        }
        if (!selected) continue;
        // A narrow feathered overlap preserves the original alpha on rest seams.
        const alpha = Math.round(255 * smooth((selected / total - 0.15) / 0.42));
        if (!alpha) continue;
        coverage[index] = alpha;
        matte.data[4 * index + 3] = alpha;
        minCol = Math.min(minCol, x);
        maxCol = Math.max(maxCol, x);
        minRow = Math.min(minRow, y);
        maxRow = Math.max(maxRow, y);
      }
    }
    if (maxCol < 0) continue;
    ctx.putImageData(matte, 0, 0);
    const left = Math.max(0, Math.floor((minCol - 1) * width / cols));
    const right = Math.min(width, Math.ceil((maxCol + 2) * width / cols));
    const top = Math.max(0, Math.floor((minRow - 1) * height / rows));
    const bottom = Math.min(height, Math.ceil((maxRow + 2) * height / rows));
    charts.push({ part, mask, coverage, left, top, width: right - left, height: bottom - top });
  }
  if (!charts.length) return null;
  const packWidth = Math.max(32, 2 * Math.max(...charts.map(chart => chart.width + 2 * padding)));
  let u = 0, v = 0, rowHeight = 0;
  for (const chart of charts) {
    if (u + chart.width + 2 * padding > packWidth) {
      u = 0;
      v += rowHeight;
      rowHeight = 0;
    }
    chart.u = u + padding;
    chart.v = v + padding;
    u += chart.width + 2 * padding;
    rowHeight = Math.max(rowHeight, chart.height + 2 * padding);
  }
  const texture = new OffscreenCanvas(packWidth, v + rowHeight);
  const ctx = texture.getContext('2d');
  const offsets = [];
  for (const chart of charts) {
    const { left, top, u, v, mask } = chart;
    offsets[chart.part] = { x: u - left, y: v - top };
    ctx.save();
    ctx.beginPath();
    ctx.rect(u, v, chart.width, chart.height);
    ctx.clip();
    ctx.drawImage(image, left, top, chart.width, chart.height, u, v, chart.width, chart.height);
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(mask, u - left, v - top, width, height);
    ctx.restore();
  }
  function touches(chart, left, top, right, bottom) {
    const minCol = clamp(Math.floor(left * cols / width) - 1, 0, cols - 1);
    const maxCol = clamp(Math.ceil(right * cols / width) + 1, 0, cols - 1);
    const minRow = clamp(Math.floor(top * rows / height) - 1, 0, rows - 1);
    const maxRow = clamp(Math.ceil(bottom * rows / height) + 1, 0, rows - 1);
    for (let y = minRow; y <= maxRow; y++) {
      for (let x = minCol; x <= maxCol; x++) {
        if (chart.coverage[y * cols + x]) return true;
      }
    }
    return false;
  }
  return { texture, charts, touches, offsets };
}

function textureCoordinates(points, atlas) {
  if (!atlas) return points;
  return points.map(point => {
    const offset = atlas.offsets[point.part];
    return { x: point.x + offset.x, y: point.y + offset.y };
  });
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
  const vertices = [], triangles = [], vertexCache = new Map();
  const seams = [mix(ref[11], ref[23], 0.67), mix(ref[12], ref[24], 0.67)];
  const segments = sourceBones(ref, bodyWidth), regions = jointRegions(ref, bodyWidth);
  const pelvis = pelvisFrame(ref, bodyWidth);
  const dx = w / cols, dy = h / rows;
  const surface = anatomicalMap(texture, w, h, segments);
  const atlas = makeAtlas(texture, surface, w, h, pelvis, Math.ceil(Math.max(dx, dy)) + 4);
  const byPart = Array.from({ length: 5 }, (_, part) => segments.filter(b => family(b.i) === part));
  const label = (x, y) => {
    const part = surface ? surface.at(x, y) : -1;
    return part < 0 ? ownerAt(x, y, segments) : part;
  };

  // Independent source charts prevent a triangle joining the left/right legs
  // or pulling a hand across the torso. Adjacent charts share hinge kinematics.
  function addTriangle(grid, owner) {
    const triangle = [];
    for (const [gx, gy] of grid) {
      const key = (gy * (3 * cols + 1) + gx) * bones.length + owner;
      if (!vertexCache.has(key)) {
        vertexCache.set(key, vertices.length);
        const vertex = bindPoint(gx * dx / 3, gy * dy / 3, owner, segments, regions, seams, bodyWidth, pelvis);
        vertex.part = family(owner);
        vertices.push(vertex);
      }
      triangle.push(vertexCache.get(key));
    }
    triangles.push(triangle);
  }
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      if (alpha) {
        let occupied = false;
        for (let j = Math.max(0, row - 1); j <= Math.min(rows - 1, row + 1) && !occupied; j++) {
          for (let i = Math.max(0, col - 1); i <= Math.min(cols - 1, col + 1); i++) {
            if (alpha[4 * (j * cols + i) + 3]) { occupied = true; break; }
          }
        }
        if (!occupied) continue;
      }
      const cx = (col + 0.5) * dx, cy = (row + 0.5) * dy;
      const owner = label(cx, cy);
      const nearJoint = regions.some(({ joint, radius }) =>
        Math.hypot(cx - joint.x, cy - joint.y) < radius + 0.65 * Math.max(dx, dy));
      // Resolve small hands, feet, hinges and the cut between neighboring limbs.
      const changesPart = [[-0.48, -0.48], [0.48, -0.48], [-0.48, 0.48], [0.48, 0.48]].some(([u, v]) => {
        const other = label(cx + dx * u, cy + dy * v);
        return owner !== other && (owner >= 6 || other >= 6);
      });
      const fine = nearJoint || changesPart;
      const stride = fine ? 1 : 3;
      const charts = atlas && atlas.charts.filter(chart =>
        atlas.touches(chart, col * dx, row * dy, (col + 1) * dx, (row + 1) * dy));
      for (let j = 0; j < 3; j += stride) {
        for (let i = 0; i < 3; i += stride) {
          const gx = 3 * col + i, gy = 3 * row + j;
          for (const [ox, oy, sign] of [[gx, gy, 1], [gx + stride, gy + stride, -1]]) {
            const step = sign * stride;
            const x = (ox + step / 3) * dx / 3, y = (oy + step / 3) * dy / 3;
            const grid = [[ox, oy], [ox + step, oy], [ox, oy + step]];
            if (charts) {
              for (const c of charts) addTriangle(grid, ownerAt(x, y, byPart[c.part]));
            } else addTriangle(grid, label(x, y));
          }
        }
      }
    }
  }
  return { landmarks, w, h, ref, vertices, triangles, texture: atlas?.texture || texture,
    drawVertices: textureCoordinates(vertices, atlas), atlas };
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

// Recover an extremity's in-plane orientation from all visible rays out of
// the wrist or ankle. Foreshortened fingertip/toe measurements must not turn
// the entire palm or shoe into a line.
function extremity(ref, live, root, tips, scale) {
  if (!ref[root] || !live[root]) return null;
  let dot = 0, cross = 0, norm = 0;
  for (const i of tips) {
    if (!ref[i] || !live[i]) continue;
    const x = ref[i].x - ref[root].x, y = ref[i].y - ref[root].y;
    const u = live[i].x - live[root].x, v = live[i].y - live[root].y;
    dot += x * u + y * v;
    cross += x * v - y * u;
    norm += x * x + y * y;
  }
  const mag = Math.hypot(dot, cross);
  if (mag < 0.035 * norm * scale || norm < 1 || !mag) return null;
  const size = scale * clamp(mag / (norm * scale), 0.78, 1.22);
  const c = dot / mag * size, s = cross / mag * size;
  const p = ref[root], q = live[root];
  return { a00: c, a01: -s, a10: s, a11: c,
    dx: q.x - c * p.x + s * p.y, dy: q.y - s * p.x - c * p.y, z: q.z };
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
  for (const { ends: [a, b], parent, tips } of bones) {
    let m;
    if (tips) m = extremity(ref, live, a, tips, scale);
    else if (ref[a] && ref[b] && live[a] && live[b]) m = affine(ref[a], ref[b], live[a], live[b], scale);
    if (!m) {
      m = result[parent] || global;
      const anchor = ref[a] && live[a] ? a : b;
      if (ref[anchor] && live[anchor]) {
        const r = ref[anchor], l = live[anchor];
        m = { ...m, dx: l.x - m.a00 * r.x - m.a01 * r.y,
          dy: l.y - m.a10 * r.x - m.a11 * r.y, z: l.z };
      }
    }
    // M = R * S (polar decomposition). Blend rotation and stretch
    // independently at hinges; averaging rotation matrices shrinks a bent joint.
    const angle = Math.atan2(m.a10 - m.a01, m.a00 + m.a11);
    const co = Math.cos(angle), si = Math.sin(angle);
    result.push({ ...m, angle, z0: live[a]?.z ?? m.z, z1: live[b]?.z ?? m.z,
      s00: co * m.a00 + si * m.a10, s01: co * m.a01 + si * m.a11,
      s10: -si * m.a00 + co * m.a10, s11: -si * m.a01 + co * m.a11 });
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

function bendOffset(dx, dy, a, b, t) {
  let turn = b.angle - a.angle;
  if (turn > Math.PI) turn -= 2 * Math.PI;
  if (turn < -Math.PI) turn += 2 * Math.PI;
  const angle = a.angle + t * turn, u = 1 - t;
  const sx = (u * a.s00 + t * b.s00) * dx + (u * a.s01 + t * b.s01) * dy;
  const sy = (u * a.s10 + t * b.s10) * dx + (u * a.s11 + t * b.s11) * dy;
  const co = Math.cos(angle), si = Math.sin(angle);
  return { x: co * sx - si * sy, y: si * sx + co * sy };
}

function deform(v, matrices, pull) {
  let x = 0, y = 0, z = 0, tug = 0, torsoWeight = 0;
  const anchor = v.pivot || v;
  for (const inf of v.influences) {
    const m = matrices[inf.i], w = inf.w;
    x += w * (m.a00 * anchor.x + m.a01 * anchor.y + m.dx);
    y += w * (m.a10 * anchor.x + m.a11 * anchor.y + m.dy);
    z += w * (m.z0 + inf.t * (m.z1 - m.z0));
    if (pull && inf.i <= 4) {
      torsoWeight += w;
      const side = inf.i === 1 ? pull.left : inf.i === 2 ? pull.right : (pull.left + pull.right) / 2;
      tug += w * side * (inf.i === 3 ? 0.3 : 1);
    }
  }
  if (v.pivot) {
    const [parent, child] = v.influences, a = matrices[parent.i], b = matrices[child.i];
    const offset = bendOffset(v.x - anchor.x, v.y - anchor.y, a, b, child.w);
    x += offset.x;
    y += offset.y;
  }
  if (v.garment) {
    const { side, flex, left, right } = v.garment, base = matrices[4];
    x = 0; y = 0;
    for (const [root, thigh, weight] of [[left, matrices[12], side], [right, matrices[15], 1 - side]]) {
      if (!weight) continue;
      const offset = bendOffset(v.x - root.x, v.y - root.y, base, thigh, flex);
      x += weight * (base.a00 * root.x + base.a01 * root.y + base.dx + offset.x);
      y += weight * (base.a10 * root.x + base.a11 * root.y + base.dy + offset.y);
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
        const point = { x: a.x + dx * u / n, y: a.y + dy * v / n, part: a.part };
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
  return { source, drawSource: textureCoordinates(source, binding.atlas), triangles, subdivisions, influences, face };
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
  let source = binding.drawVertices, triangles = binding.triangles;
  if (options.referenceFace && options.liveFace) {
    const liveFace = faceFrame(options.liveFace, tw, th, (cw - tw) / 2, (ch - th) / 2);
    if (liveFace && binding.faceInput !== options.referenceFace) {
      const ref = faceFrame(options.referenceFace, w, h);
      binding.faceInput = options.referenceFace;
      binding.faceMesh = ref && facialMesh(binding, ref);
    }
    if (liveFace && binding.faceMesh) {
      alignFace(binding.faceMesh, target, liveFace);
      source = binding.faceMesh.drawSource;
      triangles = binding.faceMesh.triangles;
    }
  }
  const depth = ([a, b, c]) => target[a].z + target[b].z + target[c].z;
  triangles.sort((a, b) => depth(b) - depth(a));
  ctx.save();
  if (options.mirror) ctx.transform(-1, 0, 0, 1, cw, 0);
  if (options.batch === false || !drawTextureMesh(ctx, binding.texture, source, target, triangles)) {
    for (const tri of triangles) drawTriangle(ctx, binding.texture, source, target, tri);
  }
  ctx.restore();
  return true;
}
