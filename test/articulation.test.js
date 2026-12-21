import assert from 'node:assert/strict';
import test from 'node:test';
import { renderPose } from '../src/warp.js';
import { referencePose } from '../src/demo.js';

const image = { width: 600, height: 800 };
const point = (x, y) => ({ x: x / image.width, y: y / image.height, z: 0, visibility: 1, presence: 1 });
const pixels = p => [p.x * image.width, p.y * image.height];

// Sample the actual affine triangle covering a source texel, including its
// anatomical chart and skinning weights, via the ordinary Canvas 2D entry point.
function sample(ref, live, px, py) {
  let path, result, matrix;
  const ctx = {
    canvas: image, save() {}, restore() {}, closePath() {}, clip() {},
    beginPath() { path = []; },
    moveTo(x, y) { path.push([x, y]); },
    lineTo(x, y) { path.push([x, y]); },
    transform(...args) { matrix = args; },
    drawImage(_, x, y, w, h) {
      if (px < x || py < y || px >= x + w || py >= y + h) return;
      const [a, b, c, d, tx, ty] = matrix;
      const outX = a * px + c * py + tx, outY = b * px + d * py + ty;
      const edges = path.map(([x0, y0], i) => {
        const [x1, y1] = path[(i + 1) % 3];
        return (x1 - x0) * (outY - y0) - (y1 - y0) * (outX - x0);
      });
      if (edges.every(v => v >= 0) || edges.every(v => v <= 0)) {
        result = { x: outX, y: outY, area: Math.abs(a * d - b * c) };
      }
    },
  };
  assert.ok(renderPose(ctx, image, ref, live, { fabric: 0, batch: false }));
  assert.ok(result, 'texel must belong to a drawn triangle');
  return result;
}

test('a sharply bent elbow keeps the radius of the outside sleeve', () => {
  const ref = referencePose, live = ref.map(p => ({ ...p }));
  const [cx, cy] = pixels(ref[13]);
  const angle = 145 * Math.PI / 180, cs = Math.cos(angle), sn = Math.sin(angle);
  for (const i of [15, 17, 19, 21]) {
    const [x, y] = pixels(ref[i]), dx = x - cx, dy = y - cy;
    live[i] = point(cx + dx * cs - dy * sn, cy + dx * sn + dy * cs);
  }
  const p = sample(ref, live, cx + 10, cy - 6);
  const ratio = Math.hypot(p.x - cx, p.y - cy) / Math.hypot(10, 6);
  assert.ok(ratio > 0.9 && ratio < 1.1, `retained sleeve radius: ${ratio}`);
});

test('a foreshortened palm or shoe keeps surface area when tips project near its root', () => {
  for (const [root, tips, x, y] of [[15, [17, 19, 21], 474, 424], [27, [29, 31], 398, 740]]) {
    const ref = referencePose, live = ref.map(p => ({ ...p }));
    const [cx, cy] = pixels(ref[root]);
    for (const i of tips) {
      const [tx, ty] = pixels(ref[i]);
      live[i] = point(cx + 0.08 * (tx - cx), cy + 0.08 * (ty - cy));
    }
    const p = sample(ref, live, x, y);
    assert.ok(p.area > 0.58 && p.area < 1.5, `root ${root}, projected area: ${p.area}`);
  }
});

test('a hand beside the opposite knee can rise without pulling the trouser fabric along', () => {
  const ref = referencePose.map(p => ({ ...p }));
  const [startX, startY] = pixels(ref[16]);
  for (const i of [16, 18, 20, 22]) {
    const [x, y] = pixels(ref[i]);
    ref[i] = point(375 + x - startX, 570 + y - startY);
  }
  const live = ref.map(p => ({ ...p }));
  for (const i of [16, 18, 20, 22]) {
    const [x, y] = pixels(ref[i]);
    live[i] = point(x - 140, y - 340);
  }
  const p = sample(ref, live, 354, 564);
  assert.ok(Math.hypot(p.x - 354, p.y - 564) < 2, 'stationary knee moved with opposite hand');
});
