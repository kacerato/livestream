import test from 'node:test';
import assert from 'node:assert/strict';
import { renderPose } from '../src/warp.js';
import { referencePose } from '../src/demo.js';

const image = { width: 600, height: 800 };
const identity = [1, 0, 0, 1, 0, 0];

// Match the face in the bundled full-body figure, including separate upper/lower lids and lips.
function makeFace() {
  const face = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.15 }));
  const coords = {
    234: [266, 119], 454: [334, 119], 10: [300, 85], 152: [300, 164],
    1: [300, 131], 168: [300, 119], 61: [290, 144], 291: [308, 144],
    0: [300, 141], 13: [300, 144], 14: [300, 146], 17: [300, 149],
    33: [274, 121], 133: [289, 121], 159: [282, 119], 145: [282, 123],
    362: [311, 121], 263: [326, 121], 386: [318, 119], 374: [318, 123],
    70: [276, 114], 105: [288, 111], 334: [311, 111], 300: [326, 114],
    172: [278, 148], 397: [322, 148],
  };
  for (const [i, [x, y]] of Object.entries(coords)) face[i] = { x: x / 600, y: y / 800 };
  return face;
}

function draw(options) {
  const triangles = [];
  let matrix;
  const ctx = { canvas: image, save() {}, restore() {}, beginPath() {}, closePath() {},
    moveTo() {}, lineTo() {}, clip() {}, transform(...args) { matrix = args; },
    drawImage(_, x, y, w, h) { triangles.push({ matrix, x: x + w / 2, y: y + h / 2 }); } };
  assert.equal(renderPose(ctx, image, referencePose, referencePose, options), true);
  return triangles;
}

function near(matrix, expected, tolerance = 1e-7) {
  return matrix.every((value, i) => Math.abs(value - expected[i]) < tolerance);
}

test('a matching face and pose preserve the reference texture across refined triangles', () => {
  const face = makeFace();
  const output = draw({ referenceFace: face, liveFace: face });
  assert.ok(output.length > draw({}).length);
  assert.ok(output.every(tri => near(tri.matrix, identity)));
});

test('opening the mouth and blinking move their own mesh regions and preserve the body', () => {
  for (const [indices, cx, cy] of [[[14, 17], 300, 147], [[386], 318, 120]]) {
    const ref = makeFace(), live = makeFace();
    for (const i of indices) live[i].y += 0.007;
    const output = draw({ referenceFace: ref, liveFace: live });
    const feature = output.filter(tri => Math.hypot(tri.x - cx, tri.y - cy) < 7);
    assert.ok(feature.some(({ matrix: [a, b, c, d, tx, ty], x, y }) =>
      Math.hypot(a * x + c * y + tx - x, b * x + d * y + ty - y) > 1));
    const torso = output.filter(tri => tri.y > 230);
    assert.ok(torso.length > 0 && torso.every(tri => near(tri.matrix, identity)));
  }
});

test('head tilt follows the face and blends out before the torso', () => {
  const ref = makeFace(), theta = 0.15;
  const c = Math.cos(theta), s = Math.sin(theta);
  const live = ref.map(p => {
    const dx = p.x * 600 - 300, dy = p.y * 800 - 120;
    return { x: (300 + c * dx - s * dy) / 600, y: (120 + s * dx + c * dy) / 800 };
  });
  const output = draw({ referenceFace: ref, liveFace: live });
  const core = output.filter(tri => Math.hypot(tri.x - 300, tri.y - 125) < 12);
  assert.ok(core.length > 0 && core.every(({ matrix }) => near(matrix.slice(0, 4), [c, s, -s, c])));
  assert.ok(output.filter(tri => tri.y > 230).every(tri => near(tri.matrix, identity)));
});

test('missing or malformed face data renders exactly the body-only mesh', () => {
  const face = makeFace(), corrupt = makeFace();
  corrupt[13].x = NaN;
  const base = draw({});
  for (const options of [{ referenceFace: face }, { liveFace: face },
    { liveFace: corrupt, referenceFace: face }, { liveFace: face, referenceFace: corrupt },
    { liveFace: [], referenceFace: face }]) {
    assert.deepEqual(draw(options), base);
  }
});
