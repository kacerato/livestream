import test from 'node:test';
import assert from 'node:assert/strict';
import { createSceneCompositor } from '../src/scene.js';

// Match the canvas readback contract: getImageData supplies a fresh snapshot.
function frame(w, h, color) {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data.set([...color(x, y), 255], (y * w + x) * 4);
  return { width: w, height: h, data,
    getContext: () => ({ getImageData: () => ({ data: data.slice() }) }) };
}

function target(width, height) {
  return { canvas: { width, height }, putImageData(image) { this.data = image.data; } };
}

function matte(width, height, blocked) {
  return { width, height, data: Float32Array.from({ length: width * height },
    (_, i) => Number(blocked(i % width, Math.floor(i / width)))) };
}

function rgb(dest, x, y) {
  const i = (y * dest.canvas.width + x) * 4;
  return [...dest.data.slice(i, i + 3)];
}

const person = [245, 0, 5], wall = [22, 94, 164];
const center = (x, y) => x >= 6 && x <= 11 && y >= 6 && y <= 11;
const pattern = (x, y) => [12 + x * 7, (x + y) % 2 * 160, y * 9];

test('first frame fills the person from surroundings while preserving visible details', () => {
  const source = frame(18, 18, (x, y) => center(x, y) ? person : wall);
  const out = target(18, 18);
  assert.equal(createSceneCompositor().drawBackground(out, source, matte(18, 18, center)), true);
  for (let y = 0; y < 18; y++) for (let x = 0; x < 18; x++) assert.deepEqual(rgb(out, x, y), wall);
  const textured = frame(18, 18, (x, y) => center(x, y) ? person : pattern(x, y));
  createSceneCompositor().drawBackground(out, textured, matte(18, 18, center));
  assert.deepEqual(rgb(out, 4, 3), pattern(4, 3));
  assert.notDeepEqual(rgb(out, 9, 9), person);
});

test('background history restores exact previously observed detail and is local to the shot', () => {
  const out = target(18, 18), clean = frame(18, 18, pattern);
  const shot = createSceneCompositor();
  shot.drawBackground(out, clean, matte(18, 18, () => false));
  const source = frame(18, 18, (x, y) => center(x, y) ? person : pattern(x, y));
  shot.drawBackground(out, source, matte(18, 18, center));
  assert.deepEqual(out.data, clean.data);
  createSceneCompositor().drawBackground(out, source, matte(18, 18, center));
  assert.notDeepEqual(rgb(out, 9, 9), pattern(9, 9));
});

test('a captured empty room survives source canvas reuse and fills a masked person exactly', () => {
  const out = target(36, 36), clean = frame(36, 36, (x, y) => pattern(x % 18, y % 18));
  const expected = clean.data.slice();
  const shot = createSceneCompositor();
  assert.equal(shot.setCleanPlate(clean), true);
  clean.data.fill(0);
  const personFrame = frame(36, 36, () => person);
  shot.drawBackground(out, personFrame, matte(12, 12, () => true));
  assert.deepEqual(out.data, expected);
});

test('dilates the matte and preserves sharp background beyond its edge', () => {
  const out = target(18, 18);
  const shot = createSceneCompositor();
  const source = frame(18, 18, (x, y) => center(x, y) || (x === 5 && y === 8) ? person : wall);
  shot.drawBackground(out, source, matte(18, 18, center));
  assert.deepEqual(rgb(out, 5, 8), wall);
  assert.deepEqual(rgb(out, 3, 8), wall);
});

test('missing or mismatched masks leave output unchanged; fully occluded first frame is neutral', () => {
  const source = frame(18, 18, () => person), out = target(18, 18), shot = createSceneCompositor();
  assert.equal(shot.drawBackground(out, source, null), false);
  assert.equal(shot.drawBackground(out, source, { width: 2, height: 2, data: [] }), false);
  assert.equal(out.data, undefined);
  assert.equal(shot.drawBackground(out, source, matte(3, 5, () => true)), true);
  assert.notDeepEqual(rgb(out, 9, 9), person);
  assert.equal(out.data[(9 * 18 + 9) * 4 + 3], 255);
});

test('directional first-frame fill continues rails and the floor seam across a narrower avatar', () => {
  const w = 320, h = 180;
  const ellipse = (x, y) => ((x - 0.55) / 0.18) ** 2 + ((y - 0.57) / 0.35) ** 2;
  const room = frame(w, h, (x, y) => {
    const u = (x + 0.5) / w, v = (y + 0.5) / h;
    const brightness = v > 0.73 ? 145 : 192;
    if (Math.abs(v - 0.53) < 0.008 || Math.abs(u - 0.645) < 0.006) return [37, 42, 49];
    return [brightness + 21 * u, brightness + 19 * v, brightness + 12 * u + 9 * v];
  });
  const mask = matte(128, 128, (x, y) => ellipse((x + 0.5) / 128, (y + 0.5) / 128) < 1);
  function withoutPerson(foreground) {
    const input = frame(w, h, (x, y) => {
      if (ellipse((x + 0.5) / w, (y + 0.5) / h) < 1) return foreground;
      const start = (w * y + x) * 4;
      return room.data.subarray(start, start + 3);
    });
    const out = target(w, h);
    createSceneCompositor().drawBackground(out, input, mask);
    return out.data;
  }

  const result = withoutPerson([252, 0, 199]);
  // The matte must not blend pixels from the source body into the scene.
  assert.deepEqual(result, withoutPerson([0, 255, 0]));
  let error = 0, samples = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const d = ellipse((x + 0.5) / w, (y + 0.5) / h);
    const start = (w * y + x) * 4;
    if (d > 1.6) {
      for (let k = 0; k < 4; k++) assert.equal(result[start + k], room.data[start + k]);
    }
    if (d <= 0.62 || d >= 1) continue;
    // A slimmer replacement leaves this outer part of the source silhouette exposed.
    for (let k = 0; k < 3; k++) {
      error += Math.abs(result[start + k] - room.data[start + k]);
      samples++;
    }
  }
  assert.ok(error / samples < 4, 'the revealed strip should match the room within four levels per channel on average');
});
