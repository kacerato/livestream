import test from 'node:test';
import assert from 'node:assert/strict';
import {applyPhotoMatte} from '../src/matte.js';

test('preserves clothing detail and removes backdrop color at an antialiased edge', () => {
  const width = 15, height = 3;
  const data = new Uint8ClampedArray(width * height * 4);
  const mask = new Uint8ClampedArray(data.length);
  const fg = [180, 70, 35], bg = [60, 130, 200];
  for (let i = 0; i < width * height; i++) {
    const x = i % width;
    const opacity = x < 7 ? 0 : x === 7 ? 0.6 : 1;
    for (let k = 0; k < 3; k++) data[i*4+k] = opacity * fg[k] + (1-opacity) * bg[k];
    data[i*4+3] = 255;
    mask[i*4+3] = 255 * Math.max(0, Math.min(1, (x - 5) / 4));
  }
  applyPhotoMatte({width, height, data}, mask);
  const pixel = x => Array.from(data.slice(x*4, x*4+4));
  assert.equal(pixel(6)[3], 0);
  assert.deepEqual(pixel(8), [...fg, 255]);
  for (let k = 0; k < 3; k++) assert.ok(Math.abs(pixel(7)[k] - fg[k]) < 2);
  assert.ok(Math.abs(pixel(7)[3] - 153) <= 1);
});

test('keeps original transparency on confidently detected fabric', () => {
  const data = Uint8ClampedArray.from([5, 6, 7, 80, 0, 0, 0, 0]);
  applyPhotoMatte({width: 2, height: 1, data}, Uint8ClampedArray.from([0,0,0,255,0,0,0,255]));
  assert.deepEqual(Array.from(data), [5,6,7,80,0,0,0,0]);
});
