import test from 'node:test';
import assert from 'node:assert/strict';
import { renderPose } from '../src/warp.js';
import { referencePose, demoPose } from '../src/demo.js';

function context(width = 600, height = 800) {
  return {
    canvas: { width, height },
    matrices: [], draws: 0, stack: 0,
    save() { this.stack++; },
    restore() { this.stack--; },
    beginPath() {}, closePath() {}, moveTo() {}, lineTo() {}, clip() {},
    transform(...args) { this.matrices.push(args); },
    drawImage() { this.draws++; },
  };
}
const image = { width: 600, height: 800 };

function near(a, b) { return Math.abs(a - b) < 1e-7; }

test('rest pose preserves texture coordinates and balances canvas state', () => {
  const ctx = context();
  assert.equal(renderPose(ctx, image, referencePose, referencePose), true);
  assert.ok(ctx.draws > 0);
  assert.equal(ctx.draws, ctx.matrices.length);
  assert.equal(ctx.stack, 0);
  for (const m of ctx.matrices) {
    assert.ok(m.every((n, i) => near(n, [1, 0, 0, 1, 0, 0][i])));
  }
});

test('letterboxes driver coordinates and mirrors about the center of the output', () => {
  const ctx = context(1200, 800);
  renderPose(ctx, image, referencePose, referencePose, { liveAspect: 0.75, mirror: true });
  assert.deepEqual(ctx.matrices[0], [-1, 0, 0, 1, 1200, 0]);
  for (const m of ctx.matrices.slice(1)) {
    assert.ok(m.every((n, i) => near(n, [1, 0, 0, 1, 300, 0][i])));
  }
});

test('gesture changes sleeve geometry and fabric strength affects the torso', () => {
  const live = demoPose(2);
  const a = context(), b = context();
  assert.ok(renderPose(a, image, referencePose, live, { fabric: 0 }));
  assert.ok(renderPose(b, image, referencePose, live, { fabric: 1 }));
  assert.ok(a.matrices.some(m => Math.abs(m[1]) > 0.2));
  assert.ok(a.matrices.some((m, i) => Math.abs(m[5] - b.matrices[i][5]) > 1));
});

test('falls back for occluded extremities and declines poses without a torso', () => {
  const ctx = context();
  const live = demoPose(1);
  live[15] = { x: NaN, y: Infinity };
  live[16].visibility = 0;
  live[11] = null;
  assert.ok(renderPose(ctx, image, referencePose, live));
  assert.ok(ctx.matrices.every(m => m.every(Number.isFinite)));
  const before = ctx.draws;
  assert.equal(renderPose(ctx, image, referencePose, []), false);
  assert.equal(renderPose(ctx, image, [], live), false);
  assert.equal(ctx.draws, before);
});

test('moving horizontally near one side seam pulls fabric independently of wrist elevation', () => {
  const ref = referencePose.map(p => ({ ...p }));
  const live = ref.map(p => ({ ...p }));
  // Set both wrists to the same elevation above the hip. Only the live wrist
  // moves horizontally within contact distance of the left side of the shirt.
  const seamY = ref[11].y + 0.67 * (ref[23].y - ref[11].y);
  ref[15].y = live[15].y = seamY;
  const seamX = ref[11].x + 0.67 * (ref[23].x - ref[11].x);
  live[15].x = seamX - 0.05;
  const off = context(), on = context();
  renderPose(off, image, ref, live, { fabric: 0 });
  renderPose(on, image, ref, live, { fabric: 1 });
  assert.ok(off.matrices.some((m, i) => Math.abs(m[4] - on.matrices[i][4]) > 2));
  assert.ok(off.matrices.every((m, i) => near(m[5], on.matrices[i][5])));
});
