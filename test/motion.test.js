import test from 'node:test'
import assert from 'node:assert/strict'
import { createMotionFilter } from '../src/motion.js'
import { referencePose } from '../src/demo.js'

const width = 960, height = 720
const mask = { width: 1, height: 1, data: Float32Array.of(1) }
function sample(wristPixels, facePixels = wristPixels, visibility = 1) {
  const landmarks = referencePose.slice()
  landmarks[15] = { ...landmarks[15], x: landmarks[15].x + wristPixels / width, visibility }
  return { landmarks, mask, face: [{ x: 0.5 + facePixels / width, y: 0.2, z: 0 }] }
}

test('steady-state RMS jitter falls while a fast gesture reaches its new location on the first frame', t => {
  for (const fps of [15, 30, 60]) {
    const filter = createMotionFilter()
    let bodyError = 0, faceError = 0
    // Deterministic ±2 pixel body jitter and ±1.2 pixel facial jitter.
    for (let i = 0; i < 100; i++) {
      const noise = i % 2 ? 2 : -2
      const result = filter.update(sample(noise, noise * 0.6), i * 1000 / fps, width, height)
      assert.equal(result.mask, mask)
      if (i < 20) continue
      bodyError += ((result.landmarks[15].x - referencePose[15].x) * width) ** 2
      faceError += ((result.face[0].x - 0.5) * width) ** 2
    }
    const wristRms = Math.sqrt(bodyError / 80), faceRms = Math.sqrt(faceError / 80)
    assert.ok(wristRms < 1.2 && faceRms < 0.75)
    const moved = sample(24, 18)
    const output = filter.update(moved, 100 * 1000 / fps, width, height)
    const wristLag = Math.abs(output.landmarks[15].x - moved.landmarks[15].x) * width
    const faceLag = Math.abs(output.face[0].x - moved.face[0].x) * width
    assert.ok(wristLag < 2 && faceLag < 1.4)
    t.diagnostic(`${fps} fps: wrist/face RMS ${wristRms.toFixed(2)}/${faceRms.toFixed(2)} px, step lag ${wristLag.toFixed(2)}/${faceLag.toFixed(2)} px`)
  }
})

test('new clips, seeks, gaps, disappearance and subject jumps start from the current detection', () => {
  const filter = createMotionFilter()
  const update = (result, time) => filter.update(result, time, width, height)
  const first = sample(0), other = sample(3)
  update(first, 50)
  update(null, 70)
  assert.equal(update(other, 90).landmarks, other.landmarks)
  assert.equal(update(first, 10).landmarks, first.landmarks)
  assert.equal(update(other, 900).landmarks, other.landmarks)
  const jumper = { ...first, landmarks: first.landmarks.map(p => ({ ...p, x: p.x + 0.3 })) }
  assert.equal(update(jumper, 940).landmarks, jumper.landmarks)
  filter.reset()
  assert.equal(update(other, 980).landmarks, other.landmarks)
  const newSize = filter.update(first, 1000, 640, 720)
  assert.equal(newSize.landmarks, first.landmarks)
})

test('occluded landmarks and a missing face start fresh on reacquisition', () => {
  const filter = createMotionFilter()
  const update = (result, time) => filter.update(result, time, width, height)
  update(sample(0), 0)
  const occluded = { ...sample(-5, 0, 0.15), face: null }
  const hidden = update(occluded, 33)
  assert.equal(hidden.landmarks[15], occluded.landmarks[15])
  assert.equal(hidden.face, null)
  const returned = sample(2)
  const next = update(returned, 66)
  assert.equal(next.face, returned.face)
  assert.equal(next.landmarks[15], returned.landmarks[15])
})
