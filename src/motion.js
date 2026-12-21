// Distances are fractions of the shorter image edge, so portrait and landscape
// footage use the same physical tolerance for horizontal and vertical motion.
const body = { slow: 0.08, fast: 0.52, maxLag: 0.006 }
const face = { slow: 0.045, fast: 0.28, maxLag: 0.0025 }
const visible = p => Number.isFinite(p?.x) && Number.isFinite(p?.y) && (p.visibility ?? 1) >= 0.35

function changedSubject(points, previous, width, height, edge) {
  // A discontinuous jump at most of the torso anchors marks a new track.
  let jumped = 0
  for (const i of [11, 12, 23, 24]) {
    const a = points[i], b = previous[i]
    if (visible(a) && visible(b) && Math.hypot((a.x - b.x) * width, (a.y - b.y) * height) > 0.16 * edge) jumped++
  }
  return jumped >= 3
}

function stabilize(points, previous, seconds, width, height, edge, limits) {
  if (!points || !previous || points.length !== previous.length) return points
  return points.map((point, i) => {
    const last = previous[i]
    if (!visible(point) || !visible(last)) return point
    const dx = last.x - point.x, dy = last.y - point.y
    const distance = Math.hypot(dx * width, dy * height) / edge
    const speed = distance / seconds
    const movement = Math.max(0, Math.min(1, (speed - limits.slow) / (limits.fast - limits.slow)))
    // Exponential decay is time-based. Lower-confidence observations receive
    // less weight at rest, while fast gestures catch up within the same frame.
    const confidence = Math.min(point.visibility ?? 1, 1)
    const slowTime = 0.08 + (1 - confidence) * 0.12
    const decayTime = slowTime * (1 - movement) ** 2 + 0.006
    const retention = Math.min(Math.exp(-seconds / decayTime), limits.maxLag / Math.max(distance, 1e-10))
    const stabilized = {
      ...point,
      x: point.x + dx * retention,
      y: point.y + dy * retention,
    }
    if (Number.isFinite(last.z) && Number.isFinite(point.z)) {
      // z drives triangle draw order. Bound its lag during depth-only motion.
      stabilized.z += Math.max(-0.015, Math.min(0.015, (last.z - point.z) * retention))
    }
    return stabilized
  })
}

export function createMotionFilter() {
  let last = null
  function reset() { last = null }

  return {
    reset,
    update(result, timestampMs, width, height) {
      if (!result?.landmarks?.length || !Number.isFinite(timestampMs) || !(width > 0 && height > 0)) {
        reset()
        return result
      }
      const edge = Math.min(width, height)
      const dt = last ? (timestampMs - last.time) / 1000 : 0
      const continuous = last && dt > 0 && dt <= 0.35 && last.width === width && last.height === height
        && !changedSubject(result.landmarks, last.pose, width, height, edge)
      const pose = continuous ? stabilize(result.landmarks, last.pose, dt, width, height, edge, body) : result.landmarks
      const facialPoints = continuous ? stabilize(result.face, last.face, dt, width, height, edge, face) : result.face
      // Keep only landmarks. The live segmentation mask belongs to this frame.
      last = { time: timestampMs, width, height, pose, face: facialPoints }
      return { ...result, landmarks: pose, face: facialPoints }
    },
  }
}
