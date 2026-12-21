// Coordinates are in the original illustration's 600 × 800 viewBox.
// MediaPipe names the person's left/right, so their left is on the viewer's right.
const anchors = [
  [300, 131], // nose
  [313, 121], [317, 121], [324, 121], // left eye
  [287, 121], [283, 121], [276, 121], // right eye
  [336, 122], [263, 122], // ears
  [307, 144], [290, 144], // mouth
  [358, 195], [242, 195], // shoulders
  [416, 291], [184, 291], // elbows
  [455, 388], [145, 388], // wrists
  [485, 428], [115, 428], // pinkies
  [474, 432], [126, 432], // index fingertips
  [444, 407], [156, 407], // thumbs
  [344, 403], [256, 403], // hips
  [355, 563], [245, 563], // knees
  [357, 705], [239, 705], // ankles
  [345, 748], [255, 748], // heels
  [415, 748], [185, 748], // toes
];

function normalized([x, y]) {
  return { x: x / 600, y: y / 800, z: 0, visibility: 1, presence: 1 };
}

export const referencePose = anchors.map(normalized);

function rotateAround([x, y], [cx, cy], angle) {
  const dx = x - cx;
  const dy = y - cy;
  return [
    cx + dx * Math.cos(angle) - dy * Math.sin(angle),
    cy + dx * Math.sin(angle) + dy * Math.cos(angle),
  ];
}

export function demoPose(seconds = 0) {
  const time = Number.isFinite(seconds) ? seconds : 0;
  const points = anchors.map(([x, y]) => [x, y]);
  const sway = Math.sin(time * 1.1);
  const lift = (1 - Math.cos(time * 1.6)) / 2;
  const oppositeLift = (1 - Math.cos(time * 1.05)) / 2;

  // The first arm opens out and bends at the elbow. The opposite hand moves
  // toward the jacket. Each hand stays rigidly attached to its forearm.
  for (const [shoulder, elbow, distal, upperAngle, lowerAngle] of [
    [11, 13, [15, 17, 19, 21], -0.16 * lift, -0.85 * lift],
    [12, 14, [16, 18, 20, 22], 0.22 * oppositeLift, -0.74 * oppositeLift],
  ]) {
    for (const index of distal) {
      points[index] = rotateAround(points[index], points[elbow], lowerAngle);
    }
    for (const index of [elbow, ...distal]) {
      points[index] = rotateAround(points[index], points[shoulder], upperAngle);
    }
  }

  // Shift weight over planted feet. The upper body and lower legs move by
  // different amounts, like a gentle weight transfer rather than a camera pan.
  const movement = points.map(([x, y], i) => {
    const weight = i <= 22 ? 1 : i <= 24 ? 0.7 : i <= 26 ? 0.3 : 0;
    const lean = 0.029 * sway * weight;
    const rotated = rotateAround([x, y], [300, 400], lean);
    return [rotated[0] + sway * 7 * weight, rotated[1] + lift * 2 * weight];
  });
  return movement.map(normalized);
}
