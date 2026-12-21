// The pose mask is a semantic confidence map. Along a high-contrast boundary,
// estimate coverage from nearby colors in the actual photo before cutting it out.
export function applyPhotoMatte(image, maskAlpha) {
  const {width, height, data} = image;
  const radius = Math.max(3, Math.min(12, Math.round(Math.max(width, height) / 120)));
  const lastX = width - 1, lastY = height - 1;
  const pixelAt = (x, y) => 4 * (Math.max(0, Math.min(lastY, Math.round(y))) * width +
    Math.max(0, Math.min(lastX, Math.round(x))));
  // Boundary estimates must see the original neighboring pixels at every step.
  const source = data.slice();
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const confidence = maskAlpha[i + 3] / 255;
      if (confidence >= 0.97 || !source[i + 3]) continue;
      if (confidence <= 0.03) {
        data[i + 3] = 0;
        continue;
      }
      let alpha = Math.min(1, Math.max(0, (confidence - 0.2) / 0.6));
      const gx = maskAlpha[pixelAt(x + radius, y) + 3] - maskAlpha[pixelAt(x - radius, y) + 3];
      const gy = maskAlpha[pixelAt(x, y + radius) + 3] - maskAlpha[pixelAt(x, y - radius) + 3];
      const magnitude = Math.hypot(gx, gy);
      if (magnitude > 48) {
        // Sample along the matte normal to avoid pulling color from another
        // part of a patterned garment along its edge.
        const dx = gx * radius / magnitude, dy = gy * radius / magnitude;
        const fg = pixelAt(x + dx, y + dy), bg = pixelAt(x - dx, y - dy);
        if (maskAlpha[fg + 3] > 220 && maskAlpha[bg + 3] < 35 && source[bg + 3] === 255) {
          let dot = 0, contrast = 0;
          for (let k = 0; k < 3; k++) {
            const d = source[fg + k] - source[bg + k];
            dot += (source[i + k] - source[bg + k]) * d;
            contrast += d * d;
          }
          if (contrast > 900) {
            const fraction = Math.max(0, Math.min(1, dot / contrast));
            let residual = 0;
            for (let k = 0; k < 3; k++) {
              const estimate = source[bg + k] + fraction * (source[fg + k] - source[bg + k]);
              residual += (source[i + k] - estimate) ** 2;
            }
            const trust = Math.max(0, 1 - residual / 1200);
            alpha += trust * (fraction - alpha);
            for (let k = 0; k < 3; k++) {
              // Recover foreground color only where the blend model fits.
              // Bound the correction to avoid bright fringes on fine textures.
              const correction = (1 - alpha) * (source[i + k] - source[bg + k]) / Math.max(0.15, alpha);
              data[i + k] += trust * Math.max(-90, Math.min(90, correction));
            }
          }
        }
      }
      data[i + 3] = source[i + 3] * alpha;
    }
  }
}
