// Locate occlusions on a coarse grid. Preserve the full-resolution source
// samples for history and edge-aware reconstruction.
const MAX_GRID_EDGE = 160;
const BACKGROUND_CONFIDENCE_LIMIT = 0.2;

function axis(size, cells) {
  const cell = new Uint16Array(size);
  const bounds = new Uint32Array(cells + 1);
  const lower = new Uint16Array(size);
  const fraction = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    cell[i] = Math.min(cells - 1, Math.floor(i * cells / size));
    const pos = Math.max(0, Math.min(cells - 1, (i + 0.5) * cells / size - 0.5));
    lower[i] = Math.floor(pos);
    fraction[i] = pos - lower[i];
  }
  for (let i = 0; i <= cells; i++) bounds[i] = Math.ceil(i * size / cells);
  return { cell, bounds, lower, fraction };
}

function level(w, h) {
  return { w, h, colors: new Float32Array(w * h * 3), counts: new Uint32Array(w * h) };
}

function createState(w, h, mw, mh) {
  const scale = Math.min(1, MAX_GRID_EDGE / Math.max(w, h), mw / w, mh / h);
  const cols = Math.max(1, Math.round(w * scale));
  const rows = Math.max(1, Math.round(h * scale));
  const pyramid = [level(cols, rows)];
  let top = pyramid[0];
  while (top.w > 1 || top.h > 1) {
    top = level(Math.ceil(top.w / 2), Math.ceil(top.h / 2));
    pyramid.push(top);
  }
  const history = new Uint32Array(w * h);
  return {
    w, h, mw, mh, cols, rows, pyramid, history, historyBytes: new Uint8Array(history.buffer),
    x: axis(w, cols), y: axis(h, rows), mx: axis(mw, cols).cell, my: axis(mh, rows).cell,
    raw: new Uint8Array(cols * rows), expanded: new Uint8Array(cols * rows),
    seen: new Uint8Array(cols * rows),
    left: new Int32Array(cols * rows), right: new Int32Array(cols * rows),
    above: new Int32Array(cols * rows), below: new Int32Array(cols * rows),
  };
}

function updateMatte(s, data) {
  const { raw, expanded, cols, rows, mw, mh } = s;
  raw.fill(0);
  for (let y = 0; y < mh; y++) {
    const dest = s.my[y] * cols;
    for (let x = 0; x < mw; x++) {
      if (data[y * mw + x] > BACKGROUND_CONFIDENCE_LIMIT) raw[dest + s.mx[x]] = 1;
    }
  }
  // Max pooling plus dilation protects the history from soft segmentation edges.
  const radius = Math.max(1, Math.round(Math.min(cols, rows) / 100));
  expanded.fill(0);
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      if (!raw[y * cols + x]) continue;
      const lo = Math.max(0, x - radius), hi = Math.min(cols, x + radius + 1);
      for (let r = Math.max(0, y - radius); r <= Math.min(rows - 1, y + radius); r++) {
        expanded.fill(1, r * cols + lo, r * cols + hi);
      }
    }
  }
}

function sampleColor(colors, w, h, x, y, fx, fy, channel) {
  const left = (y * w + x) * 3 + channel;
  const right = left + (x + 1 < w ? 3 : 0);
  const bottom = y + 1 < h ? 3 * w : 0;
  const a = colors[left] + fx * (colors[right] - colors[left]);
  const b = colors[left + bottom] + fx * (colors[right + bottom] - colors[left + bottom]);
  return a + fy * (b - a);
}

// Push known samples up a pyramid, then pull interpolated colors down into holes.
// Only colors from unmasked pixels or actual previous observations enter the fill.
function fillHoles(pyramid) {
  for (let i = 1; i < pyramid.length; i++) {
    const child = pyramid[i - 1], parent = pyramid[i];
    parent.colors.fill(0);
    parent.counts.fill(0);
    for (let y = 0; y < child.h; y++) {
      for (let x = 0; x < child.w; x++) {
        const c = y * child.w + x, count = child.counts[c];
        if (!count) continue;
        const p = (y >> 1) * parent.w + (x >> 1);
        parent.counts[p] += count;
        for (let k = 0; k < 3; k++) parent.colors[3 * p + k] += child.colors[3 * c + k] * count;
      }
    }
    for (let p = 0; p < parent.counts.length; p++) {
      if (!parent.counts[p]) continue;
      for (let k = 0; k < 3; k++) parent.colors[3 * p + k] /= parent.counts[p];
    }
  }
  const top = pyramid.at(-1);
  if (!top.counts[0]) top.colors.set([26, 29, 31]);
  for (let i = pyramid.length - 2; i >= 0; i--) {
    const child = pyramid[i], parent = pyramid[i + 1];
    for (let y = 0; y < child.h; y++) {
      const py = Math.max(0, Math.min(parent.h - 1, y / 2 - 0.25)), iy = Math.floor(py);
      for (let x = 0; x < child.w; x++) {
        const c = y * child.w + x;
        if (child.counts[c]) continue;
        const px = Math.max(0, Math.min(parent.w - 1, x / 2 - 0.25)), ix = Math.floor(px);
        for (let k = 0; k < 3; k++) {
          child.colors[3 * c + k] = sampleColor(parent.colors, parent.w, parent.h, ix, iy, px - ix, py - iy, k);
        }
      }
    }
  }
}

// For each unobserved cell, locate the nearest observed pixels on the same
// scanlines. The samples themselves stay full resolution, so a rail or a floor
// seam can continue across the silhouette without being averaged into the wall.
function scanBoundaries(s) {
  for (let row = 0; row < s.rows; row++) {
    let left = -1, right = -1;
    for (let col = 0; col < s.cols; col++) {
      const forward = row * s.cols + col;
      const opposite = s.cols - col - 1, backward = row * s.cols + opposite;
      s.left[forward] = left;
      s.right[backward] = right;
      if (s.seen[forward]) left = s.x.bounds[col + 1] - 1;
      if (s.seen[backward]) right = s.x.bounds[opposite];
    }
  }
  for (let col = 0; col < s.cols; col++) {
    let above = -1, below = -1;
    for (let row = 0; row < s.rows; row++) {
      const forward = row * s.cols + col;
      const opposite = s.rows - row - 1, backward = opposite * s.cols + col;
      s.above[forward] = above;
      s.below[backward] = below;
      if (s.seen[forward]) above = s.y.bounds[row + 1] - 1;
      if (s.seen[backward]) below = s.y.bounds[opposite];
    }
  }
  for (let c = 0; c < s.seen.length; c++) {
    if (!s.seen[c] && s.left[c] < 0 && s.right[c] < 0 && s.above[c] < 0 && s.below[c] < 0) {
      return true;
    }
  }
  return false;
}

function colorDistance(bytes, a, b) {
  return Math.abs(bytes[a] - bytes[b]) + Math.abs(bytes[a + 1] - bytes[b + 1]) +
    Math.abs(bytes[a + 2] - bytes[b + 2]);
}

// Two agreeing boundary samples are stronger evidence than one. A matching
// transverse edge at both ends boosts the direction that continues that edge.
function reliability(bytes, a, b, stepBefore, stepAfter) {
  const conflict = colorDistance(bytes, a, b);
  const edge = Math.min(colorDistance(bytes, a - stepBefore, a + stepAfter),
    colorDistance(bytes, b - stepBefore, b + stepAfter));
  return (1 + Math.min(12, edge / 12)) / (1 + conflict / 14);
}

function reconstruct(s, pixels) {
  if (scanBoundaries(s)) fillHoles(s.pyramid);
  const bytes = s.historyBytes, base = s.pyramid[0];
  for (let row = 0; row < s.rows; row++) {
    const y0 = s.y.bounds[row], y1 = s.y.bounds[row + 1];
    for (let col = 0; col < s.cols; col++) {
      const c = row * s.cols + col;
      if (s.seen[c]) continue;
      const x0 = s.x.bounds[col], x1 = s.x.bounds[col + 1];
      const left = s.left[c], right = s.right[c], above = s.above[c], below = s.below[c];
      const hasH = left >= 0 || right >= 0, hasV = above >= 0 || below >= 0;
      const pairH = left >= 0 && right >= 0, pairV = above >= 0 && below >= 0;
      for (let y = y0; y < y1; y++) {
        const line = y * s.w;
        const a = 4 * (line + (left >= 0 ? left : right)), b = 4 * (line + (right >= 0 ? right : left));
        // Restrict texture probes to the donor cell. Never mix a masked source
        // pixel into the output, including along diagonal silhouette edges.
        const hReliability = pairH ? reliability(bytes, a, b,
          Math.min(2, y - y0) * 4 * s.w, Math.min(2, y1 - 1 - y) * 4 * s.w) : 0.4;
        const ty = pairV ? (y - above) / (below - above) : 0;
        const dy = Math.min(above >= 0 ? y - above : Infinity, below >= 0 ? below - y : Infinity);
        for (let x = x0; x < x1; x++) {
          const index = 4 * (line + x);
          if (!hasH && !hasV) {
            for (let k = 0; k < 3; k++) {
              pixels[index + k] = sampleColor(base.colors, base.w, base.h,
                s.x.lower[x], s.y.lower[y], s.x.fraction[x], s.y.fraction[y], k);
            }
          } else {
            const u = 4 * ((above >= 0 ? above : below) * s.w + x);
            const v = 4 * ((below >= 0 ? below : above) * s.w + x);
            const tx = pairH ? (x - left) / (right - left) : 0;
            const dx = Math.min(left >= 0 ? x - left : Infinity, right >= 0 ? right - x : Infinity);
            const vReliability = pairV ? reliability(bytes, u, v,
              4 * Math.min(2, x - x0), 4 * Math.min(2, x1 - 1 - x)) : 0.4;
            const horizontal = hReliability / (dx * dx), vertical = vReliability / (dy * dy);
            const mix = horizontal / (horizontal + vertical);
            for (let k = 0; k < 3; k++) {
              const h = hasH ? bytes[a + k] + tx * (bytes[b + k] - bytes[a + k]) : 0;
              const vColor = hasV ? bytes[u + k] + ty * (bytes[v + k] - bytes[u + k]) : 0;
              pixels[index + k] = h * mix + vColor * (1 - mix);
            }
          }
          pixels[index + 3] = 255;
        }
      }
    }
  }
}

function processFrame(s, pixels, mask) {
  updateMatte(s, mask);
  const words = new Uint32Array(pixels.buffer, pixels.byteOffset, s.w * s.h);
  const base = s.pyramid[0];
  let holes = false;
  for (let row = 0; row < s.rows; row++) {
    const top = s.y.bounds[row], bottom = s.y.bounds[row + 1];
    for (let col = 0; col < s.cols; col++) {
      const c = row * s.cols + col;
      const left = s.x.bounds[col], right = s.x.bounds[col + 1];
      const occluded = s.expanded[c];
      if (occluded && !s.seen[c]) {
        base.counts[c] = 0;
        holes = true;
        continue;
      }
      // Hard copy observed regions to keep patterns and edges pixel-exact.
      const src = occluded ? s.history : words, dest = occluded ? words : s.history;
      for (let y = top; y < bottom; y++) {
        for (let j = y * s.w + left, end = y * s.w + right; j < end; j++) dest[j] = src[j];
      }
      s.seen[c] = base.counts[c] = 1;
      const center = (Math.floor((top + bottom - 1) / 2) * s.w + Math.floor((left + right - 1) / 2)) * 4;
      for (let k = 0; k < 3; k++) base.colors[c * 3 + k] = s.historyBytes[center + k];
    }
  }
  if (holes) reconstruct(s, pixels);
}

/**
 * One compositor per continuous shot from a stationary camera. Supply the frozen
 * 2D frame canvas, the matching normalized confidence mask and a same-size target.
 * drawBackground writes an unmirrored opaque scene in output pixel coordinates.
 * Invalid/missing masks and dimension mismatches leave the target untouched.
 * setCleanPlate(canvas) snapshots an empty shot at frame resolution, replacing
 * any current history. Recreate the compositor on source changes, rewind or seek.
 */
export function createSceneCompositor() {
  let state;
  let plate;
  return {
    setCleanPlate(frame) {
      if (!frame?.width || !frame.height || typeof frame.getContext !== 'function') return false;
      const ctx = frame.getContext('2d', { willReadFrequently: true });
      if (!ctx) return false;
      const { data } = ctx.getImageData(0, 0, frame.width, frame.height);
      plate = { w: frame.width, h: frame.height,
        words: new Uint32Array(data.buffer, data.byteOffset, frame.width * frame.height) };
      state = null;
      return true;
    },
    drawBackground(ctx, frame, mask) {
      const w = frame?.width, h = frame?.height;
      if (!w || !h || w !== ctx?.canvas?.width || h !== ctx.canvas.height ||
          !Number.isInteger(mask?.width) || !Number.isInteger(mask.height) ||
          mask.width < 1 || mask.height < 1 || mask.data?.length !== mask.width * mask.height) return false;
      const frameContext = frame.getContext('2d', { willReadFrequently: true });
      if (!frameContext) return false;
      const image = frameContext.getImageData(0, 0, w, h);
      if (!state || state.w !== w || state.h !== h || state.mw !== mask.width || state.mh !== mask.height) {
        state = createState(w, h, mask.width, mask.height);
        if (plate?.w === w && plate.h === h) {
          state.history.set(plate.words);
          state.seen.fill(1);
        } else {
          plate = null;
        }
      }
      processFrame(state, image.data, mask.data);
      ctx.putImageData(image, 0, 0);
      return true;
    },
  };
}
