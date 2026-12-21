// Work on the matte and fill colors at reduced resolution. The current frame and
// the background history retain their full-resolution pixels.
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
  if (!holes) return;
  fillHoles(s.pyramid);
  for (let y = 0; y < s.h; y++) {
    const row = s.y.cell[y] * s.cols;
    for (let col = 0; col < s.cols; col++) {
      if (s.seen[row + col]) continue;
      for (let x = s.x.bounds[col]; x < s.x.bounds[col + 1]; x++) {
        const index = (y * s.w + x) * 4;
        for (let k = 0; k < 3; k++) {
          pixels[index + k] = sampleColor(base.colors, base.w, base.h,
            s.x.lower[x], s.y.lower[y], s.x.fraction[x], s.y.fraction[y], k);
        }
        pixels[index + 3] = 255;
      }
    }
  }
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
