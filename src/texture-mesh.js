// Drawing is synchronous. A single offscreen layer can service each scene and
// camera session without accumulating GPU contexts as the user changes sources.
let renderer;

function createRenderer(width, height) {
  const canvas = new OffscreenCanvas(width, height);
  const gl = canvas.getContext('webgl', { alpha: true, premultipliedAlpha: true,
    depth: false, stencil: false, antialias: true });
  if (!gl) return null;
  canvas.addEventListener('webglcontextlost', () => {
    if (renderer?.canvas === canvas) renderer = null;
  });
  const precision = gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT)?.precision ? 'highp' : 'mediump';
  const program = gl.createProgram();
  for (const [stage, code] of [
    [gl.VERTEX_SHADER, `attribute vec4 vertex;
varying ${precision} vec2 uv;
void main() {
  gl_Position = vec4(vertex.xy, 0.0, 1.0);
  uv = vertex.zw;
}`],
    [gl.FRAGMENT_SHADER, `precision ${precision} float;
varying ${precision} vec2 uv;
uniform sampler2D image;
void main() { gl_FragColor = texture2D(image, uv); }`],
  ]) {
    const shader = gl.createShader(stage);
    gl.shaderSource(shader, code);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return null;
  }
  gl.useProgram(program);
  const attribute = gl.getAttribLocation(program, 'vertex');
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.enableVertexAttribArray(attribute);
  gl.vertexAttribPointer(attribute, 4, gl.FLOAT, false, 0, 0);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  return { canvas, gl, maxSize: gl.getParameter(gl.MAX_TEXTURE_SIZE) };
}

/** Draw the ordered, textured mesh over the existing 2D scene. False selects the Canvas 2D fallback. */
export function drawTextureMesh(ctx, image, source, target, triangles) {
  if (typeof OffscreenCanvas === 'undefined' || source.length > 65535) return false;
  const { width, height } = ctx.canvas;
  try {
    if (renderer === undefined) renderer = createRenderer(width, height);
    if (!renderer || renderer.gl.isContextLost()) return false;
    const { canvas, gl, maxSize } = renderer;
    if (Math.max(image.width, image.height, width, height) > maxSize) return false;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    gl.viewport(0, 0, width, height);
    if (renderer.image !== image) {
      // Replacing storage in the same texture releases the previous reference.
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
      if (gl.getError() !== gl.NO_ERROR) return false;
      renderer.image = image;
      renderer.source = null;
    }
    if (renderer.source !== source) {
      renderer.source = source;
      renderer.vertices = new Float32Array(source.length * 4);
      for (let i = 0; i < source.length; i++) {
        renderer.vertices[4 * i + 2] = source[i].x / image.width;
        renderer.vertices[4 * i + 3] = source[i].y / image.height;
      }
    }
    for (let i = 0; i < target.length; i++) {
      renderer.vertices[4 * i] = 2 * target[i].x / width - 1;
      renderer.vertices[4 * i + 1] = 1 - 2 * target[i].y / height;
    }
    if (renderer.indices?.length !== triangles.length * 3) {
      renderer.indices = new Uint16Array(triangles.length * 3);
    }
    for (let i = 0; i < triangles.length; i++) renderer.indices.set(triangles[i], 3 * i);
    gl.bufferData(gl.ARRAY_BUFFER, renderer.vertices, gl.DYNAMIC_DRAW);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, renderer.indices, gl.DYNAMIC_DRAW);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawElements(gl.TRIANGLES, renderer.indices.length, gl.UNSIGNED_SHORT, 0);
    if (gl.isContextLost()) return false;
    ctx.drawImage(canvas, 0, 0);
    return true;
  } catch {
    // An unsupported source texture or lost device still has the normal 2D path.
    renderer?.gl.getExtension('WEBGL_lose_context')?.loseContext();
    renderer = null;
    return false;
  }
}
