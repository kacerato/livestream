import { FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";

const MODEL_URL = "/models/pose_landmarker_lite.task";
const MAX_PHOTO_EDGE = 1600;

function makeCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function preparePhoto(source) {
  const width = source.naturalWidth || source.videoWidth || source.width;
  const height = source.naturalHeight || source.videoHeight || source.height;
  if (!(width > 0 && height > 0)) {
    throw new Error("A foto está vazia ou ainda não terminou de carregar.");
  }
  const scale = Math.min(1, MAX_PHOTO_EDGE / Math.max(width, height));
  const canvas = makeCanvas(
    Math.max(1, Math.round(width * scale)),
    Math.max(1, Math.round(height * scale)),
  );
  canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function maskBackground(photo, mask) {
  const matte = makeCanvas(mask.width, mask.height);
  const matteContext = matte.getContext("2d");
  const pixels = matteContext.createImageData(mask.width, mask.height);
  const confidence = mask.getAsFloat32Array();
  for (let i = 0; i < confidence.length; i++) {
    // A soft transition keeps the silhouette smooth when the mask is enlarged.
    const opacity = Math.min(1, Math.max(0, (confidence[i] - 0.2) / 0.6));
    pixels.data[i * 4 + 3] = Math.round(255 * opacity);
  }
  matteContext.putImageData(pixels, 0, 0);
  const context = photo.getContext("2d");
  context.save();
  context.globalCompositeOperation = "destination-in";
  context.drawImage(matte, 0, 0, photo.width, photo.height);
  context.restore();
}

export async function createTracker() {
  let detector;
  try {
    const fileset = await FilesetResolver.forVisionTasks("/wasm");
    detector = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
      runningMode: "IMAGE",
      numPoses: 1,
      outputSegmentationMasks: true,
    });
  } catch (cause) {
    throw new Error(
      "Falha ao iniciar o detector. Confira a instalação do modelo e do WebAssembly e use um navegador com WebGL 2.",
      { cause },
    );
  }

  let mode = "IMAGE";
  let lastTimestamp = -1;
  let closed = false;
  let pending = Promise.resolve();

  // Changing the graph is asynchronous. Serialize photo and video operations
  // so replacing the reference during playback cannot run the wrong graph.
  function schedule(task) {
    if (closed) return Promise.reject(new Error("O detector foi encerrado."));
    const result = pending.then(task);
    pending = result.catch(() => {});
    return result;
  }

  async function useMode(next) {
    if (mode === next) return;
    await detector.setOptions({
      runningMode: next,
      outputSegmentationMasks: next === "IMAGE",
    });
    mode = next;
  }

  return {
    analyzePhoto(source) {
      return schedule(async () => {
        const image = preparePhoto(source);
        await useMode("IMAGE");
        let landmarks;
        let masked = false;
        // Masks are owned by MediaPipe and valid only during this callback.
        detector.detect(image, (result) => {
          landmarks = result.landmarks[0];
          if (landmarks && result.segmentationMasks?.[0]) {
            maskBackground(image, result.segmentationMasks[0]);
            masked = true;
          }
        });
        if (!landmarks) {
          throw new Error("Nenhuma pose encontrada. Escolha uma foto nítida de uma pessoa de corpo inteiro, com braços e pernas visíveis.");
        }
        if (!masked) {
          throw new Error("O detector não conseguiu recortar a pessoa da foto. Tente uma referência com maior contraste com o fundo.");
        }
        return { image, landmarks };
      });
    },

    trackVideo(video, timestamp = performance.now()) {
      return schedule(async () => {
        if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return null;
        await useMode("VIDEO");
        // Media timelines can jump backwards after a seek or a new camera.
        const time = Number.isFinite(timestamp) ? timestamp : performance.now();
        lastTimestamp = Math.max(lastTimestamp + 1, Math.floor(time));
        let landmarks = null;
        detector.detectForVideo(video, lastTimestamp, (result) => {
          landmarks = result.landmarks[0] ?? null;
        });
        return landmarks;
      });
    },

    close() {
      if (!closed) {
        closed = true;
        pending = pending.then(() => detector.close());
      }
      return pending;
    },
  };
}
