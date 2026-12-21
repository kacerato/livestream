import { FaceLandmarker, FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";

import { applyPhotoMatte } from './matte.js';

const MODEL_URL = "/models/pose_landmarker_lite.task";
const MAX_PHOTO_EDGE = 1600;
const FACE_CROP_EDGE = 256;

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
    pixels.data[i * 4 + 3] = Math.round(255 * confidence[i]);
  }
  matteContext.putImageData(pixels, 0, 0);
  const resized = makeCanvas(photo.width, photo.height).getContext("2d");
  resized.drawImage(matte, 0, 0, photo.width, photo.height);
  const context = photo.getContext("2d");
  const texture = context.getImageData(0, 0, photo.width, photo.height);
  applyPhotoMatte(texture, resized.getImageData(0, 0, photo.width, photo.height).data);
  context.putImageData(texture, 0, 0);
}

function headRegion(landmarks, width, height) {
  // Pose points 0–10 cover the nose, eyes, ears and mouth.
  const head = landmarks.slice(0, 11).filter((p) =>
    Number.isFinite(p.x) && Number.isFinite(p.y) && (p.visibility ?? 1) >= 0.4,
  );
  if (head.length < 3) return null;
  const xs = head.map((p) => p.x * width);
  const ys = head.map((p) => p.y * height);
  const left = Math.min(...xs);
  const right = Math.max(...xs);
  const top = Math.min(...ys);
  const bottom = Math.max(...ys);
  const span = Math.max(right - left, bottom - top);
  // Upsampling a handful of source pixels cannot recover facial details.
  if (span < 12) return null;
  const size = Math.min(3.5 * span, width, height);
  const centerX = (left + right) / 2;
  const centerY = (top + bottom) / 2;
  if (centerX < 0 || centerX >= width || centerY < 0 || centerY >= height) return null;
  return {
    x: Math.min(width - size, Math.max(0, centerX - size / 2)),
    y: Math.min(height - size, Math.max(0, centerY - size / 2)),
    size, width, height,
  };
}

export async function createTracker() {
  let detector;
  let fileset;
  try {
    fileset = await FilesetResolver.forVisionTasks("/wasm");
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
  let faceDetector;
  let faceUnavailable = false;
  let faceCrop;

  function captureFace(frame, landmarks, width, height) {
    if (faceUnavailable) return null;
    const roi = headRegion(landmarks, width, height);
    if (roi) {
      faceCrop ??= makeCanvas(FACE_CROP_EDGE, FACE_CROP_EDGE);
      const ctx = faceCrop.getContext("2d");
      ctx.clearRect(0, 0, FACE_CROP_EDGE, FACE_CROP_EDGE);
      ctx.drawImage(frame, roi.x, roi.y, roi.size, roi.size, 0, 0, FACE_CROP_EDGE, FACE_CROP_EDGE);
    }
    return roi;
  }

  async function readFace(roi) {
    if (!roi) return null;
    try {
      // The crop moves with the head. IMAGE mode avoids reusing face positions
      // from an earlier crop with a different origin or scale.
      faceDetector ??= await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "/models/face_landmarker.task", delegate: "CPU" },
        runningMode: "IMAGE",
        numFaces: 1,
      });
      const face = faceDetector.detect(faceCrop).faceLandmarks[0];
      return face?.map((p) => ({
        x: (roi.x + p.x * roi.size) / roi.width,
        y: (roi.y + p.y * roi.size) / roi.height,
        z: p.z * roi.size / roi.width,
      })) ?? null;
    } catch (cause) {
      faceUnavailable = true;
      console.warn("Alinhamento facial indisponível nesta sessão.", cause);
      return null;
    }
  }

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
    await detector.setOptions({ runningMode: next });
    mode = next;
  }

  return {
    analyzePhoto(source) {
      return schedule(async () => {
        const image = preparePhoto(source);
        await useMode("IMAGE");
        let landmarks;
        let masked = false;
        let faceRegion;
        // Masks are owned by MediaPipe and valid only during this callback.
        detector.detect(image, (result) => {
          landmarks = result.landmarks[0];
          if (landmarks && result.segmentationMasks?.[0]) {
            faceRegion = captureFace(image, landmarks, image.width, image.height);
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
        return { image, landmarks, face: await readFace(faceRegion) };
      });
    },

    trackVideo(frame, timestamp = performance.now(), includeFace = false) {
      return schedule(async () => {
        if (!frame || frame.readyState < 2) return null;
        const width = frame.videoWidth ?? frame.width;
        const height = frame.videoHeight ?? frame.height;
        if (!(width > 0 && height > 0)) return null;
        await useMode("VIDEO");
        // Media timelines can jump backwards after a seek or a new camera.
        const time = Number.isFinite(timestamp) ? timestamp : performance.now();
        lastTimestamp = Math.max(lastTimestamp + 1, Math.floor(time));
        let detection = null;
        let faceRegion;
        detector.detectForVideo(frame, lastTimestamp, (result) => {
          const landmarks = result.landmarks[0];
          const mask = result.segmentationMasks?.[0];
          if (landmarks && mask) {
            if (includeFace) faceRegion = captureFace(frame, landmarks, width, height);
            detection = {
              landmarks,
              mask: { width: mask.width, height: mask.height, data: mask.getAsFloat32Array().slice() },
              face: null,
            };
          }
        });
        if (faceRegion) detection.face = await readFace(faceRegion);
        return detection;
      });
    },

    close() {
      if (!closed) {
        closed = true;
        pending = pending.then(() => {
          try {
            faceDetector?.close();
          } finally {
            detector.close();
          }
        });
      }
      return pending;
    },
  };
}
