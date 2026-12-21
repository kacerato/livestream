import { createHash } from 'node:crypto';
import { cp, mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const project = new URL('../', import.meta.url);
const path = (name) => fileURLToPath(new URL(name, project));
const model = await readFile(path('node_modules/ptmaker-vision-models/pose_landmarker_lite.task'));
const digest = createHash('sha256').update(model).digest('hex');
if (digest !== '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a') {
  throw new Error('O arquivo do modelo de pose não corresponde à versão fixada.');
}
await mkdir(path('public/models'), { recursive: true });
await writeFile(path('public/models/pose_landmarker_lite.task'), model);
await cp(path('node_modules/@mediapipe/tasks-vision/wasm'), path('public/wasm'), { recursive: true });
await cp(path('node_modules/ptmaker-vision-models/LICENSE'), path('public/models/LICENSE.txt'));
