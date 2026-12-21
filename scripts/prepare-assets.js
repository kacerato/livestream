import { createHash } from 'node:crypto';
import { cp, mkdir, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const project = new URL('../', import.meta.url);
const path = (name) => fileURLToPath(new URL(name, project));
const models = {
  'pose_landmarker_lite.task': '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a',
  'face_landmarker.task': '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff',
};
await mkdir(path('public/models'), { recursive: true });
for (const [file, checksum] of Object.entries(models)) {
  const model = await readFile(path(`node_modules/ptmaker-vision-models/${file}`));
  if (createHash('sha256').update(model).digest('hex') !== checksum) {
    throw new Error(`O modelo ${file} não corresponde à versão fixada.`);
  }
  await writeFile(path(`public/models/${file}`), model);
}
await cp(path('node_modules/@mediapipe/tasks-vision/wasm'), path('public/wasm'), { recursive: true });
await cp(path('node_modules/ptmaker-vision-models/LICENSE'), path('public/models/LICENSE.txt'));
