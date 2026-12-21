import { cp, mkdir, mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const demos = ['desfoque-sam2', 'pele-protegida', 'marca-referencia'];
const output = path.join(root, 'dist');

function editorLink(value) {
  if (!value) return '';
  const url = new URL(value);
  if (url.protocol !== 'https:' || url.username || url.password) {
    throw new Error('EDITOR_URL deve ser uma URL HTTPS pública sem credenciais.');
  }
  const href = url.href.replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;');
  return `<a class="open-editor" href="${href}">Abrir editor <svg class="icon" aria-hidden="true"><use href="#arrow"/></svg></a>`;
}

const link = editorLink(process.env.EDITOR_URL?.trim());
const temp = await mkdtemp(path.join(root, '.site-build-'));
try {
  const template = await readFile(path.join(root, 'site', 'index.html'), 'utf8');
  await writeFile(path.join(temp, 'index.html'), template.replace('<!-- EDITOR_LINK -->', () => link));
  for (const name of ['studio.css', 'studio.js']) {
    await cp(path.join(root, 'site', name), path.join(temp, name));
  }
  await mkdir(path.join(temp, 'media'));
  for (const demo of demos) {
    for (const format of ['mp4', 'jpg']) {
      const name = `${demo}.${format}`;
      await cp(path.join(root, 'examples', name), path.join(temp, 'media', name));
    }
  }
  await rm(output, { recursive: true, force: true });
  await rename(temp, output);
  console.log('Site gerado em dist/ com três demonstrações.');
} finally {
  await rm(temp, { recursive: true, force: true });
}
