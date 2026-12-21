const demos = {
  'desfoque-sam2': 'O SAM 2 acompanha o morango quadro a quadro e limita o desfoque à área selecionada.',
  'pele-protegida': 'A recoloração local altera o top do manequim 3D. Máscaras da geometria preservam a pele e a marca de bronzeado.',
  'marca-referencia': 'Quatro pontos alinham a marca da referência ao manequim 3D. Uma máscara da geometria limita a transferência à pele.',
};

const video = document.querySelector('#clip');
const cards = [...document.querySelectorAll('[data-clip]')];
const playback = document.querySelector('#playback');
const seek = document.querySelector('#seek');
const current = document.querySelector('#current');
const duration = document.querySelector('#duration');
const error = document.querySelector('#media-error');
let selection = 0;
let playWhenReady = false;
const mediaUrls = new Map();

// A blob URL allows frame seeking even on local servers without HTTP byte ranges.
// Only the selected examples are fetched; each public clip is under one megabyte.
function mediaUrl(id) {
  if (!mediaUrls.has(id)) {
    const asset = `./media/${id}.mp4`;
    const loading = fetch(asset).then(response => {
      if (!response.ok) throw new Error('Vídeo indisponível.');
      return response.blob();
    }).then(blob => URL.createObjectURL(blob)).catch(() => asset);
    mediaUrls.set(id, loading);
  }
  return mediaUrls.get(id);
}

async function loadClip(id, autoplay) {
  const token = ++selection;
  playWhenReady = autoplay;
  playback.disabled = true;
  video.pause();
  video.poster = `./media/${id}.jpg`;
  const url = await mediaUrl(id);
  if (token !== selection) return;
  video.preload = "metadata";
  video.src = url;
  video.load();
  playback.disabled = false;
  if (playWhenReady) playClip();
}

function timecode(seconds) {
  const tenths = Math.max(0, Math.floor(seconds * 10));
  const minutes = String(Math.floor(tenths / 600)).padStart(2, '0');
  const wholeSeconds = String(Math.floor(tenths / 10) % 60).padStart(2, '0');
  return `${minutes}:${wholeSeconds}.${tenths % 10}`;
}

function syncTime() {
  const ready = Number.isFinite(video.duration) && video.duration > 0;
  current.textContent = timecode(video.currentTime);
  duration.textContent = ready ? timecode(video.duration) : '--:--.-';
  seek.disabled = !ready;
  seek.value = ready ? 1000 * video.currentTime / video.duration : 0;
  seek.style.setProperty('--progress', `${Number(seek.value) / 10}%`);
  seek.setAttribute('aria-valuetext', current.textContent);
}

function syncPlayButton() {
  const label = video.paused ? 'Reproduzir' : 'Pausar';
  playback.setAttribute('aria-label', label);
  playback.title = label;
  playback.querySelector('use').setAttribute('href', video.paused ? '#play' : '#pause');
}

function showError(message) {
  error.textContent = message;
  error.hidden = !message;
}

async function playClip() {
  const token = selection;
  try {
    if (video.ended || video.currentTime >= video.duration - 0.001) video.currentTime = 0;
    await video.play();
    if (token === selection) showError('');
  } catch (cause) {
    if (token === selection && cause.name !== 'AbortError') {
      showError('A reprodução não iniciou. Tente novamente ou selecione outro exemplo.');
    }
  }
}

for (const card of cards) {
  card.addEventListener('click', () => {
    const id = card.dataset.clip;
    if (card.getAttribute('aria-pressed') === 'true') {
      if (playback.disabled) playWhenReady = true;
      else playClip();
      return;
    }
    showError('');
    for (const item of cards) item.setAttribute('aria-pressed', String(item === card));
    document.querySelector('#clip-title').textContent = card.querySelector('.card-title').textContent;
    document.querySelector('#clip-description').textContent = demos[id];
    loadClip(id, true);
  });
}

playback.addEventListener('click', () => video.paused ? playClip() : video.pause());
seek.addEventListener('input', () => {
  if (Number.isFinite(video.duration)) {
    video.currentTime = Number(seek.value) * video.duration / 1000;
    syncTime();
  }
});
for (const event of ['timeupdate', 'loadedmetadata', 'durationchange', 'emptied', 'seeking']) {
  video.addEventListener(event, syncTime);
}
for (const event of ['play', 'pause', 'ended', 'emptied']) video.addEventListener(event, syncPlayButton);
video.addEventListener('error', () => showError('Não foi possível carregar este vídeo. Tente outro exemplo.'));

const player = document.querySelector('#player');
const fullscreen = document.querySelector('#fullscreen');
if (document.fullscreenEnabled && player.requestFullscreen) {
  fullscreen.addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await player.requestFullscreen();
    } catch {
      showError('Tela cheia indisponível neste navegador.');
    }
  });
  document.addEventListener('fullscreenchange', () => {
    const label = document.fullscreenElement ? 'Sair da tela cheia' : 'Tela cheia';
    fullscreen.setAttribute('aria-label', label);
    fullscreen.title = label;
  });
} else {
  fullscreen.hidden = true;
}

video.addEventListener('loadedmetadata', () => {
  if (video.videoWidth && video.videoHeight) {
    player.style.setProperty('--clip-ratio', video.videoWidth / video.videoHeight);
  }
});
video.controls = false;
loadClip(document.querySelector('[aria-pressed="true"]').dataset.clip, false);
document.querySelector('#transport').hidden = false;
syncTime();
syncPlayButton();
