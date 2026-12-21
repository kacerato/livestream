import { createTracker } from './tracking.js'
import { renderPose } from './warp.js'
import { createSceneCompositor } from './scene.js'
import { createMotionFilter } from './motion.js'
import { referencePose, demoPose } from './demo.js'

const byId = id => document.getElementById(id)
const canvas = byId('output')
const ctx = canvas.getContext('2d')
const status = byId('status')
const error = byId('error')
const notice = byId('notice')
const pause = byId('pause')
const fabric = byId('fabric')
const skeleton = byId('skeleton')
const captureBackground = byId('capture-background')
const cameraHint = 'Câmera do dispositivo. Mantenha a câmera fixa e o corpo inteiro no quadro.'
const demoUrl = '/demo/avatar.svg'
const demoImage = new Image()
demoImage.src = demoUrl
const demoRef = {image: null, landmarks: referencePose}

let reference = demoRef
let trackerPromise
let photoRequest = 0
let photoUrl = ''
let sourceRequest = 0
let source = 'demo'
let paused = matchMedia('(prefers-reduced-motion: reduce)').matches
let currentMedia = null
let lastPose = referencePose
let elapsed = 0
let previousFrame = 0
let lastVideoTime = -1
let lastDetection = -Infinity
let liveAspect = 3 / 4
let needsDraw = true
let frameId

function getTracker() {
  trackerPromise ??= createTracker().catch(err => {
    trackerPromise = undefined
    throw err
  })
  return trackerPromise
}

function showError(message = '') {
  error.textContent = message
  error.hidden = !message
}

function setStatus(text, tone = 'active') {
  if (status.lastElementChild.textContent !== text) status.lastElementChild.textContent = text
  status.dataset.tone = tone
}

function setNotice(text = '') {
  if (notice.textContent !== text) notice.textContent = text
  notice.hidden = !text
}

function updateTransport() {
  const stopped = paused || source === 'idle'
  const camera = source === 'camera'
  const icon = camera ? 'stop' : stopped ? 'play' : 'pause'
  const label = camera ? 'Desligar câmera' : stopped ? 'Reproduzir' : 'Pausar'
  pause.querySelector('use').setAttribute('href', '#icon-' + icon)
  pause.setAttribute('aria-label', label)
  pause.title = label
  pause.disabled = source === 'loading'
}

function selectSource(selected) {
  captureBackground.hidden = source !== 'camera'
  captureBackground.disabled = false
  for (const [name, id] of [['demo', 'start-demo'], ['camera', 'start-camera'], ['video', 'choose-video']]) {
    byId(id).setAttribute('aria-pressed', String(selected === name))
  }
  updateTransport()
}

function setFormat(aspect, longEdge = 960) {
  liveAspect = aspect
  const width = Math.max(1, Math.round(longEdge * Math.min(1, aspect)))
  const height = Math.max(1, Math.round(longEdge * Math.min(1, 1 / aspect)))
  // Assigning even the same dimensions clears the last composition during a loop.
  if (canvas.width !== width) canvas.width = width
  if (canvas.height !== height) canvas.height = height
  needsDraw = true
}

const joints = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28],[27,31],[28,32]]
function drawSkeleton(ctx, points) {
  ctx.save()
  ctx.strokeStyle = '#d4ff8e'
  ctx.fillStyle = '#f0ffe2'
  ctx.lineJoin = 'round'
  ctx.lineWidth = Math.max(2, Math.min(canvas.width, canvas.height) / 200)
  const visible = p => p && Number.isFinite(p.x) && Number.isFinite(p.y) && (p.visibility ?? 1) > 0.3
  ctx.beginPath()
  for (const [a, b] of joints) {
    if (!visible(points[a]) || !visible(points[b])) continue
    ctx.moveTo(points[a].x * canvas.width, points[a].y * canvas.height)
    ctx.lineTo(points[b].x * canvas.width, points[b].y * canvas.height)
  }
  ctx.stroke()
  for (const i of new Set(joints.flat())) {
    const p = points[i]
    if (!visible(p)) continue
    ctx.beginPath()
    ctx.arc(p.x * canvas.width, p.y * canvas.height, ctx.lineWidth, 0, Math.PI * 2)
    ctx.fill()
  }
  ctx.restore()
}

function canvasContext(width, height, options) {
  const surface = document.createElement('canvas')
  surface.width = width
  surface.height = height
  return surface.getContext('2d', options)
}

captureBackground.onclick = () => {
  const scene = currentMedia?.scene
  if (source !== 'camera' || !scene) return
  scene.capture = {start: performance.now(), emptyFrames: 0}
  captureBackground.disabled = true
  byId('source-detail').textContent = 'Saia por completo do quadro. Aguarde a confirmação antes de voltar.'
}

function checkBackgroundCapture(scene, hasPerson, now) {
  const capture = scene.capture
  if (!capture) return
  capture.emptyFrames = hasPerson ? 0 : capture.emptyFrames + 1
  const elapsed = now - capture.start
  if (elapsed >= 3000 && capture.emptyFrames >= 3 && scene.compositor.setCleanPlate(scene.frame.canvas)) {
    byId('source-detail').textContent = 'Cenário capturado. Volte ao quadro e mantenha a câmera fixa.'
  } else if (elapsed >= 20000) {
    byId('source-detail').textContent = 'A captura expirou. Tente novamente e deixe o quadro vazio.'
  } else return
  scene.capture = null
  captureBackground.disabled = false
}

function resetScene(entry) {
  const {video} = entry
  if (!video.videoHeight || !video.videoWidth) return
  const longEdge = Math.min(960, Math.max(video.videoWidth, video.videoHeight))
  setFormat(video.videoWidth / video.videoHeight, longEdge)
  const {width, height} = canvas
  captureBackground.disabled = false
  if (source === 'camera') byId('source-detail').textContent = cameraHint
  entry.scene = {
    frame: canvasContext(width, height, {willReadFrequently: true}),
    background: canvasContext(width, height),
    output: canvasContext(width, height),
    face: null,
    motion: createMotionFilter(),
    compositor: createSceneCompositor(),
  }
  lastPose = null
  lastVideoTime = -1
  lastDetection = -Infinity
  setStatus('Procurando pose', 'busy')
  setNotice('Enquadre uma pessoa de corpo inteiro.')
}

function draw() {
  if (!reference.image) return false
  const scene = currentMedia?.scene
  const target = scene ? scene.output : ctx
  needsDraw = false
  if (scene && !lastPose) return false
  target.clearRect(0, 0, canvas.width, canvas.height)
  if (scene) target.drawImage(scene.background.canvas, 0, 0)
  const options = {liveAspect, fabric: Number(fabric.value) / 100}
  if (scene?.face && reference.face) {
    options.referenceFace = reference.face
    options.liveFace = scene.face
  }
  const rendered = renderPose(target, reference.image, reference.landmarks, lastPose, options)
  if (!rendered) return false
  if (skeleton.checked) drawSkeleton(target, lastPose)
  if (scene) {
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.drawImage(target.canvas, 0, 0)
  }
  return true
}

function showClock(seconds) {
  const time = [Math.floor(seconds / 60), Math.floor(seconds % 60)].map(x => String(x).padStart(2, '0')).join(':')
  if (byId('clock').textContent !== time) byId('clock').textContent = time
}

function stopMedia() {
  const entry = currentMedia
  currentMedia = null
  if (!entry) return
  if (entry.frameCallback != null) entry.video.cancelVideoFrameCallback(entry.frameCallback)
  entry.video.pause()
  entry.stream?.getTracks().forEach(track => track.stop())
  entry.video.srcObject = null
  entry.video.removeAttribute('src')
  entry.video.load()
  if (entry.url) URL.revokeObjectURL(entry.url)
}

function resetTiming() {
  elapsed = 0
  previousFrame = performance.now()
  lastDetection = -Infinity
  lastVideoTime = -1
  showClock(0)
}

function startDemo(shouldPause = false) {
  sourceRequest++
  stopMedia()
  resetTiming()
  source = 'demo'
  paused = shouldPause
  lastPose = demoPose(0)
  setFormat(3 / 4)
  setNotice()
  selectSource(source)
  byId('source-detail').textContent = 'Demonstração sem câmera. Para fazer a troca, carregue uma foto e selecione Câmera.'
  setStatus(paused ? 'Pausado' : 'Demonstração', paused ? 'idle' : 'active')
}

function stopSource() {
  sourceRequest++
  stopMedia()
  resetTiming()
  source = 'idle'
  paused = true
  lastPose = reference.landmarks
  const img = reference.image
  setFormat(img ? (img.naturalWidth || img.width) / (img.naturalHeight || img.height) : 3 / 4)
  setNotice()
  selectSource(null)
  byId('source-detail').textContent = 'Selecione uma fonte para animar a referência.'
  setStatus('Referência', 'idle')
}

function cameraError(err) {
  if (err.name === 'NotAllowedError') return 'O navegador recusou o acesso à câmera. Libere a câmera nas permissões do site ou escolha um vídeo.'
  if (err.name === 'NotFoundError') return 'Nenhuma câmera encontrada. Conecte uma câmera ou escolha um vídeo.'
  if (err.name === 'NotReadableError') return 'Não foi possível ler a câmera. Verifique se outro aplicativo está usando o dispositivo.'
  return err.message || 'Falha ao iniciar a câmera.'
}

// currentTime can advance between decoded frames, especially for low-fps clips.
function watchDecodedFrames(entry) {
  const video = entry.video
  if (!video.requestVideoFrameCallback) return
  entry.mediaTime = video.currentTime
  const presented = (_, metadata) => {
    if (currentMedia !== entry) return
    entry.mediaTime = metadata.mediaTime
    entry.frameCallback = video.requestVideoFrameCallback(presented)
  }
  entry.frameCallback = video.requestVideoFrameCallback(presented)
}

async function startMedia(kind, file) {
  const token = ++sourceRequest
  stopMedia()
  resetTiming()
  showError()
  source = 'loading'
  lastPose = null
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  paused = true
  setNotice(kind === 'camera' ? 'Aguardando câmera…' : 'Preparando vídeo…')
  setStatus('Carregando', 'busy')
  selectSource(kind)
  const video = document.createElement('video')
  video.playsInline = true
  video.muted = true
  video.loop = kind === 'video'
  const entry = {video}
  currentMedia = entry
  try {
    if (kind === 'camera') {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error('Para usar a câmera, abra o estúdio em HTTPS ou em localhost.')
      const stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 960}, height: {ideal: 720}}, audio: false})
      if (token !== sourceRequest) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      entry.stream = stream
      video.srcObject = stream
      stream.getVideoTracks()[0]?.addEventListener('ended', () => {
        if (token === sourceRequest) {
          stopSource()
          showError('A câmera foi desconectada.')
        }
      })
    } else {
      entry.url = URL.createObjectURL(file)
      video.src = entry.url
    }
    await video.play()
    if (token !== sourceRequest) return
    setNotice('Preparando rastreamento…')
    entry.tracker = await getTracker()
    if (token !== sourceRequest) return
    source = kind
    paused = false
    resetScene(entry)
    watchDecodedFrames(entry)
    const resetForMediaChange = () => {
      if (token === sourceRequest) resetScene(entry)
    }
    video.addEventListener('seeking', resetForMediaChange)
    video.addEventListener('resize', resetForMediaChange)
    byId('source-detail').textContent = kind === 'camera' ? cameraHint : file.name
    selectSource(kind)
    previousFrame = performance.now()
  } catch (err) {
    if (token !== sourceRequest) return
    stopSource()
    showError(kind === 'camera' ? cameraError(err) : err.name === 'NotSupportedError' ? 'Este vídeo não pôde ser lido. Tente um arquivo MP4 ou WebM compatível com o navegador.' : err.message || 'Falha ao abrir o vídeo.')
  }
}

async function tick(now) {
  if (source === 'demo' && !paused) {
    elapsed += Math.min(Math.max(now - previousFrame, 0), 150) / 1000
    lastPose = demoPose(elapsed)
    needsDraw = true
    showClock(elapsed)
  }
  previousFrame = now
  const entry = currentMedia
  const token = sourceRequest
  if ((source === 'camera' || source === 'video') && entry && !paused) {
    const v = entry.video
    const frameTime = entry.mediaTime ?? v.currentTime
    if (v.readyState >= 2 && !v.seeking && frameTime !== lastVideoTime && now - lastDetection >= 28) {
      if (frameTime < lastVideoTime) resetScene(entry)
      const scene = entry.scene
      lastVideoTime = frameTime
      lastDetection = now
      try {
        // The detector and the compositor must see the same decoded frame.
        scene.frame.drawImage(v, 0, 0, canvas.width, canvas.height)
        const result = await entry.tracker.trackVideo(scene.frame.canvas, now, Boolean(reference.face))
        if (token === sourceRequest && entry.scene === scene) {
          checkBackgroundCapture(scene, Boolean(result?.landmarks), now)
          let rendered = false
          // An empty mask paired with stale pose points cannot hide the input person.
          const hasSilhouette = result?.mask?.data.some(confidence => confidence >= 0.5)
          if (result?.landmarks && hasSilhouette && scene.compositor.drawBackground(scene.background, scene.frame.canvas, result.mask)) {
            const stable = scene.motion.update(result, frameTime * 1000, canvas.width, canvas.height)
            lastPose = stable.landmarks
            scene.face = stable.face ?? null
            rendered = draw()
          }
          if (!rendered) {
            // Keep the previous composed pixels until a full replacement is available.
            lastPose = null
            scene.face = null
            scene.motion.reset()
            needsDraw = false
            if (!paused) setStatus('Procurando pose', 'busy')
            setNotice('Rastreamento interrompido. Enquadre uma pessoa de corpo inteiro.')
          } else {
            if (!paused) setStatus(source === 'camera' ? 'Câmera ativa' : 'Vídeo ativo')
            setNotice()
          }
        }
      } catch (err) {
        if (token === sourceRequest && entry.scene === scene) {
          stopSource()
          showError(err.message || 'Falha ao rastrear o movimento.')
        }
      }
    }
    if (token === sourceRequest) showClock(frameTime)
  }
  if (needsDraw) draw()
  frameId = requestAnimationFrame(tick)
}

const photoInput = byId('photo-input')
byId('choose-photo').onclick = () => photoInput.click()
photoInput.onchange = async () => {
  const file = photoInput.files[0]
  photoInput.value = ''
  if (!file) return
  const token = ++photoRequest
  showError()
  const url = URL.createObjectURL(file)
  const img = new Image()
  img.src = url
  const loadButton = byId('choose-photo')
  loadButton.lastChild.textContent = 'Preparando foto…'
  loadButton.setAttribute('aria-busy', 'true')
  try {
    try { await img.decode() } catch { throw new Error('Imagem ilegível. Escolha uma foto JPEG, PNG ou WebP.') }
    const tracker = await getTracker()
    if (token !== photoRequest) return
    const result = await tracker.analyzePhoto(img)
    if (token !== photoRequest) return
    reference = result
    if (photoUrl) URL.revokeObjectURL(photoUrl)
    photoUrl = url
    byId('reference-thumb').src = url
    byId('reference-name').textContent = file.name
    byId('reference-detail').textContent = 'Foto de corpo inteiro'
    byId('reset-photo').hidden = false
    if (source === 'idle') stopSource()
    needsDraw = true
  } catch (err) {
    if (token === photoRequest) showError(err.message || 'Não foi possível extrair a pose da foto.')
  } finally {
    if (photoUrl !== url) URL.revokeObjectURL(url)
    if (token === photoRequest) {
      loadButton.lastChild.textContent = 'Carregar foto'
      loadButton.removeAttribute('aria-busy')
    }
  }
}

byId('reset-photo').onclick = () => {
  photoRequest++
  reference = demoRef
  if (photoUrl) URL.revokeObjectURL(photoUrl)
  photoUrl = ''
  byId('reference-thumb').src = demoUrl
  byId('reference-name').textContent = 'Modelo do estúdio'
  byId('reference-detail').textContent = 'Referência de demonstração'
  byId('reset-photo').hidden = true
  byId('choose-photo').lastChild.textContent = 'Carregar foto'
  byId('choose-photo').removeAttribute('aria-busy')
  if (source === 'idle') stopSource()
  showError()
  needsDraw = true
}

byId('start-demo').onclick = () => { showError(); startDemo() }
byId('start-camera').onclick = () => startMedia('camera')
const videoInput = byId('video-input')
byId('choose-video').onclick = () => videoInput.click()
videoInput.onchange = () => {
  const file = videoInput.files[0]
  videoInput.value = ''
  if (file) startMedia('video', file)
}

pause.onclick = async () => {
  if (source === 'camera') { stopSource(); return }
  if (source === 'idle') { startDemo(); return }
  if (source === 'loading') return
  const token = sourceRequest
  if (source === 'video') {
    if (!paused) currentMedia.video.pause()
    else {
      try { await currentMedia.video.play() }
      catch { if (token === sourceRequest) showError('Não foi possível continuar a reprodução. Selecione o vídeo novamente.'); return }
      if (token !== sourceRequest) return
    }
  }
  paused = !paused
  previousFrame = performance.now()
  if (paused) setStatus('Pausado', 'idle')
  else if (source === 'demo') setStatus('Demonstração')
  else if (lastPose) setStatus('Vídeo ativo')
  else setStatus('Procurando pose', 'busy')
  updateTransport()
}

fabric.oninput = () => {
  byId('fabric-value').textContent = fabric.value + '%'
  fabric.style.setProperty('--value', fabric.value + '%')
  needsDraw = true
}
skeleton.onchange = () => { needsDraw = true }

byId('show-reference').onclick = () => {
  byId('preview-image').src = photoUrl || demoUrl
  byId('photo-preview').showModal()
}
byId('preview-close').onclick = () => byId('photo-preview').close()
byId('help-open').onclick = () => byId('help').showModal()
byId('help-close').onclick = () => byId('help').close()
byId('fullscreen').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen()
    else await byId('stage').requestFullscreen()
  } catch { showError('Tela cheia indisponível neste navegador.') }
}

byId('exit-fullscreen').onclick = () => document.exitFullscreen()

window.addEventListener('pagehide', () => {
  photoRequest++
  sourceRequest++
  cancelAnimationFrame(frameId)
  stopMedia()
  if (trackerPromise) trackerPromise.then(t => t.close()).catch(() => {})
  trackerPromise = undefined
})
window.addEventListener('pageshow', event => { if (event.persisted) location.reload() })

startDemo(paused)
demoImage.decode().then(() => {
  const texture = document.createElement('canvas')
  texture.width = demoImage.naturalWidth
  texture.height = demoImage.naturalHeight
  texture.getContext('2d').drawImage(demoImage, 0, 0)
  demoRef.image = texture
  needsDraw = true
}).catch(() => showError('A imagem de demonstração não carregou. Escolha uma foto de referência.'))
frameId = requestAnimationFrame(tick)
