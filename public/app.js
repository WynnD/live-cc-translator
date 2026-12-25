// Main controller — 100% on-device live closed-captions translator (* -> English)
// Zero API calls. Hot-swappable OCR (PP-OCRv4/v5 ONNX) + MT (Bergamot WASM) workers.

const $ = (id) => document.getElementById(id);

const video = $('video');
const demoCanvas = $('demoCanvas');
const roiBox = $('roiBox');
const roiLabel = $('roiLabel');
const boxOverlay = $('boxOverlay');
const captionDock = $('captionDock');
const sourceTextEl = $('sourceText');
const translatedTextEl = $('translatedText');
const statusDot = $('statusDot');
const statusText = $('statusText');
const latencyBadge = $('latencyBadge');
const langPillLabel = $('langPillLabel');
const btnLangPicker = $('btnLangPicker');
const loaderCard = $('loaderCard');
const loaderTitle = $('loaderTitle');
const loaderError = $('loaderError');
const ocrLabel = $('ocrLabel');
const mtLabel = $('mtLabel');
const ocrPct = $('ocrPct');
const ocrBar = $('ocrBar');
const mtPct = $('mtPct');
const mtBar = $('mtBar');
const pickerBackdrop = $('pickerBackdrop');
const langGrid = $('langGrid');
const selectMtModel = $('selectMtModel');
const selectRecModel = $('selectRecModel');
const selectDetModel = $('selectDetModel');
const cameraPrompt = $('cameraPrompt');
const cameraPromptMsg = $('cameraPromptMsg');
const zoomRow = $('zoomRow');
const zoomSlider = $('zoomSlider');
const zoomVal = $('zoomVal');
const appEl = $('app');

const STORAGE_KEY = 'live-cc-state-v2';
const saved = (() => {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}'); } catch { return {}; }
})();

const urlParams = new URLSearchParams(location.search);

const state = {
  manifest: null,
  langCode: urlParams.get('lang') || saved.langCode || 'zh-Hans',
  mtModelId: saved.mtModelId || null,
  recModelId: saved.recModelId || null,
  detModelId: saved.detModelId || null,
  // Draft state while picker sheet is open
  draftLangCode: null,
  // Engine readiness
  ocrReady: false,
  mtReady: false,
  cameraStarted: false,
  paused: false,
  demoMode: urlParams.get('demo') === '1',
  mode: saved.mode === 'direct' ? 'direct' : 'det-rec',
  highContrast: !!saved.highContrast,
  locked: !!saved.locked,
  showSrc: saved.showSrc !== undefined ? !!saved.showSrc : true,
  cinema: false,
  roi: saved.roi || { x: 0.06, y: 0.62, w: 0.88, h: 0.14 },
  // Runtime
  ocrBusy: false,
  mtBusy: false,
  seqId: 0,
  lastOcrText: '',
  lastTranslatedText: '',
  lastNonEmptyAt: 0,
  lastOcrMs: 0,
  lastMtMs: 0,
  lastCaptureAt: 0,
  prevSig: null,
  stream: null,
  videoTrack: null,
  wakeLock: null,
  demoTimer: null,
  demoIdx: 0,
};

function persistState() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      langCode: state.langCode,
      mtModelId: state.mtModelId,
      recModelId: state.recModelId,
      detModelId: state.detModelId,
      mode: state.mode,
      highContrast: state.highContrast,
      locked: state.locked,
      showSrc: state.showSrc,
      roi: state.roi,
    }));
  } catch {}
}

// Offscreen canvases for ROI cropping & ultra-fast frame change detection
const cropCanvas = document.createElement('canvas');
const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });
const sigCanvas = document.createElement('canvas');
sigCanvas.width = 64;
sigCanvas.height = 16;
const sigCtx = sigCanvas.getContext('2d', { willReadFrequently: true });

// Spawn dedicated workers
const ocrWorker = new Worker('/workers/ocr.worker.js', { type: 'module' });
const mtWorker = new Worker('/workers/mt.worker.js');

function getLang(code) {
  return (
    state.manifest.languages.find((l) => l.code === code) ||
    state.manifest.languages[0]
  );
}

function getDetModel(id) {
  return (
    state.manifest.detModels.find((m) => m.id === id) ||
    state.manifest.detModels[0]
  );
}

function getRecModel(id) {
  return (
    state.manifest.recModels.find((m) => m.id === id) ||
    state.manifest.recModels[0]
  );
}

function getActiveSelection() {
  const lang = getLang(state.langCode);
  const mtModel =
    lang.mtModels.find((m) => m.id === state.mtModelId) || lang.mtModels[0];
  const recModel =
    state.manifest.recModels.find((m) => m.id === state.recModelId) ||
    getRecModel(lang.defaultRec);
  const detModel =
    state.manifest.detModels.find((m) => m.id === state.detModelId) ||
    getDetModel(lang.defaultDet);

  state.langCode = lang.code;
  state.mtModelId = mtModel.id;
  state.recModelId = recModel.id;
  state.detModelId = detModel.id;
  return { lang, mtModel, recModel, detModel };
}

function setStatus(kind, label) {
  statusDot.className = `dot ${kind}`;
  statusText.textContent = label;
}

function showError(msg) {
  setStatus('error', 'Error');
  loaderCard.classList.remove('hidden');
  loaderError.textContent = msg;
  loaderError.classList.remove('hidden');
}

function loadActiveSelection(isSwap = false) {
  const { lang, mtModel, recModel, detModel } = getActiveSelection();

  state.ocrReady = false;
  state.mtReady = false;
  state.ocrBusy = false;
  state.mtBusy = false;
  state.lastOcrText = '';
  state.lastTranslatedText = '';
  state.prevSig = null;

  langPillLabel.textContent = `${lang.shortLabel} → EN`;
  roiLabel.textContent = `AIM AT ${lang.name.toUpperCase()} CAPTIONS`;
  loaderTitle.textContent = isSwap
    ? `Switching to ${lang.name}`
    : `Preparing ${lang.name} → English`;
  ocrLabel.textContent = `OCR · ${recModel.id}`;
  mtLabel.textContent = `MT · ${mtModel.id}`;
  ocrPct.textContent = '0%';
  ocrBar.style.width = '0%';
  mtPct.textContent = '0%';
  mtBar.style.width = '0%';
  loaderError.classList.add('hidden');
  loaderCard.classList.remove('hidden');
  setStatus('loading', 'Loading…');

  ocrWorker.postMessage({ type: 'load', detModel, recModel });
  mtWorker.postMessage({
    type: 'load',
    sourceLang: lang.bergamotCode,
    mtModel,
  });

  if (state.demoMode) {
    state.demoIdx = 0;
    drawDemoFrame(lang.demoLines[0]);
  }
}

function checkBothReady() {
  if (!state.ocrReady || !state.mtReady) return;
  loaderCard.classList.add('hidden');
  const liveLabel = state.demoMode ? 'Demo' : 'Live';
  setStatus(state.paused ? 'paused' : 'ready', state.paused ? 'Paused' : liveLabel);

  if (state.demoMode) {
    startDemoMode();
  } else if (!state.cameraStarted) {
    startCamera().catch(() => {
      cameraPrompt.classList.remove('hidden');
    });
  }
}

ocrWorker.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'status') {
    const pct = Math.round((msg.progress || 0) * 100);
    ocrPct.textContent = `${pct}%`;
    ocrBar.style.width = `${pct}%`;
  } else if (msg.type === 'ready') {
    state.ocrReady = true;
    ocrPct.textContent = '100%';
    ocrBar.style.width = '100%';
    window.__ocrInfo = msg;
    checkBothReady();
  } else if (msg.type === 'error') {
    showError(`OCR error: ${msg.message}`);
  } else if (msg.type === 'result') {
    state.ocrBusy = false;
    state.lastOcrMs = msg.totalMs;
    drawDetectedBoxes(msg.boxes || []);
    handleOcrResult(msg);
  } else if (msg.type === 'ocr-error') {
    state.ocrBusy = false;
    console.warn('OCR frame error:', msg.message);
  }
};

mtWorker.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'status') {
    const pct = Math.round((msg.progress || 0) * 100);
    mtPct.textContent = `${pct}%`;
    mtBar.style.width = `${pct}%`;
  } else if (msg.type === 'ready') {
    state.mtReady = true;
    mtPct.textContent = '100%';
    mtBar.style.width = '100%';
    window.__mtInfo = msg;
    checkBothReady();
  } else if (msg.type === 'error') {
    showError(`Translator error: ${msg.message}`);
  } else if (msg.type === 'result') {
    state.mtBusy = false;
    state.lastMtMs = msg.ms;
    if (msg.sourceText === state.lastOcrText) {
      state.lastTranslatedText = msg.translatedText;
      translatedTextEl.textContent = msg.translatedText || '…';
      captionDock.classList.remove('empty');
    }
    updateLatencyBadge(msg.cached);
    window.__lastResult = {
      langCode: state.langCode,
      sourceText: msg.sourceText,
      translatedText: msg.translatedText,
      ocrMs: state.lastOcrMs,
      mtMs: msg.ms,
      cached: msg.cached,
      totalMs: state.lastOcrMs + msg.ms,
    };
  } else if (msg.type === 'translate-error') {
    state.mtBusy = false;
    console.warn('MT error:', msg.message);
  }
};

function updateLatencyBadge(cached = false) {
  const total = state.lastOcrMs + state.lastMtMs;
  const mtText = cached ? '0*' : `${state.lastMtMs}`;
  latencyBadge.textContent = `${state.lastOcrMs}+${mtText}=${total}ms`;
}

function normalizeSource(s) {
  return s
    .replace(/[\s\u3000]+/g, ' ')
    .replace(/[·•・]/g, '')
    .trim();
}

function handleOcrResult(msg) {
  const cleaned = normalizeSource(msg.text || '');
  const now = performance.now();

  if (!cleaned) {
    if (now - state.lastNonEmptyAt > 500) {
      state.lastOcrText = '';
      sourceTextEl.textContent = '';
      captionDock.classList.add('empty');
    }
    updateLatencyBadge(false);
    return;
  }

  state.lastNonEmptyAt = now;
  captionDock.classList.remove('empty');

  if (cleaned === state.lastOcrText) {
    updateLatencyBadge(true);
    return;
  }

  state.lastOcrText = cleaned;
  sourceTextEl.textContent = cleaned;
  state.mtBusy = true;
  mtWorker.postMessage({
    type: 'translate',
    id: msg.id,
    text: cleaned,
  });
}

function drawDetectedBoxes(boxes) {
  const rect = roiBox.getBoundingClientRect();
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  if (boxOverlay.width !== w || boxOverlay.height !== h) {
    boxOverlay.width = w;
    boxOverlay.height = h;
  }
  const ctx = boxOverlay.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  if (!boxes.length) return;
  ctx.strokeStyle = 'rgba(34, 197, 94, 0.85)';
  ctx.lineWidth = 2;
  for (const b of boxes) {
    ctx.strokeRect(b.x * w, b.y * h, b.w * w, b.h * h);
  }
}

// Language & Model Selector Sheet
function populateModelDropdowns(langCode, keepOverrides = false) {
  const lang = getLang(langCode);

  selectMtModel.innerHTML = '';
  for (const m of lang.mtModels) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.label;
    selectMtModel.appendChild(opt);
  }
  selectMtModel.value =
    keepOverrides && lang.mtModels.some((m) => m.id === state.mtModelId)
      ? state.mtModelId
      : lang.mtModels[0].id;

  selectRecModel.innerHTML = '';
  // Put compatible OCR recognizers first, then others
  const compatSet = new Set(lang.compatibleRecs || [lang.defaultRec]);
  const sortedRecs = [
    ...state.manifest.recModels.filter((m) => compatSet.has(m.id)),
    ...state.manifest.recModels.filter((m) => !compatSet.has(m.id)),
  ];
  for (const m of sortedRecs) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = compatSet.has(m.id) ? `★ ${m.label}` : m.label;
    selectRecModel.appendChild(opt);
  }
  selectRecModel.value =
    keepOverrides && state.recModelId ? state.recModelId : lang.defaultRec;

  selectDetModel.innerHTML = '';
  for (const m of state.manifest.detModels) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = m.label;
    selectDetModel.appendChild(opt);
  }
  selectDetModel.value =
    keepOverrides && state.detModelId ? state.detModelId : lang.defaultDet;
}

function renderLangGrid() {
  langGrid.innerHTML = '';
  for (const lang of state.manifest.languages) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `lang-card${lang.code === state.draftLangCode ? ' selected' : ''}`;
    btn.dataset.lang = lang.code;
    btn.innerHTML = `<span class="native">${lang.nativeName}</span><span class="en">${lang.name}</span>`;
    btn.addEventListener('click', () => {
      state.draftLangCode = lang.code;
      renderLangGrid();
      populateModelDropdowns(lang.code, false);
    });
    langGrid.appendChild(btn);
  }
}

function openPicker() {
  if (!state.manifest) return;
  state.draftLangCode = state.langCode;
  renderLangGrid();
  populateModelDropdowns(state.langCode, true);
  pickerBackdrop.classList.remove('hidden');
  btnLangPicker.setAttribute('aria-expanded', 'true');
}

function closePicker() {
  pickerBackdrop.classList.add('hidden');
  btnLangPicker.setAttribute('aria-expanded', 'false');
}

btnLangPicker.addEventListener('click', openPicker);
$('btnClosePicker').addEventListener('click', closePicker);
pickerBackdrop.addEventListener('click', (e) => {
  if (e.target === pickerBackdrop) closePicker();
});

$('btnApplyModels').addEventListener('click', () => {
  state.langCode = state.draftLangCode || state.langCode;
  state.mtModelId = selectMtModel.value;
  state.recModelId = selectRecModel.value;
  state.detModelId = selectDetModel.value;
  persistState();
  closePicker();
  loadActiveSelection(true);
});

// Programmatic switch helper for tests
window.__switchLanguage = (langCode, overrides = {}) => {
  const lang = getLang(langCode);
  state.langCode = lang.code;
  state.mtModelId = overrides.mtModelId || lang.mtModels[0].id;
  state.recModelId = overrides.recModelId || lang.defaultRec;
  state.detModelId = overrides.detModelId || lang.defaultDet;
  persistState();
  loadActiveSelection(true);
};

// ROI layout + caption dock positioning
function applyRoiLayout() {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const { x, y, w, h } = state.roi;
  const left = Math.round(x * vw);
  const top = Math.round(y * vh);
  const width = Math.round(w * vw);
  const height = Math.round(h * vh);

  roiBox.style.left = `${left}px`;
  roiBox.style.top = `${top}px`;
  roiBox.style.width = `${width}px`;
  roiBox.style.height = `${height}px`;

  const dockHeight = captionDock.offsetHeight || 96;
  const margin = 14;
  if (top - dockHeight - margin > 64) {
    captionDock.style.top = `${top - dockHeight - margin}px`;
    captionDock.style.bottom = 'auto';
  } else {
    captionDock.style.top = `${Math.min(vh - dockHeight - 90, top + height + margin)}px`;
    captionDock.style.bottom = 'auto';
  }
}

let dragState = null;

function onPointerDownRoi(e) {
  if (state.locked) return;
  const handle = e.target.dataset?.handle || 'move';
  e.preventDefault();
  roiBox.setPointerCapture?.(e.pointerId);
  dragState = {
    handle,
    startX: e.clientX,
    startY: e.clientY,
    startRoi: { ...state.roi },
  };
}

function onPointerMoveRoi(e) {
  if (!dragState) return;
  e.preventDefault();
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const dx = (e.clientX - dragState.startX) / vw;
  const dy = (e.clientY - dragState.startY) / vh;
  let { x, y, w, h } = dragState.startRoi;
  const minW = 0.24;
  const minH = 0.06;

  if (dragState.handle === 'move') {
    x = Math.min(1 - w, Math.max(0, x + dx));
    y = Math.min(1 - h, Math.max(0.06, y + dy));
  } else {
    if (dragState.handle.includes('w')) {
      const nx = Math.min(x + w - minW, Math.max(0, x + dx));
      w = w + (x - nx);
      x = nx;
    }
    if (dragState.handle.includes('e')) {
      w = Math.min(1 - x, Math.max(minW, w + dx));
    }
    if (dragState.handle.includes('n')) {
      const ny = Math.min(y + h - minH, Math.max(0.06, y + dy));
      h = h + (y - ny);
      y = ny;
    }
    if (dragState.handle.includes('s')) {
      h = Math.min(0.92 - y, Math.max(minH, h + dy));
    }
  }

  state.roi = { x, y, w, h };
  applyRoiLayout();
}

function onPointerUpRoi() {
  if (!dragState) return;
  dragState = null;
  persistState();
}

roiBox.addEventListener('pointerdown', onPointerDownRoi);
window.addEventListener('pointermove', onPointerMoveRoi);
window.addEventListener('pointerup', onPointerUpRoi);
window.addEventListener('resize', applyRoiLayout);

function getSourceCropRect(srcW, srcH) {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const scale = Math.max(vw / srcW, vh / srcH);
  const renderedW = srcW * scale;
  const renderedH = srcH * scale;
  const offsetX = (renderedW - vw) * 0.5;
  const offsetY = (renderedH - vh) * 0.5;

  const rx = state.roi.x * vw;
  const ry = state.roi.y * vh;
  const rw = state.roi.w * vw;
  const rh = state.roi.h * vh;

  const sx = Math.max(0, Math.round((rx + offsetX) / scale));
  const sy = Math.max(0, Math.round((ry + offsetY) / scale));
  const sw = Math.min(srcW - sx, Math.max(16, Math.round(rw / scale)));
  const sh = Math.min(srcH - sy, Math.max(16, Math.round(rh / scale)));
  return { sx, sy, sw, sh };
}

function hasVisualChange(sourceEl, sx, sy, sw, sh) {
  sigCtx.drawImage(sourceEl, sx, sy, sw, sh, 0, 0, 64, 16);
  const d = sigCtx.getImageData(0, 0, 64, 16).data;
  const cur = new Uint8Array(64 * 16);
  for (let i = 0, p = 0; i < cur.length; i++, p += 4) {
    cur[i] = (d[p] * 77 + d[p + 1] * 150 + d[p + 2] * 29) >> 8;
  }
  if (!state.prevSig) {
    state.prevSig = cur;
    return true;
  }
  let diffSum = 0;
  for (let i = 0; i < cur.length; i++) {
    const delta = Math.abs(cur[i] - state.prevSig[i]);
    if (delta > 18) diffSum += delta;
  }
  const meanDiff = diffSum / cur.length;
  if (meanDiff > 2.2) {
    state.prevSig = cur;
    return true;
  }
  return false;
}

function tick() {
  requestAnimationFrame(tick);
  if (state.paused || !state.ocrReady || !state.mtReady || state.ocrBusy) return;

  const now = performance.now();
  if (now - state.lastCaptureAt < 40) return;

  let sourceEl = null;
  let srcW = 0;
  let srcH = 0;

  if (state.demoMode) {
    sourceEl = demoCanvas;
    srcW = demoCanvas.width;
    srcH = demoCanvas.height;
  } else if (video.readyState >= 2 && video.videoWidth > 0) {
    sourceEl = video;
    srcW = video.videoWidth;
    srcH = video.videoHeight;
  } else {
    return;
  }

  const { sx, sy, sw, sh } = getSourceCropRect(srcW, srcH);
  const changed = hasVisualChange(sourceEl, sx, sy, sw, sh);
  if (!changed && now - state.lastCaptureAt < 450) return;

  state.lastCaptureAt = now;

  const maxCropW = 640;
  const scale = Math.min(1, maxCropW / sw);
  const outW = Math.max(32, Math.round(sw * scale));
  const outH = Math.max(24, Math.round(sh * scale));

  if (cropCanvas.width !== outW || cropCanvas.height !== outH) {
    cropCanvas.width = outW;
    cropCanvas.height = outH;
  }
  cropCtx.drawImage(sourceEl, sx, sy, sw, sh, 0, 0, outW, outH);
  const imgData = cropCtx.getImageData(0, 0, outW, outH);

  state.ocrBusy = true;
  const id = ++state.seqId;
  const buf = imgData.data.buffer;
  ocrWorker.postMessage(
    {
      type: 'ocr',
      id,
      buffer: buf,
      width: outW,
      height: outH,
      mode: state.mode,
      highContrast: state.highContrast,
    },
    [buf]
  );
}

async function startCamera() {
  stopDemoMode();
  if (!navigator.mediaDevices?.getUserMedia) {
    cameraPromptMsg.textContent =
      'Camera API unavailable (Brave requires HTTPS for camera access on LAN IPs). You can still try Demo Mode.';
    cameraPrompt.classList.remove('hidden');
    throw new Error('getUserMedia unavailable');
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: { ideal: 'environment' },
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 30, max: 30 },
    },
  });
  state.stream = stream;
  state.videoTrack = stream.getVideoTracks()[0] || null;
  state.cameraStarted = true;
  video.srcObject = stream;
  video.classList.remove('hidden');
  demoCanvas.classList.add('hidden');
  cameraPrompt.classList.add('hidden');

  await video.play();
  setStatus('ready', 'Live');
  setupCameraZoom();
  requestWakeLock();
}

function setupCameraZoom() {
  zoomRow.classList.add('hidden');
  if (!state.videoTrack?.getCapabilities) return;
  try {
    const caps = state.videoTrack.getCapabilities();
    if (caps.zoom && caps.zoom.max > caps.zoom.min) {
      zoomSlider.min = caps.zoom.min;
      zoomSlider.max = Math.min(caps.zoom.max, 5);
      zoomSlider.step = caps.zoom.step || 0.1;
      const settings = state.videoTrack.getSettings();
      const cur = settings.zoom || caps.zoom.min;
      zoomSlider.value = cur;
      zoomVal.textContent = `${Number(cur).toFixed(1)}×`;
      zoomRow.classList.remove('hidden');
    }
    if (caps.focusMode?.includes('continuous')) {
      state.videoTrack.applyConstraints({ advanced: [{ focusMode: 'continuous' }] }).catch(() => {});
    }
  } catch {}
}

zoomSlider.addEventListener('input', () => {
  const z = Number(zoomSlider.value);
  zoomVal.textContent = `${z.toFixed(1)}×`;
  state.videoTrack?.applyConstraints({ advanced: [{ zoom: z }] }).catch(() => {});
});

async function requestWakeLock() {
  try {
    if ('wakeLock' in navigator && !state.wakeLock) {
      state.wakeLock = await navigator.wakeLock.request('screen');
      state.wakeLock.addEventListener('release', () => { state.wakeLock = null; });
    }
  } catch {}
}

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && !state.paused) {
    requestWakeLock();
  }
});

function drawDemoFrame(line) {
  const vw = Math.max(320, window.innerWidth);
  const vh = Math.max(320, window.innerHeight);
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(vw * dpr);
  const h = Math.round(vh * dpr);
  if (demoCanvas.width !== w || demoCanvas.height !== h) {
    demoCanvas.width = w;
    demoCanvas.height = h;
  }
  const ctx = demoCanvas.getContext('2d');
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, '#0f172a');
  grad.addColorStop(0.65, '#1e293b');
  grad.addColorStop(1, '#020617');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.fillStyle = 'rgba(56, 189, 248, 0.08)';
  ctx.beginPath();
  ctx.arc(w * 0.35 + (state.demoIdx * 60) % (w * 0.3), h * 0.3, Math.min(w, h) * 0.25, 0, Math.PI * 2);
  ctx.fill();

  const subY = Math.round((state.roi.y + state.roi.h * 0.5) * h);
  const maxTextW = state.roi.w * w * 0.88;
  let fontSize = Math.round(Math.min(48 * dpr, state.roi.h * h * 0.42));
  const fontStack = '"Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans CJK KR", "PingFang SC", "Microsoft YaHei", "Segoe UI", sans-serif';
  ctx.font = `bold ${fontSize}px ${fontStack}`;
  const measured = ctx.measureText(line).width;
  if (measured > maxTextW && measured > 0) {
    fontSize = Math.max(16, Math.floor(fontSize * (maxTextW / measured)));
    ctx.font = `bold ${fontSize}px ${fontStack}`;
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.lineWidth = Math.max(4, Math.round(fontSize * 0.16));
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.92)';
  ctx.strokeText(line, w / 2, subY);
  ctx.fillStyle = '#ffffff';
  ctx.fillText(line, w / 2, subY);
}

function startDemoMode() {
  state.demoMode = true;
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
    state.videoTrack = null;
    state.cameraStarted = false;
  }
  video.classList.add('hidden');
  demoCanvas.classList.remove('hidden');
  cameraPrompt.classList.add('hidden');
  zoomRow.classList.add('hidden');
  $('btnDemo').classList.add('active');
  setStatus('ready', 'Demo');

  const lines = getLang(state.langCode).demoLines;
  state.prevSig = null;
  drawDemoFrame(lines[state.demoIdx % lines.length]);
  clearInterval(state.demoTimer);
  state.demoTimer = setInterval(() => {
    if (state.paused) return;
    const curLines = getLang(state.langCode).demoLines;
    state.demoIdx = (state.demoIdx + 1) % curLines.length;
    drawDemoFrame(curLines[state.demoIdx]);
  }, 2600);
}

function stopDemoMode() {
  state.demoMode = false;
  clearInterval(state.demoTimer);
  state.demoTimer = null;
  $('btnDemo').classList.remove('active');
}

window.__setDemoText = (text) => {
  clearInterval(state.demoTimer);
  state.demoMode = true;
  video.classList.add('hidden');
  demoCanvas.classList.remove('hidden');
  cameraPrompt.classList.add('hidden');
  state.prevSig = null;
  drawDemoFrame(text);
};

function syncButtons() {
  $('btnPause').textContent = state.paused ? 'Resume' : 'Pause';
  $('btnPause').classList.toggle('primary', !state.paused);
  $('btnMode').textContent = state.mode === 'direct' ? 'Turbo 1L' : 'Auto';
  $('btnMode').classList.toggle('active', state.mode === 'direct');
  $('btnContrast').classList.toggle('active', state.highContrast);
  $('btnLock').classList.toggle('active', state.locked);
  $('btnLock').textContent = state.locked ? 'Unlock' : 'Lock Box';
  roiBox.classList.toggle('locked', state.locked);
  $('btnShowSrc').classList.toggle('active', state.showSrc);
  sourceTextEl.classList.toggle('hidden-src', !state.showSrc);
  appEl.classList.toggle('cinema', state.cinema);
}

$('btnPause').addEventListener('click', () => {
  state.paused = !state.paused;
  setStatus(state.paused ? 'paused' : 'ready', state.paused ? 'Paused' : (state.demoMode ? 'Demo' : 'Live'));
  syncButtons();
});

$('btnMode').addEventListener('click', () => {
  state.mode = state.mode === 'det-rec' ? 'direct' : 'det-rec';
  state.prevSig = null;
  persistState();
  syncButtons();
});

$('btnContrast').addEventListener('click', () => {
  state.highContrast = !state.highContrast;
  state.prevSig = null;
  persistState();
  syncButtons();
});

$('btnLock').addEventListener('click', () => {
  state.locked = !state.locked;
  persistState();
  syncButtons();
});

$('btnShowSrc').addEventListener('click', () => {
  state.showSrc = !state.showSrc;
  persistState();
  syncButtons();
});

$('btnCinema').addEventListener('click', () => {
  state.cinema = !state.cinema;
  syncButtons();
});

$('btnDemo').addEventListener('click', () => {
  if (state.demoMode) {
    startCamera().catch(() => {
      cameraPrompt.classList.remove('hidden');
    });
  } else {
    startDemoMode();
  }
});

$('btnStartCam').addEventListener('click', () => {
  startCamera().catch((err) => {
    cameraPromptMsg.textContent = `Camera error: ${err?.message || err}`;
  });
});

$('btnStartDemo').addEventListener('click', () => {
  startDemoMode();
});

// Boot
async function boot() {
  syncButtons();
  applyRoiLayout();
  try {
    const res = await fetch('/models-manifest.json');
    if (!res.ok) throw new Error(`Manifest fetch failed: ${res.status}`);
    state.manifest = await res.json();
    loadActiveSelection(false);
    requestAnimationFrame(tick);
  } catch (err) {
    showError(err?.message || String(err));
  }
}

boot();
