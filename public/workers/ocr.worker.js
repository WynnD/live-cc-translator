// Dedicated OCR Web Worker — PP-OCRv4 / PP-OCRv5 mobile models via ONNX Runtime Web
// Supports live hot-swapping of detector & recognizer models, 100% on-device with Cache API.
import * as ort from '/vendor/ort/ort.min.mjs';

const CACHE_NAME = 'live-cc-models-v1';

let ortConfigured = false;
let threads = 1;
let detSession = null;
let recSession = null;
let currentDetId = null;
let currentRecId = null;
let dictChars = [];
let ready = false;
let loadSeq = 0;

function ensureOrtConfig() {
  if (ortConfigured) return;
  ort.env.wasm.wasmPaths = '/vendor/ort/';
  ort.env.wasm.simd = true;
  threads = self.crossOriginIsolated
    ? Math.min(Math.max(navigator.hardwareConcurrency || 4, 2), 4)
    : 1;
  ort.env.wasm.numThreads = threads;
  ortConfigured = true;
}

async function fetchCachedBytes(url, onProgress) {
  let cache = null;
  try {
    if (typeof caches !== 'undefined') {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        onProgress?.(buf.byteLength, buf.byteLength);
        return new Uint8Array(buf);
      }
    }
  } catch {}

  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch ${url}: ${res.status}`);
  const total = Number(res.headers.get('content-length') || 0);

  if (!res.body || !total) {
    const buf = await res.arrayBuffer();
    if (cache) {
      try {
        await cache.put(url, new Response(buf.slice(0), { headers: res.headers }));
      } catch {}
    }
    onProgress?.(buf.byteLength, buf.byteLength);
    return new Uint8Array(buf);
  }

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress?.(loaded, total);
  }
  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }
  if (cache) {
    try {
      await cache.put(
        url,
        new Response(merged.buffer.slice(0), {
          headers: { 'Content-Type': res.headers.get('content-type') || 'application/octet-stream' },
        })
      );
    } catch {}
  }
  return merged;
}

async function loadModels({ detModel, recModel }) {
  const mySeq = ++loadSeq;
  ready = false;
  ensureOrtConfig();

  try {
    const needDet = !detSession || currentDetId !== detModel.id;
    const needRec = !recSession || currentRecId !== recModel.id;

    if (!needDet && !needRec) {
      ready = true;
      postMessage({
        type: 'ready',
        detId: currentDetId,
        recId: currentRecId,
        provider: `wasm(${threads}T)`,
        threads,
        crossOriginIsolated: !!self.crossOriginIsolated,
      });
      return;
    }

    postMessage({
      type: 'status',
      stage: 'downloading',
      message: `Loading ${recModel.label}...`,
      progress: 0,
    });

    const totalExpected =
      (needDet ? detModel.size || 4_800_000 : 0) +
      (needRec ? (recModel.size || 10_000_000) + (recModel.dictSize || 25_000) : 0);
    const loadedMap = { det: 0, rec: 0, dict: 0 };
    const report = () => {
      if (mySeq !== loadSeq) return;
      const done = loadedMap.det + loadedMap.rec + loadedMap.dict;
      postMessage({
        type: 'status',
        stage: 'downloading',
        progress: totalExpected > 0 ? Math.min(0.95, done / totalExpected) : 0.95,
      });
    };

    const [detBytes, recBytes, dictBytes] = await Promise.all([
      needDet ? fetchCachedBytes(detModel.path, (l) => { loadedMap.det = l; report(); }) : Promise.resolve(null),
      needRec ? fetchCachedBytes(recModel.path, (l) => { loadedMap.rec = l; report(); }) : Promise.resolve(null),
      needRec ? fetchCachedBytes(recModel.dictPath, (l) => { loadedMap.dict = l; report(); }) : Promise.resolve(null),
    ]);

    if (mySeq !== loadSeq) return;

    postMessage({ type: 'status', stage: 'compiling', message: 'Initializing OCR runtime...', progress: 0.96 });

    const sessionOpts = {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      enableCpuMemArena: true,
      enableMemPattern: true,
    };

    if (needDet) {
      if (detSession) {
        try { await detSession.release(); } catch {}
        detSession = null;
      }
      detSession = await ort.InferenceSession.create(detBytes, sessionOpts);
      currentDetId = detModel.id;
      const dummyDet = new ort.Tensor('float32', new Float32Array(3 * 64 * 256), [1, 3, 64, 256]);
      await detSession.run({ [detSession.inputNames[0]]: dummyDet });
    }

    if (needRec) {
      if (recSession) {
        try { await recSession.release(); } catch {}
        recSession = null;
      }
      const dictText = new TextDecoder('utf-8').decode(dictBytes);
      dictChars = dictText.replace(/\r/g, '').split('\n');
      if (dictChars.length > 0 && dictChars[dictChars.length - 1] === '') {
        dictChars.pop();
      }
      recSession = await ort.InferenceSession.create(recBytes, sessionOpts);
      currentRecId = recModel.id;
      const dummyRec = new ort.Tensor('float32', new Float32Array(3 * 48 * 160), [1, 3, 48, 160]);
      await recSession.run({ [recSession.inputNames[0]]: dummyRec });
    }

    if (mySeq !== loadSeq) return;

    ready = true;
    postMessage({
      type: 'ready',
      detId: currentDetId,
      recId: currentRecId,
      provider: `wasm(${threads}T)`,
      threads,
      crossOriginIsolated: !!self.crossOriginIsolated,
    });
  } catch (err) {
    if (mySeq !== loadSeq) return;
    postMessage({ type: 'error', message: err?.message || String(err) });
  }
}

// BGR ImageNet normalize for PP-OCR Det
function preprocessDet(rgba, srcW, srcH, dstW, dstH, highContrast) {
  const planeSize = dstW * dstH;
  const out = new Float32Array(3 * planeSize);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  const meanB = 0.406, meanG = 0.456, meanR = 0.485;
  const stdB = 0.225, stdG = 0.224, stdR = 0.229;

  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y + 0.5) * scaleY));
    const rowOff = sy * srcW;
    const dstRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x + 0.5) * scaleX));
      const idx = (rowOff + sx) << 2;
      let r = rgba[idx] / 255;
      let g = rgba[idx + 1] / 255;
      let b = rgba[idx + 2] / 255;
      if (highContrast) {
        r = Math.min(1, Math.max(0, (r - 0.35) * 1.85 + 0.5));
        g = Math.min(1, Math.max(0, (g - 0.35) * 1.85 + 0.5));
        b = Math.min(1, Math.max(0, (b - 0.35) * 1.85 + 0.5));
      }
      const p = dstRow + x;
      out[p] = (b - meanB) / stdB;
      out[planeSize + p] = (g - meanG) / stdG;
      out[2 * planeSize + p] = (r - meanR) / stdR;
    }
  }
  return out;
}

// Connected-component DBNet box extraction on probability map
function extractBoxes(probMap, mapW, mapH, srcW, srcH) {
  const thresh = 0.3;
  const boxThresh = 0.45;
  const visited = new Uint8Array(mapW * mapH);
  const queue = new Int32Array(mapW * mapH);
  const boxes = [];

  for (let y = 0; y < mapH; y++) {
    const rowOff = y * mapW;
    for (let x = 0; x < mapW; x++) {
      const startIdx = rowOff + x;
      if (visited[startIdx] || probMap[startIdx] <= thresh) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = startIdx;
      visited[startIdx] = 1;

      let minX = x, maxX = x, minY = y, maxY = y;
      let count = 0;
      let scoreSum = 0;

      while (head < tail) {
        const cur = queue[head++];
        const cy = (cur / mapW) | 0;
        const cx = cur - cy * mapW;
        count++;
        scoreSum += probMap[cur];
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        if (cx > 0) {
          const n = cur - 1;
          if (!visited[n] && probMap[n] > thresh) { visited[n] = 1; queue[tail++] = n; }
        }
        if (cx + 1 < mapW) {
          const n = cur + 1;
          if (!visited[n] && probMap[n] > thresh) { visited[n] = 1; queue[tail++] = n; }
        }
        if (cy > 0) {
          const n = cur - mapW;
          if (!visited[n] && probMap[n] > thresh) { visited[n] = 1; queue[tail++] = n; }
        }
        if (cy + 1 < mapH) {
          const n = cur + mapW;
          if (!visited[n] && probMap[n] > thresh) { visited[n] = 1; queue[tail++] = n; }
        }
      }

      if (count < 10) continue;
      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      if (bw < 4 || bh < 4) continue;
      const avgScore = scoreSum / count;
      if (avgScore < boxThresh) continue;

      const padY = Math.max(2, bh * 0.42);
      const padX = Math.max(3, bh * 0.48);

      const x0 = Math.max(0, Math.floor(((minX - padX) / mapW) * srcW));
      const y0 = Math.max(0, Math.floor(((minY - padY) / mapH) * srcH));
      const x1 = Math.min(srcW, Math.ceil(((maxX + 1 + padX) / mapW) * srcW));
      const y1 = Math.min(srcH, Math.ceil(((maxY + 1 + padY) / mapH) * srcH));

      if (x1 - x0 >= 8 && y1 - y0 >= 8) {
        boxes.push({ x0, y0, x1, y1, score: avgScore });
      }
    }
  }

  if (boxes.length === 0) return boxes;

  boxes.sort((a, b) => a.y0 - b.y0);
  const lines = [];
  for (const box of boxes) {
    const cy = (box.y0 + box.y1) * 0.5;
    const h = box.y1 - box.y0;
    let placed = false;
    for (const line of lines) {
      const lcy = (line.y0 + line.y1) * 0.5;
      const lh = line.y1 - line.y0;
      if (Math.abs(cy - lcy) < Math.max(h, lh) * 0.55) {
        line.items.push(box);
        line.y0 = Math.min(line.y0, box.y0);
        line.y1 = Math.max(line.y1, box.y1);
        placed = true;
        break;
      }
    }
    if (!placed) {
      lines.push({ y0: box.y0, y1: box.y1, items: [box] });
    }
  }

  const merged = [];
  for (const line of lines) {
    line.items.sort((a, b) => a.x0 - b.x0);
    let cur = { ...line.items[0] };
    for (let i = 1; i < line.items.length; i++) {
      const next = line.items[i];
      const h = Math.max(cur.y1 - cur.y0, next.y1 - next.y0);
      if (next.x0 - cur.x1 <= h * 0.9) {
        cur.x0 = Math.min(cur.x0, next.x0);
        cur.y0 = Math.min(cur.y0, next.y0);
        cur.x1 = Math.max(cur.x1, next.x1);
        cur.y1 = Math.max(cur.y1, next.y1);
        cur.score = Math.max(cur.score, next.score);
      } else {
        merged.push(cur);
        cur = { ...next };
      }
    }
    merged.push(cur);
  }

  return merged;
}

// Bilinear crop & resize to height 48, BGR [-1, 1] for PP-OCRv4 & PP-OCRv5 Rec
function preprocessRec(rgba, srcW, srcH, box, highContrast) {
  const cropW = Math.max(1, box.x1 - box.x0);
  const cropH = Math.max(1, box.y1 - box.y0);
  const dstH = 48;
  const aspect = cropW / cropH;
  const rawDstW = Math.round(dstH * aspect);
  const dstW = Math.max(32, Math.min(768, Math.ceil(rawDstW / 8) * 8));
  const actualW = Math.min(dstW, Math.max(1, rawDstW));

  const planeSize = dstW * dstH;
  const out = new Float32Array(3 * planeSize);
  const scaleX = cropW / actualW;
  const scaleY = cropH / dstH;

  for (let y = 0; y < dstH; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = Math.max(0, Math.min(cropH - 1, Math.floor(fy)));
    const y1 = Math.min(cropH - 1, y0 + 1);
    const wy = Math.max(0, fy - y0);
    const wy0 = 1 - wy;
    const row0 = (box.y0 + y0) * srcW;
    const row1 = (box.y0 + y1) * srcW;
    const dstRow = y * dstW;
    for (let x = 0; x < actualW; x++) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = Math.max(0, Math.min(cropW - 1, Math.floor(fx)));
      const x1 = Math.min(cropW - 1, x0 + 1);
      const wx = Math.max(0, fx - x0);
      const wx0 = 1 - wx;

      const i00 = (row0 + box.x0 + x0) << 2;
      const i10 = (row0 + box.x0 + x1) << 2;
      const i01 = (row1 + box.x0 + x0) << 2;
      const i11 = (row1 + box.x0 + x1) << 2;

      const w00 = wx0 * wy0;
      const w10 = wx * wy0;
      const w01 = wx0 * wy;
      const w11 = wx * wy;

      let r = (rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11) / 255;
      let g = (rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11) / 255;
      let b = (rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11) / 255;
      if (highContrast) {
        r = Math.min(1, Math.max(0, (r - 0.35) * 1.85 + 0.5));
        g = Math.min(1, Math.max(0, (g - 0.35) * 1.85 + 0.5));
        b = Math.min(1, Math.max(0, (b - 0.35) * 1.85 + 0.5));
      }
      const p = dstRow + x;
      out[p] = (b - 0.5) / 0.5;
      out[planeSize + p] = (g - 0.5) / 0.5;
      out[2 * planeSize + p] = (r - 0.5) / 0.5;
    }
  }
  return { data: out, dstW, dstH };
}

function decodeCTC(logits, timesteps, numClasses) {
  let prevIdx = 0;
  let text = '';
  let confSum = 0;
  let charCount = 0;

  for (let t = 0; t < timesteps; t++) {
    const base = t * numClasses;
    let bestIdx = 0;
    let bestVal = logits[base];
    for (let c = 1; c < numClasses; c++) {
      const v = logits[base + c];
      if (v > bestVal) {
        bestVal = v;
        bestIdx = c;
      }
    }
    if (bestIdx !== 0 && bestIdx !== prevIdx) {
      if (bestIdx <= dictChars.length) {
        text += dictChars[bestIdx - 1];
      } else if (bestIdx === dictChars.length + 1) {
        text += ' ';
      }
      confSum += bestVal;
      charCount++;
    }
    prevIdx = bestIdx;
  }

  return {
    text: text.trim(),
    confidence: charCount > 0 ? confSum / charCount : 0,
  };
}

async function recognizeFrame({ id, buffer, width, height, mode, highContrast }) {
  if (!ready || !detSession || !recSession) return;
  const rgba = new Uint8ClampedArray(buffer);
  const tStart = performance.now();
  let detMs = 0;
  let recMs = 0;
  let boxes = [];

  if (mode === 'direct') {
    boxes = [{ x0: 0, y0: 0, x1: width, y1: height, score: 1 }];
  } else {
    const tDet0 = performance.now();
    const maxDetW = 448;
    const maxDetH = 160;
    const scale = Math.min(1, maxDetW / width, maxDetH / height);
    const detW = Math.max(32, Math.round((width * scale) / 32) * 32);
    const detH = Math.max(32, Math.round((height * scale) / 32) * 32);

    const detData = preprocessDet(rgba, width, height, detW, detH, highContrast);
    const detTensor = new ort.Tensor('float32', detData, [1, 3, detH, detW]);
    const detOut = await detSession.run({ [detSession.inputNames[0]]: detTensor });
    const probMap = detOut[detSession.outputNames[0]].data;
    boxes = extractBoxes(probMap, detW, detH, width, height);
    detMs = performance.now() - tDet0;
  }

  const tRec0 = performance.now();
  const lines = [];
  let confTotal = 0;
  let validCount = 0;
  const normBoxes = [];

  const limitedBoxes = boxes.slice(0, 3);
  for (const box of limitedBoxes) {
    const { data, dstW, dstH } = preprocessRec(rgba, width, height, box, highContrast);
    const recTensor = new ort.Tensor('float32', data, [1, 3, dstH, dstW]);
    const recOut = await recSession.run({ [recSession.inputNames[0]]: recTensor });
    const outTensor = recOut[recSession.outputNames[0]];
    const [, timesteps, numClasses] = outTensor.dims;
    const decoded = decodeCTC(outTensor.data, timesteps, numClasses);
    if (decoded.text && decoded.confidence >= 0.5) {
      lines.push(decoded.text);
      confTotal += decoded.confidence;
      validCount++;
      normBoxes.push({
        x: box.x0 / width,
        y: box.y0 / height,
        w: (box.x1 - box.x0) / width,
        h: (box.y1 - box.y0) / height,
      });
    }
  }
  recMs = performance.now() - tRec0;

  const text = lines.join(' ').replace(/\s+/g, ' ').trim();
  const confidence = validCount > 0 ? confTotal / validCount : 0;

  postMessage({
    type: 'result',
    id,
    text,
    confidence,
    boxes: normBoxes,
    detMs: Math.round(detMs),
    recMs: Math.round(recMs),
    totalMs: Math.round(performance.now() - tStart),
  });
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'load') {
    await loadModels(msg);
  } else if (msg.type === 'ocr') {
    try {
      await recognizeFrame(msg);
    } catch (err) {
      postMessage({ type: 'ocr-error', id: msg.id, message: err?.message || String(err) });
    }
  }
};
