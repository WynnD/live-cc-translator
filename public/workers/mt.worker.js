// Dedicated Translation Web Worker — Mozilla Bergamot (Marian NMT int8 WASM) * -> en
// Supports live hot-swapping across any * -> English language pack (single or split vocab).
/* global loadBergamot */
importScripts('/vendor/bergamot-translator.js');

const CACHE_NAME = 'live-cc-models-v1';
const WASM_PATH = '/vendor/bergamot-translator.wasm';
const WASM_EXPECTED_SIZE = 4_960_506;

const MODEL_ALIGNMENTS = {
  model: 256,
  lex: 64,
  vocab: 64,
  srcvocab: 64,
  trgvocab: 64,
};

let bergamot = null;
let translationService = null;
let translationModel = null;
let allocatedMemories = [];
let currentModelId = null;
let ready = false;
let loadSeq = 0;

const MAX_CACHE = 256;
const translationCache = new Map();

function getCachedTranslation(key) {
  if (!translationCache.has(key)) return null;
  const val = translationCache.get(key);
  translationCache.delete(key);
  translationCache.set(key, val);
  return val;
}

function setCachedTranslation(key, val) {
  if (translationCache.has(key)) translationCache.delete(key);
  translationCache.set(key, val);
  if (translationCache.size > MAX_CACHE) {
    const oldest = translationCache.keys().next().value;
    translationCache.delete(oldest);
  }
}

async function fetchCachedBuffer(url, onProgress) {
  let cache = null;
  try {
    if (typeof caches !== 'undefined') {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        onProgress?.(buf.byteLength, buf.byteLength);
        return buf;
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
    return buf;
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
  return merged.buffer;
}

function generateTextConfig(config) {
  const indent = '            ';
  let result = '\n';
  for (const [k, v] of Object.entries(config)) {
    result += `${indent}${k}: ${v}\n`;
  }
  return result + indent;
}

function initBergamotWasm(wasmBinary) {
  return new Promise((resolve, reject) => {
    const instance = loadBergamot({
      INITIAL_MEMORY: 41_943_040,
      print: () => {},
      printErr: () => {},
      onAbort(what) {
        reject(new Error(`Bergamot WASM aborted: ${what}`));
      },
      onRuntimeInitialized: async () => {
        await Promise.resolve();
        resolve(instance);
      },
      wasmBinary,
    });
  });
}

function allocateAligned(mod, arrayBuffer, alignment) {
  const aligned = new mod.AlignedMemory(arrayBuffer.byteLength, alignment);
  aligned.getByteArrayView().set(new Uint8Array(arrayBuffer));
  return aligned;
}

function disposeCurrentModel() {
  if (translationModel) {
    try { translationModel.delete(); } catch {}
    translationModel = null;
  }
  for (const mem of allocatedMemories) {
    try { mem.delete(); } catch {}
  }
  allocatedMemories = [];
}

async function loadModel({ sourceLang, mtModel }) {
  const mySeq = ++loadSeq;
  ready = false;

  try {
    if (translationModel && currentModelId === mtModel.id) {
      ready = true;
      postMessage({ type: 'ready', modelId: currentModelId });
      return;
    }

    postMessage({
      type: 'status',
      stage: 'downloading',
      message: `Loading ${mtModel.label}...`,
      progress: 0,
    });

    const fileEntries = Object.entries(mtModel.files);
    const needWasm = !bergamot;
    const totalExpected =
      (needWasm ? WASM_EXPECTED_SIZE : 0) +
      fileEntries.reduce((acc, [, info]) => acc + (info.size || 0), 0);

    const loaded = { wasm: 0 };
    for (const [ft] of fileEntries) loaded[ft] = 0;

    const report = () => {
      if (mySeq !== loadSeq) return;
      const sum = Object.values(loaded).reduce((a, b) => a + b, 0);
      postMessage({
        type: 'status',
        stage: 'downloading',
        progress: totalExpected > 0 ? Math.min(0.95, sum / totalExpected) : 0.95,
      });
    };

    const wasmPromise = needWasm
      ? fetchCachedBuffer(WASM_PATH, (l) => { loaded.wasm = l; report(); })
      : Promise.resolve(null);

    const fileBuffers = {};
    await Promise.all([
      wasmPromise.then((buf) => { if (buf) fileBuffers.__wasm = buf; }),
      ...fileEntries.map(async ([ft, info]) => {
        fileBuffers[ft] = await fetchCachedBuffer(info.path, (l) => {
          loaded[ft] = l;
          report();
        });
      }),
    ]);

    if (mySeq !== loadSeq) return;

    postMessage({ type: 'status', stage: 'compiling', message: 'Initializing translator...', progress: 0.96 });

    if (needWasm) {
      bergamot = await initBergamotWasm(fileBuffers.__wasm);
      translationService = new bergamot.BlockingService({ cacheSize: 0 });
    }

    // Free previous model heap before allocating new language weights
    disposeCurrentModel();

    const aligned = {};
    for (const [ft] of fileEntries) {
      const alignment = MODEL_ALIGNMENTS[ft];
      if (!alignment) continue;
      const mem = allocateAligned(bergamot, fileBuffers[ft], alignment);
      aligned[ft] = mem;
      allocatedMemories.push(mem);
    }

    const vocabList = new bergamot.AlignedMemoryList();
    if (aligned.vocab) {
      vocabList.push_back(aligned.vocab);
    } else if (aligned.srcvocab && aligned.trgvocab) {
      vocabList.push_back(aligned.srcvocab);
      vocabList.push_back(aligned.trgvocab);
    } else {
      throw new Error(`Missing vocabulary files for ${mtModel.id}`);
    }

    const modelFilename = mtModel.files.model?.name || '';
    const gemmPrecision = modelFilename.endsWith('intgemm8.bin')
      ? 'int8shiftAll'
      : 'int8shiftAlphaAll';

    const config = generateTextConfig({
      'beam-size': '1',
      normalize: '1.0',
      'word-penalty': '0',
      'max-length-break': '96',
      'mini-batch-words': '512',
      workspace: '64',
      'max-length-factor': '2.0',
      'skip-cost': 'true',
      'cpu-threads': '0',
      quiet: 'true',
      'quiet-translation': 'true',
      'gemm-precision': gemmPrecision,
      alignment: 'soft',
    });

    translationModel = new bergamot.TranslationModel(
      sourceLang || 'zh',
      'en',
      config,
      aligned.model,
      aligned.lex ?? null,
      vocabList,
      null
    );
    try { vocabList.delete(); } catch {}

    currentModelId = mtModel.id;
    // Warmup
    translateSync('123');

    if (mySeq !== loadSeq) return;

    ready = true;
    postMessage({ type: 'ready', modelId: currentModelId });
  } catch (err) {
    if (mySeq !== loadSeq) return;
    postMessage({ type: 'error', message: err?.message || String(err) });
  }
}

function translateSync(sourceText) {
  const cleaned = sourceText.trim();
  if (!cleaned) return { translatedText: '', ms: 0, cached: true };

  const cacheKey = `${currentModelId}::${cleaned}`;
  const hit = getCachedTranslation(cacheKey);
  if (hit !== null) {
    return { translatedText: hit, ms: 0, cached: true };
  }

  const t0 = performance.now();
  const messages = new bergamot.VectorString();
  const options = new bergamot.VectorResponseOptions();
  let responses = null;
  try {
    messages.push_back(cleaned);
    options.push_back({
      qualityScores: false,
      alignment: false,
      html: false,
    });

    responses = translationService.translate(translationModel, messages, options);
    const translatedText = responses.get(0).getTranslatedText().trim();
    const ms = Math.round(performance.now() - t0);
    setCachedTranslation(cacheKey, translatedText);
    return { translatedText, ms, cached: false };
  } finally {
    try { messages.delete(); } catch {}
    try { options.delete(); } catch {}
    try { responses?.delete(); } catch {}
  }
}

self.onmessage = async (e) => {
  const msg = e.data;
  if (msg.type === 'load') {
    await loadModel(msg);
  } else if (msg.type === 'translate') {
    if (!ready || !translationModel) return;
    try {
      const { translatedText, ms, cached } = translateSync(msg.text);
      postMessage({
        type: 'result',
        id: msg.id,
        sourceText: msg.text,
        translatedText,
        ms,
        cached,
      });
    } catch (err) {
      postMessage({
        type: 'translate-error',
        id: msg.id,
        message: err?.message || String(err),
      });
    }
  }
};
