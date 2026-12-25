# Live CC Translator (On-Device, Zero API)

Point your phone camera at a TV or monitor showing foreign-language closed captions and read near-real-time English translations directly in your mobile browser (tuned for Brave).

**100% on-device inference · Zero cloud APIs · Offline-cached after first load.**

## Architecture

- **Camera + ROI Diff Gate (`public/app.js`):** Captures only a user-resizable subtitle strip from the rear camera (720p, hardware zoom slider, Screen Wake Lock). A sub-millisecond luma diff skips unchanged captions and deduplicates text before invoking translation.
- **OCR Web Worker (`public/workers/ocr.worker.js`):** Runs PaddleOCR **PP-OCRv4 / PP-OCRv5 mobile ONNX** models via `onnxruntime-web` on multi-threaded WASM SIMD (`COOP`/`COEP` enabled).
- **Translation Web Worker (`public/workers/mt.worker.js`):** Runs Mozilla **Bergamot (Marian NMT int8 WASM)** `* → en` models with lexical shortlists and a 256-entry LRU cache.
- **Static Cache-Through Server (`server.ts`):** Pure static file server with self-signed LAN HTTPS (required by mobile Brave for `getUserMedia`) and `COOP`/`COEP` headers for `SharedArrayBuffer`. Allowlisted model packs from `public/models-manifest.json` download on first request and cache locally on disk and in the browser's Cache API.

## Supported Languages (→ English)

- **Chinese (Simplified)** — PP-OCRv4 Chinese or PP-OCRv5 CJK+EN · Bergamot v2.1 Mobile / v2.0a1 Tiny / v2.0 Full
- **Chinese (Traditional)** — PP-OCRv5 CJK+EN · Bergamot v2.0
- **Japanese** — PP-OCRv5 CJK+EN · Bergamot v2.1 Mobile
- **Korean** — PP-OCRv5 Korean · Bergamot v2.1 Mobile
- **Spanish, French, German, Italian, Portuguese** — PP-OCRv5 Latin · Bergamot v2.0 (plus v1.0 Fast for ES/FR/DE)
- **Russian** — PP-OCRv5 Cyrillic · Bergamot v2.1
- **Thai** — PP-OCRv5 Thai · Bergamot v2.0
- **Arabic** — PP-OCRv5 Arabic · Bergamot v2.2

## Quick Start

```bash
bun install
bun run dev
```

Open on your phone (same Wi-Fi):
```text
https://<your-lan-ip>:8443
```
*(Accept the self-signed certificate once in Brave to enable rear camera access. Pass `LAN_HOST=<ip>` to customize the cert SAN.)*

Optional upfront model download:
```bash
bun run setup                       # default zh-Hans
bun run setup --lang zh-Hans,ja,es  # specific languages
bun run setup --all                 # all packs
```

## Roadmap

- Near-real-time vocal translation to English captions (starting with Cantonese → English).
