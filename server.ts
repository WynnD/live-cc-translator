// Pure static HTTPS + HTTP server (ZERO inference APIs — all OCR & translation run on the phone).
// Automatically caches allowlisted model/WASM assets from models-manifest.json on first request
// so switching languages on your phone works seamlessly under strict COOP/COEP headers.
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync } from 'node:fs';
import { networkInterfaces } from 'node:os';
import { dirname, extname, join, normalize } from 'node:path';

const PUBLIC_DIR = join(import.meta.dir, 'public');
const CERT_DIR = join(import.meta.dir, 'certs');
const KEY_PATH = join(CERT_DIR, 'key.pem');
const CERT_PATH = join(CERT_DIR, 'cert.pem');
const MANIFEST_PATH = join(PUBLIC_DIR, 'models-manifest.json');

const HTTPS_PORT = Number(process.env.HTTPS_PORT || 8443);
const HTTP_PORT = Number(process.env.HTTP_PORT || 8088);

function detectLanIp(): string {
  const nets = networkInterfaces();
  for (const entries of Object.values(nets)) {
    for (const net of entries || []) {
      if (net.family === 'IPv4' && !net.internal && net.address.startsWith('192.168.')) {
        return net.address;
      }
    }
  }
  for (const entries of Object.values(nets)) {
    for (const net of entries || []) {
      if (net.family === 'IPv4' && !net.internal) {
        return net.address;
      }
    }
  }
  return '127.0.0.1';
}

const LAN_HOST = process.env.LAN_HOST || detectLanIp();

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.onnx': 'application/octet-stream',
  '.bin': 'application/octet-stream',
  '.spm': 'application/octet-stream',
  '.txt': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

function ensureOrtVendorFiles() {
  const ortSrc = join(import.meta.dir, 'node_modules/onnxruntime-web/dist');
  const ortDst = join(PUBLIC_DIR, 'vendor/ort');
  if (!existsSync(ortSrc)) return;
  mkdirSync(ortDst, { recursive: true });
  for (const file of readdirSync(ortSrc)) {
    if (
      file === 'ort.min.mjs' ||
      file.startsWith('ort-wasm-simd-threaded')
    ) {
      const dst = join(ortDst, file);
      if (!existsSync(dst)) {
        copyFileSync(join(ortSrc, file), dst);
      }
    }
  }
}

function buildAssetAllowlist(): Map<string, string> {
  const map = new Map<string, string>();
  const manifest = JSON.parse(readFileSync(MANIFEST_PATH, 'utf-8'));

  for (const item of Object.values(manifest.vendor || {}) as Array<{ path: string; url: string }>) {
    if (item.path && item.url) map.set(item.path, item.url);
  }
  for (const m of manifest.detModels || []) {
    map.set(m.path, m.url);
  }
  for (const m of manifest.recModels || []) {
    map.set(m.path, m.url);
    map.set(m.dictPath, m.dictUrl);
  }
  for (const lang of manifest.languages || []) {
    for (const mt of lang.mtModels || []) {
      for (const f of Object.values(mt.files || {}) as Array<{ path: string; url: string }>) {
        map.set(f.path, f.url);
      }
    }
  }
  return map;
}

const inFlight = new Map<string, Promise<void>>();

async function ensureStaticAsset(pathname: string, fullPath: string, allowlist: Map<string, string>): Promise<boolean> {
  if (existsSync(fullPath)) return true;
  const upstreamUrl = allowlist.get(pathname);
  if (!upstreamUrl) return false;

  let job = inFlight.get(pathname);
  if (!job) {
    job = (async () => {
      console.log(`[cache-miss] Downloading ${pathname} from ${upstreamUrl}`);
      mkdirSync(dirname(fullPath), { recursive: true });
      const res = await fetch(upstreamUrl);
      if (!res.ok) throw new Error(`Upstream ${res.status} for ${upstreamUrl}`);
      const tmpPath = `${fullPath}.tmp-${Date.now()}`;
      await Bun.write(tmpPath, res);
      renameSync(tmpPath, fullPath);
      console.log(`[cached] ${pathname}`);
    })();
    inFlight.set(pathname, job);
    job.finally(() => inFlight.delete(pathname));
  }

  await job;
  return existsSync(fullPath);
}

function ensureSelfSignedCert() {
  if (existsSync(KEY_PATH) && existsSync(CERT_PATH)) return;
  mkdirSync(CERT_DIR, { recursive: true });
  const proc = Bun.spawnSync([
    'openssl',
    'req',
    '-x509',
    '-newkey',
    'ec',
    '-pkeyopt',
    'ec_paramgen_curve:prime256v1',
    '-keyout',
    KEY_PATH,
    '-out',
    CERT_PATH,
    '-days',
    '365',
    '-nodes',
    '-subj',
    `/CN=${LAN_HOST}`,
    '-addext',
    `subjectAltName=IP:${LAN_HOST},IP:127.0.0.1,DNS:localhost`,
  ]);
  if (proc.exitCode !== 0) {
    throw new Error(`openssl cert generation failed: ${proc.stderr.toString()}`);
  }
}

ensureOrtVendorFiles();
ensureSelfSignedCert();
const assetAllowlist = buildAssetAllowlist();

async function handleStatic(req: Request): Promise<Response> {
  const url = new URL(req.url);
  let pathname = decodeURIComponent(url.pathname);
  if (pathname === '/') pathname = '/index.html';

  const safePath = normalize(pathname).replace(/^(\.\.[/\\])+/, '');
  const fullPath = join(PUBLIC_DIR, safePath);
  if (!fullPath.startsWith(PUBLIC_DIR)) {
    return new Response('Forbidden', { status: 403 });
  }

  try {
    const ok = await ensureStaticAsset(pathname, fullPath, assetAllowlist);
    if (!ok) {
      return new Response('Not Found', { status: 404 });
    }
  } catch (err) {
    console.error(`[asset-error] ${pathname}:`, err);
    return new Response('Asset download failed', { status: 502 });
  }

  const ext = extname(fullPath).toLowerCase();
  const isImmutableAsset = pathname.startsWith('/models/') || pathname.startsWith('/vendor/');
  const headers: Record<string, string> = {
    'Content-Type': MIME[ext] || 'application/octet-stream',
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Cross-Origin-Embedder-Policy': 'require-corp',
    'Cross-Origin-Resource-Policy': 'same-origin',
    'Cache-Control': isImmutableAsset ? 'public, max-age=31536000, immutable' : 'no-cache',
  };

  return new Response(Bun.file(fullPath), { headers });
}

const httpsServer = Bun.serve({
  hostname: '0.0.0.0',
  port: HTTPS_PORT,
  tls: {
    key: Bun.file(KEY_PATH),
    cert: Bun.file(CERT_PATH),
  },
  fetch: handleStatic,
});

const httpServer = Bun.serve({
  hostname: '127.0.0.1',
  port: HTTP_PORT,
  fetch: handleStatic,
});

console.log(`Live CC static server running (zero inference APIs, ${assetAllowlist.size} allowlisted model files):`);
console.log(`  Phone (Brave LAN HTTPS): https://${LAN_HOST}:${httpsServer.port}`);
console.log(`  Local (HTTP):            http://127.0.0.1:${httpServer.port}`);
