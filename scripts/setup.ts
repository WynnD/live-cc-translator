// Optional pre-download script for offline/bundled model packs:
//   bun run setup                    -> downloads default zh-Hans + vendor files
//   bun run setup --lang zh-Hans,ja  -> downloads specific languages
//   bun run setup --all              -> downloads all languages & OCR models
import { existsSync, mkdirSync, readFileSync, renameSync } from 'node:fs';
import { dirname, join } from 'node:path';

const PUBLIC_DIR = join(import.meta.dir, '../public');
const manifest = JSON.parse(readFileSync(join(PUBLIC_DIR, 'models-manifest.json'), 'utf-8'));

const args = process.argv.slice(2);
const downloadAll = args.includes('--all');
const langArgIdx = args.indexOf('--lang');
const selectedLangs = downloadAll
  ? manifest.languages.map((l: any) => l.code)
  : langArgIdx >= 0 && args[langArgIdx + 1]
    ? args[langArgIdx + 1].split(',').map((s) => s.trim())
    : ['zh-Hans'];

const targets = new Map<string, string>();
for (const item of Object.values(manifest.vendor) as Array<{ path: string; url: string }>) {
  targets.set(item.path, item.url);
}

const detById = new Map<string, any>(manifest.detModels.map((m: any) => [m.id, m]));
const recById = new Map<string, any>(manifest.recModels.map((m: any) => [m.id, m]));

for (const lang of manifest.languages) {
  if (!selectedLangs.includes(lang.code)) continue;
  const det = detById.get(lang.defaultDet);
  const rec = recById.get(lang.defaultRec);
  if (det) targets.set(det.path, det.url);
  if (rec) {
    targets.set(rec.path, rec.url);
    targets.set(rec.dictPath, rec.dictUrl);
  }
  const mtList = downloadAll ? lang.mtModels : [lang.mtModels[0]];
  for (const mt of mtList) {
    for (const f of Object.values(mt.files) as Array<{ path: string; url: string }>) {
      targets.set(f.path, f.url);
    }
  }
}

console.log(`Syncing ${targets.size} files for languages: ${selectedLangs.join(', ')}`);
for (const [localPath, url] of targets) {
  const fullPath = join(PUBLIC_DIR, localPath);
  if (existsSync(fullPath)) {
    console.log(`  [ok] ${localPath}`);
    continue;
  }
  console.log(`  [dl] ${localPath}`);
  mkdirSync(dirname(fullPath), { recursive: true });
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed ${res.status}: ${url}`);
  const tmp = `${fullPath}.tmp`;
  await Bun.write(tmp, res);
  renameSync(tmp, fullPath);
}
console.log('Done.');
