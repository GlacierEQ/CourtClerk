// Downloads every official legal text listed in docs/manifest.json into docs/.
// Usage: node scripts/fetch-docs.js [--force]
const fs = require('fs');
const path = require('path');

const DOCS_DIR = path.join(__dirname, '..', 'docs');
const manifest = JSON.parse(fs.readFileSync(path.join(DOCS_DIR, 'manifest.json'), 'utf8'));
const force = process.argv.includes('--force');

async function download(url, dest, attempts = 4) {
  for (let i = 1; i <= attempts; i++) {
    try {
      const res = await fetch(url, { headers: { 'User-Agent': 'CourtClerk-docs-fetcher/1.0' } });
      if (res.status === 403) {
        const err = new Error('HTTP 403 (server refused automated download; save the PDF manually from the source URL)');
        err.permanent = true;
        throw err;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const buf = Buffer.from(await res.arrayBuffer());
      if (buf.subarray(0, 5).toString() !== '%PDF-') throw new Error('response is not a PDF');
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.writeFileSync(dest, buf);
      return buf.length;
    } catch (err) {
      if (err.permanent || i === attempts) throw err;
      await new Promise(r => setTimeout(r, 2000 * i));
    }
  }
}

(async () => {
  let failed = 0;
  for (const doc of manifest.documents) {
    const dest = path.join(DOCS_DIR, doc.file);
    if (!force && fs.existsSync(dest)) {
      console.log(`skip   ${doc.file}`);
      continue;
    }
    try {
      const bytes = await download(doc.source.url, dest);
      console.log(`saved  ${doc.file} (${(bytes / 1024).toFixed(0)} KB)`);
    } catch (err) {
      failed++;
      console.error(`FAILED ${doc.file}: ${err.message}`);
    }
  }
  if (failed) process.exitCode = 1;
})();
