// Prints the heading behind every label in dataset.json so a human can confirm each one,
// and fails loudly on labels that do not exist in the parsed corpus.
const fs = require('fs');
const path = require('path');
const { toProvision } = require('./codes');

const chunks = JSON.parse(fs.readFileSync(path.join(__dirname, '..', 'index', 'chunks.json'), 'utf8'));
const { queries } = JSON.parse(fs.readFileSync(path.join(__dirname, 'dataset.json'), 'utf8'));
const headings = new Map();
for (const c of chunks) if (!headings.has(c.provision)) headings.set(c.provision, `${c.short} ${c.label} — ${c.heading}`);

let missing = 0;
for (const q of queries) {
  console.log(`\n${q.id} ${q.q}`);
  for (const code of q.relevant) {
    const key = toProvision(code);
    const h = headings.get(key);
    if (!h) missing++;
    console.log(`   ${h ? '  ' : '!!'} ${code.padEnd(18)} ${h || 'NOT FOUND'}`);
  }
}
console.log(`\n${missing} missing label(s)`);
process.exitCode = missing ? 1 : 0;
