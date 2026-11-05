// Structural units -> retrieval chunks.
//
// One provision (section / article / rule) = one chunk, because that is the unit
// lawyers cite and the unit our evaluation labels. Provisions longer than
// MAX_CHARS (definition clauses, Article 366, schedules) are split on paragraph
// boundaries with a small overlap, and every piece repeats the provision header so
// it still makes sense on its own.

const MAX_CHARS = 1800;
const MIN_TAIL = 400;
const OVERLAP_CHARS = 200;

function splitLong(text) {
  if (text.length <= MAX_CHARS) return [text];
  const paras = text.split('\n');
  const pieces = [];
  let buf = '';
  const push = () => {
    if (buf.trim()) pieces.push(buf.trim());
    buf = '';
  };
  for (const para of paras) {
    if (para.length > MAX_CHARS) {
      push();
      // A single huge paragraph (tables, long schedules): cut on sentence boundaries.
      const sentences = para.split(/(?<=[.;:])\s+/);
      for (const s of sentences) {
        if ((buf + ' ' + s).length > MAX_CHARS) push();
        buf += (buf ? ' ' : '') + s;
      }
      push();
      continue;
    }
    if ((buf + '\n' + para).length > MAX_CHARS) push();
    buf += (buf ? '\n' : '') + para;
  }
  push();
  // Fold a tiny trailing piece back into its predecessor.
  if (pieces.length > 1 && pieces[pieces.length - 1].length < MIN_TAIL) {
    const tail = pieces.pop();
    pieces[pieces.length - 1] += '\n' + tail;
  }
  return pieces.map((p, i) => (i === 0 ? p : '…' + pieces[i - 1].slice(-OVERLAP_CHARS).replace(/^\S*\s/, '') + '\n' + p));
}

function labelFor(unit) {
  if (unit.label) return unit.label;
  if (unit.unitType === 'Preamble') return unit.heading;
  if (unit.unitType === 'Text' || unit.unitType === 'Schedule') return unit.heading || 'Text';
  return `${unit.unitType} ${unit.number}`;
}

function slug(s) {
  return String(s).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

/**
 * @returns {object[]} chunks with stable ids "<docId>:<number>[#part]"
 */
function chunkUnits(units, doc) {
  const chunks = [];
  const seen = new Map();
  for (const unit of units) {
    if (!unit.text && !unit.heading) continue;
    const label = labelFor(unit);
    const pieces = splitLong(unit.text || unit.heading);
    const baseKey = `${doc.id}:${slug(unit.number)}`;
    // Duplicate numbers (e.g. two "Section 2" in an act with an appended amendment) get a suffix.
    const dup = seen.get(baseKey) || 0;
    seen.set(baseKey, dup + 1);
    const key = dup ? `${baseKey}~${dup}` : baseKey;
    pieces.forEach((text, i) => {
      chunks.push({
        id: pieces.length > 1 ? `${key}#${i + 1}` : key,
        provision: key,
        docId: doc.id,
        act: doc.title,
        short: doc.short,
        category: doc.category,
        status: doc.status,
        unitType: unit.unitType,
        number: unit.number,
        label,
        heading: unit.heading || '',
        chapter: unit.chapter || '',
        subheading: unit.subheading || '',
        page: unit.page,
        part: pieces.length > 1 ? `${i + 1}/${pieces.length}` : '',
        text
      });
    });
  }
  return chunks;
}

// The text that is embedded and BM25-indexed: header context + body.
function contextualText(chunk) {
  const title = chunk.heading && chunk.heading !== chunk.label ? ` — ${chunk.heading}` : '';
  const where = [chunk.chapter, chunk.subheading].filter(Boolean).join(' · ');
  return `${chunk.short} ${chunk.label}${title}\n${chunk.act}${where ? ' · ' + where : ''}\n\n${chunk.text}`;
}

module.exports = { chunkUnits, contextualText, MAX_CHARS };
