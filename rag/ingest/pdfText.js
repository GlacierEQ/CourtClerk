// PDF -> clean text lines.
//
// India Code / Legislative Department PDFs share one layout: body text in a
// dominant font size, amendment footnotes in a smaller font at the bottom of the
// page, superscript footnote markers, a large "IndiaCode" watermark and page
// numbers. Illustrations (IPC, Contract Act, ...) are *also* set in the smaller
// font, so a footnote is identified by size + position (the bottom run of small
// lines) + how it starts (a footnote number or an amendment keyword).
const pdfParse = require('pdf-parse');

const SMALL_RATIO = 0.9;        // smaller than this fraction of the body size = "small" text
const SUPERSCRIPT_RATIO = 0.75; // bare digits this small are footnote markers
const LINE_TOLERANCE = 0.5;     // fraction of font size within which two items share a line

const FOOTNOTE_START = /^(\d{1,3}\s*\.?(\s|$)|\.\s*[A-Z]|(Subs|Ins|Omitted|Rep|Added|Inserted|Substituted|Renumbered|Vide|The words|Certain words|This Act|The Act|Now applicable)\b)/;
// Amendment notes that are unmistakable even when typeset at body size ("3. Subs. by Act 21 of 2000, s. 91 ...").
const AMENDMENT_NOTE = /^\d{1,3}\s*\.\s+(Subs\b|Ins\b|Omitted|Rep\.|Added|Inserted|Substituted|Renumbered|The words?|Certain words|The original|Cf\.|Vide|See|Now|This|Cl\.|Clause|Sub-section|Proviso|Explanation|Section|Ss?\.)/;
const AMENDMENT_SIGNATURE = /(Act,? \d+ of \d{4}|A\.\s?O\.|ibid|w\.\s?e\.\s?f|Order,? \d{4}|Reg\.\s?\d|notification|Sch\.|\(\d+ of \d{4}\))/i;
const BODY_STRUCTURE = /^(\[?\(\w{1,6}\)|\[?\d{1,4}[A-Z]{0,4}\.\s.*[—―–]|Explanation|Illustrations?\b|Provided|Exception|CHAPTER|PART\s+[IVXL])/;
const RUNNING_HEADER = /^(\d+\s+)?THE CONSTITUTION OF INDIA(\s+\d+)?$|^\((Part|PART|[A-Z][a-z]+ Schedule|Schedule|Appendix)\b[^)]{0,90}\)$/;

const itemSize = item => Math.hypot(item.transform[2], item.transform[3]);

function dominantSize(items) {
  const weight = new Map();
  for (const it of items) {
    const size = Math.round(itemSize(it) * 10) / 10;
    weight.set(size, (weight.get(size) || 0) + it.str.trim().length);
  }
  let best = 0;
  let bestWeight = -1;
  for (const [size, w] of weight) {
    if (w > bestWeight) {
      best = size;
      bestWeight = w;
    }
  }
  return best;
}

// pdf.js returns items in content-stream order, which is not always reading order
// (some pages emit footnotes before the body), so sort top-to-bottom, left-to-right.
function readingOrder(items) {
  return items
    .filter(it => it.str)
    .map((it, idx) => ({ it, idx, y: it.transform[5], size: itemSize(it) }))
    .sort((a, b) => {
      if (Math.abs(a.y - b.y) > Math.max(a.size, b.size) * LINE_TOLERANCE) return b.y - a.y;
      return a.it.transform[4] - b.it.transform[4] || a.idx - b.idx;
    })
    .map(x => x.it);
}

function buildLines(items, body) {
  const lines = [];
  let current = null;
  for (const it of readingOrder(items)) {
    if (!it.str) continue;
    const text = it.str.trim();
    if (text === 'IndiaCode') continue;
    const size = itemSize(it);
    if (/^\d{1,3}$/.test(text) && size <= body * SUPERSCRIPT_RATIO) continue;
    const x = it.transform[4];
    const y = it.transform[5];
    if (current && Math.abs(y - current.y) <= Math.max(size, current.size) * LINE_TOLERANCE) {
      const gap = x - current.endX;
      if (gap > size * 0.2 && !/\s$/.test(current.text) && !/^\s/.test(it.str)) current.text += ' ';
      current.text += it.str;
      current.endX = x + (it.width || 0);
      if (text) current.maxSize = Math.max(current.maxSize, size);
    } else {
      current = { text: it.str, y, size, maxSize: text ? size : 0, endX: x + (it.width || 0) };
      lines.push(current);
    }
  }
  for (const l of lines) {
    // Drop private-use glyphs from symbol fonts, then footnote markers that survived as
    // body-size digits glued to a bracket: "9[4. Extension", "within 5[India]".
    l.text = l.text
      .replace(/[-]/g, '')
      .replace(/\s+/g, ' ')
      .replace(/(^|[\s(“"])\d{1,2}(?=\[)/g, '$1')
      .trim();
    l.small = l.maxSize > 0 && l.maxSize < body * SMALL_RATIO;
  }
  return lines.filter(l => l.text);
}

// Footnotes = from the first footnote-looking line inside the bottom run of small lines.
function stripFootnotes(lines) {
  let end = lines.length;
  while (end > 0 && /^\d{1,4}$/.test(lines[end - 1].text)) end--;
  let start = end;
  while (start > 0 && lines[start - 1].small) start--;
  for (let i = start; i < end; i++) {
    if (FOOTNOTE_START.test(lines[i].text)) return lines.slice(0, i);
  }
  // Some pages scale the body down to the footnote size; fall back to the notation
  // itself, but only in the lower half of the page's text block.
  if (!end) return [];
  const top = lines[0].y;
  const bottom = lines[end - 1].y;
  for (let i = 0; i < end; i++) {
    if (top - lines[i].y < (top - bottom) * 0.5) continue;
    const t = lines[i].text;
    const signed = AMENDMENT_SIGNATURE.test(t) || (lines[i + 1] && AMENDMENT_SIGNATURE.test(lines[i + 1].text));
    if (AMENDMENT_NOTE.test(t) && signed && lines.slice(i + 1, end).every(l => !BODY_STRUCTURE.test(l.text) || AMENDMENT_NOTE.test(l.text))) {
      return lines.slice(0, i);
    }
  }
  return lines.slice(0, end);
}

function pageToLines(items) {
  const body = dominantSize(items);
  const lines = stripFootnotes(buildLines(items, body)).map(l => l.text);
  while (lines.length && (RUNNING_HEADER.test(lines[0]) || /^\d{1,4}$/.test(lines[0]))) lines.shift();
  // Leftovers of removed footnotes ("1. - - -1979).", "3. (2)") have almost no letters.
  return lines.filter(l => (l.match(/[A-Za-z]/g) || []).length > 1 && !/^\d{1,4}$/.test(l));
}

async function extractPages(buffer) {
  const pages = [];
  const result = await pdfParse(buffer, {
    pagerender: pageData =>
      pageData.getTextContent().then(content => {
        pages.push(pageToLines(content.items));
        return '';
      })
  });
  return { numPages: result.numpages, pages };
}

module.exports = { extractPages };
