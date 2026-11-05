// Clean page lines -> structural units (sections / articles / rules / schedules).
//
// Every India Code bare act uses the same typography for a provision heading:
//   "302. Punishment for murder.—Whoever commits murder shall be punished ..."
//   "[21A. Right to education.—The State shall provide ..."
// i.e. number, title, a full stop and a dash (—, ―, – or -). The Table of Contents
// lists the same numbers without the dash, which is how we skip it.

const ORDINALS = 'FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH';
const HEADING_START = /^[*†]*\[?\s*(\d{1,4}[A-Z]{0,4})\s*\.\s*(?=\S)/;
const DASH_AFTER_TITLE = /^(.{1,260}?[.:]['"”’)\]]*)\s*[—―–]+\s*|^(.{1,260}?[.:]['"”’)\]]*)\s*-{1,2}\s*(?=[(A-Z“"])/;
const OMITTED = /^\[?\s*(\d{1,4}[A-Z]{0,4})\s*\.\s*(\[[^\]]{1,200}\]\.?\s*)?(Rep\.|Omitted|\[Omitted|\[Repealed)/;
const CHAPTER = /^\[?\s*CHAPTER\s+([IVXLC]+[A-Z]{0,2})\b\.?\s*(.*)$/;
const PART = /^\[?\s*PART\s+([IVXLC]+[A-Z]{0,2})\s*$/;
const SCHEDULE = new RegExp(`^\\[?\\s*(THE\\s+)?((${ORDINALS})\\s+SCHEDULE|SCHEDULE(\\s+[IVXL]+)?)\\b\\s*\\]?\\s*$`);
const APPENDIX = /^APPENDIX\s+([IVX]+)\b/;
const ORDER = /^\[?\s*ORDER\s+([IVXL]+[A-Z]{0,2})\s*\]?\s*$/;

const NUMBERED_LINE = /^\[?\s*\d{1,4}[A-Z]{0,4}\s*\.?\s+\S/;
const AMENDMENT_LINE = /^\d{1,3}\.\s+(Subs\b|Ins\b|Omitted|Rep\.|Added|The words?|This Act|The Act|Cf\.|Vide)/;

const isUpperTitle = s => s.length < 160 && /[A-Z]{3}/.test(s) && !/[a-z]{3}/.test(s);
const normalize = s => s.toLowerCase().replace(/[^a-z0-9]/g, '');

// Index just past the point where `text` has consumed every letter/digit of `title`.
function endOfTitle(text, title) {
  const want = normalize(title);
  let k = 0;
  for (let i = 0; i < text.length; i++) {
    if (/[a-z0-9]/i.test(text[i]) && text[i].toLowerCase() === want[k]) k++;
    if (k === want.length) return i + 1;
  }
  return -1;
}

function numericValue(num) {
  const m = num.match(/^(\d+)([A-Z]*)$/);
  if (!m) return 0;
  let v = parseInt(m[1], 10);
  for (let i = 0; i < m[2].length; i++) v += (m[2].charCodeAt(i) - 64) / Math.pow(27, i + 1);
  return v;
}

function titleCase(s) {
  return s.toLowerCase().replace(/\b([a-z])/g, c => c.toUpperCase()).replace(/\b(Of|And|The|To|In|For|On|By|With|Or|A|An)\b/g, w => w.toLowerCase()).replace(/^./, c => c.toUpperCase());
}

// Try to read a provision heading that starts at lines[i] (titles may wrap up to 3 lines).
// `toc` (number -> title from the act's Table of Contents) rescues headings that the
// source typeset without the usual ".—", e.g. "86. Presumption as to ... records. The Court".
function readHeading(lines, i, toc) {
  const first = lines[i].text;
  const start = first.match(HEADING_START);
  if (start) {
    const omitted = first.match(OMITTED);
    if (omitted) {
      const title = (omitted[2] || '').replace(/[[\]]/g, '').replace(/\.\s*$/, '').trim();
      return { num: start[1], title: title || 'Omitted', rest: first.slice(omitted[0].length - omitted[3].length), consumed: 1, omitted: true };
    }
    let joined = first.slice(start[0].length);
    for (let k = 0; k < 3 && i + k < lines.length; k++) {
      if (k > 0) {
        // Never glue the next numbered entry (TOC lines) into this title.
        if (NUMBERED_LINE.test(lines[i + k].text) || CHAPTER.test(lines[i + k].text)) break;
        joined += ' ' + lines[i + k].text;
      }
      const m = joined.match(DASH_AFTER_TITLE);
      if (m) {
        const title = (m[1] || m[2]).replace(/\.\s*['"”’)\]]*$|:$/, '').replace(/^\[/, '').trim();
        if (title.split(' ').length > 40 || /\.\s+\[?\d{1,4}[A-Z]{0,4}\.\s/.test(title)) break;
        return { num: start[1], title, rest: joined.slice(m[0].length), consumed: k + 1 };
      }
    }
  }
  const loose = first.match(/^[*†]*\[?\s*(\d{1,4}[A-Z]{0,4})\s*\.?\s+(?=\S)/);
  const tocTitle = loose && toc && toc.get(loose[1]);
  if (tocTitle) {
    const prefix = normalize(tocTitle).slice(0, 30);
    const own = first.slice(loose[0].length);
    const next = lines[i + 1] && !NUMBERED_LINE.test(lines[i + 1].text) ? lines[i + 1].text : '';
    const joined = next ? `${own} ${next}` : own;
    if (prefix.length >= 6 && normalize(joined).startsWith(prefix)) {
      const end = endOfTitle(joined, tocTitle);
      const consumed = end > own.length ? 2 : 1;
      const rest = (end > 0 ? (consumed === 1 ? own : joined).slice(end) : '').replace(/^[\s.:'"”’)\]—―–-]+/, '');
      return { num: loose[1], title: tocTitle.replace(/\.$/, ''), rest, consumed };
    }
  }
  return null;
}

// Re-flow visual lines into paragraphs: keep a break before list markers, provisos etc.
function reflow(lines) {
  let out = '';
  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    if (!out) out = line;
    else if (/^(\[?\(\w{1,6}\)|Explanation|Illustration|Provided|Exception|Note|[A-Z][a-z]+ly[,.]?—|\[?\d+\.\s)/.test(line)) out += '\n' + line;
    else if (/\w-$/.test(out)) out += line;
    else out += ' ' + line;
  }
  return out.replace(/[ \t]+/g, ' ').trim();
}

/**
 * @param {string[][]} pages  clean lines per page (from pdfText.extractPages)
 * @param {object} doc        manifest entry
 * @returns {{units: object[], tocNumbers: string[]}} tocNumbers = provisions listed in the TOC
 */
function parseAct(pages, doc) {
  const lines = [];
  pages.forEach((pageLines, p) => pageLines.forEach(text => lines.push({ text, page: p + 1 })));

  // The Table of Contents lists "N. Title." without the dash. The body starts at the
  // first real heading for provision 1 or 2 that is not followed by more TOC-style lines.
  const toc = new Map();
  let firstBody = -1;
  for (let i = 0; i < lines.length; i++) {
    const h = readHeading(lines, i, null);
    if (h && !h.omitted && numericValue(h.num) < 3) {
      const tocLike = lines
        .slice(i + h.consumed, i + h.consumed + 3)
        .some(l => NUMBERED_LINE.test(l.text) && !readHeading([l], 0, null) && !AMENDMENT_LINE.test(l.text));
      if (!tocLike) {
        firstBody = i;
        break;
      }
    }
    const entry = lines[i].text.match(/^\[?\s*(\d{1,4}[A-Z]{0,4})\s*\.\s+([A-Z“"].*)$/);
    if (entry && !toc.has(entry[1])) toc.set(entry[1], entry[2].replace(/[[\]]/g, '').trim());
  }
  if (firstBody < 0) firstBody = 0;

  const units = [];
  let current = null;
  let chapter = '';
  let region = { kind: 'main', name: '' };
  let lastValue = -1;
  let preambleStart = -1;
  let subheading = '';

  const flush = () => {
    if (current) {
      current.text = reflow(current.lines);
      delete current.lines;
      if (current.text || current.heading) units.push(current);
    }
    current = null;
  };
  const open = (fields, page) => {
    flush();
    current = { chapter: region.kind === 'main' ? chapter : region.name, subheading, page, lines: [], ...fields };
    subheading = '';
  };

  // Preamble / long title before the first provision.
  for (let i = 0; i < firstBody; i++) {
    if (/^(WE, THE PEOPLE OF INDIA|An Act to |WHEREAS )/.test(lines[i].text)) preambleStart = i;
  }
  if (preambleStart >= 0) {
    open({ unitType: 'Preamble', number: 'preamble', heading: doc.unit === 'Article' ? 'Preamble' : 'Long title and preamble' }, lines[preambleStart].page);
    for (let i = preambleStart; i < firstBody; i++) {
      if (CHAPTER.test(lines[i].text) || PART.test(lines[i].text)) break;
      current.lines.push(lines[i].text);
    }
    flush();
  }

  for (let i = firstBody; i < lines.length; i++) {
    const { text, page } = lines[i];

    let m;
    if ((m = text.match(CHAPTER)) || (m = text.match(PART))) {
      const kind = /PART/.test(text.slice(0, 8)) ? 'PART' : 'CHAPTER';
      // The title is the rest of the line and/or the following upper-case lines (it may wrap).
      let title = (m[2] || '').replace(/^[.—―–\s]+/, '').trim();
      let j = i + 1;
      while (j < lines.length && j <= i + 3 && isUpperTitle(lines[j].text) && !SCHEDULE.test(lines[j].text)) {
        title = `${title} ${lines[j].text.trim()}`.trim();
        j++;
      }
      if (region.kind === 'main' || region.kind === 'order') {
        chapter = `${kind} ${m[1]}${title ? ' — ' + titleCase(title.replace(/^[[\]]+|[[\]]+$/g, '')) : ''}`;
        if (region.kind === 'main') {
          flush();
          subheading = '';
          i = j - 1;
          continue;
        }
      }
    }

    if ((m = text.match(SCHEDULE)) || (m = text.match(APPENDIX))) {
      const name = titleCase(text.replace(/[[\]]/g, '').trim());
      region = { kind: 'schedule', name };
      lastValue = -1;
      open({ unitType: 'Schedule', number: name, heading: name }, page);
      continue;
    }

    if (region.kind !== 'main' && (m = text.match(ORDER))) {
      let title = '';
      if (i + 1 < lines.length && isUpperTitle(lines[i + 1].text)) title = titleCase(lines[i + 1].text.trim());
      region = { kind: 'order', name: `Order ${m[1]}${title ? ' — ' + title : ''}`, order: m[1] };
      lastValue = -1;
      flush();
      if (title) i++;
      continue;
    }

    const h = readHeading(lines, i, region.kind === 'main' ? toc : null);
    if (h) {
      const value = numericValue(h.num);
      // Provision numbers only move forward inside a region (a smaller number is a list
      // item). A heading whose title matches the TOC always wins, which also undoes an
      // earlier false positive; an unconfirmed heading may not leap far ahead.
      const tocTitle = region.kind === 'main' && toc.get(h.num);
      const confirmed = !!tocTitle && normalize(h.title).startsWith(normalize(tocTitle).slice(0, 12));
      const forward = value >= lastValue && (confirmed || !toc.size || region.kind !== 'main' || value - lastValue <= 25);
      if (confirmed || forward) {
        lastValue = value;
        if (region.kind === 'main') open({ unitType: doc.unit, number: h.num, heading: h.title, omitted: !!h.omitted }, page);
        else if (region.kind === 'order') open({ unitType: 'Rule', number: `O${region.order}R${h.num}`, label: `Order ${region.order}, Rule ${h.num}`, heading: h.title, chapter: region.name }, page);
        else open({ unitType: 'Schedule', number: `${region.name}:${h.num}`, label: `${region.name}, para ${h.num}`, heading: h.title, chapter: region.name }, page);
        if (h.rest) current.lines.push(h.rest);
        i += h.consumed - 1;
        continue;
      }
    }

    // A short un-punctuated line right before a heading is a sub-heading ("Right to Equality").
    if (text.length <= 70 && /^[A-Z“"]/.test(text) && !/[.,;:—―–-]$/.test(text) && i + 1 < lines.length && readHeading(lines, i + 1, region.kind === 'main' ? toc : null)) {
      subheading = text;
      continue;
    }

    if (!current) open({ unitType: region.kind === 'main' ? 'Text' : 'Schedule', number: region.name || 'text', heading: region.name || '' }, page);
    current.lines.push(text);
  }
  flush();
  return { units, tocNumbers: [...toc.keys()] };
}

module.exports = { parseAct, numericValue };
