// Detect explicit legal citations in a question ("Section 302 IPC", "u/s 498A",
// "Art. 21", "138 NI Act", "Order 39 Rule 1 CPC") so the cited provision is fetched
// directly instead of hoping lexical or semantic search ranks it first.

const escape = s => s.replace(/[.*+?^${}()|[\]\\/]/g, '\\$&');
const NUM = '(\\d{1,4}[a-zA-Z]{0,3})';
const ROMAN = { i: 1, v: 5, x: 10, l: 50, c: 100 };

function toRoman(n) {
  const table = [[50, 'L'], [40, 'XL'], [10, 'X'], [9, 'IX'], [5, 'V'], [4, 'IV'], [1, 'I']];
  let out = '';
  for (const [v, s] of table) while (n >= v) { out += s; n -= v; }
  return out;
}

function isRoman(s) {
  return /^[ivxlc]+$/i.test(s) && [...s.toLowerCase()].every(ch => ROMAN[ch]);
}

class CitationDetector {
  constructor(documents) {
    // Aliases that are also ordinary English ("does it act as ...") must match case-sensitively.
    const caseSensitive = { 'it act': /\bIT\s*[Aa]ct\b/g };
    this.acts = documents.map(doc => {
      const names = [...new Set([doc.short, ...doc.aliases].map(s => s.toLowerCase()))].sort((a, b) => b.length - a.length);
      const patterns = names.map(n => {
        if (caseSensitive[n]) return caseSensitive[n];
        const body = escape(n).replace(/\\\./g, '\\.?').replace(/\s+/g, '\\s*');
        return new RegExp(`\\b${body}\\b`, 'gi');
      });
      return { doc, patterns };
    });
    this.constitution = documents.find(d => d.unit === 'Article');
    this.cpc = documents.find(d => d.id === 'code-of-civil-procedure-1908');
  }

  /** Acts mentioned in the text, with the character offsets of each mention. */
  actMentions(text) {
    const mentions = [];
    for (const { doc, patterns } of this.acts) {
      for (const re of patterns) {
        re.lastIndex = 0;
        let m;
        while ((m = re.exec(text))) mentions.push({ doc, start: m.index, end: m.index + m[0].length });
      }
    }
    // Drop mentions contained in a longer mention ("evidence act" inside "indian evidence act").
    return mentions.filter(a => !mentions.some(b => b !== a && b.start <= a.start && b.end >= a.end && b.end - b.start > a.end - a.start));
  }

  /**
   * @returns {{docId: string, number: string, provision: string}[]} cited provisions in order of appearance
   */
  detect(text) {
    const found = [];
    const add = (doc, number, at) => {
      if (!doc) return;
      const n = number.toUpperCase();
      const key = `${doc.id}:${n.toLowerCase()}`;
      if (!found.some(f => f.provision === key)) found.push({ docId: doc.id, number: n, provision: key, at });
    };
    const mentions = this.actMentions(text);
    const nearestAct = pos => {
      let best = null;
      for (const m of mentions) {
        if (m.doc.unit === 'Article') continue;
        const d = m.start >= pos ? m.start - pos : pos - m.end;
        if (d <= 40 && (!best || d < best.d)) best = { doc: m.doc, d };
      }
      return best && best.doc;
    };

    // Order N Rule M (CPC First Schedule)
    const claimed = [];
    for (const m of text.matchAll(/\b(?:order|o\.)\s*([ivxl]+|\d{1,2})\s*,?\s*(?:rule|r\.)\s*(\d{1,3}[a-z]?)\b/gi)) {
      const order = isRoman(m[1]) ? m[1].toUpperCase() : toRoman(parseInt(m[1], 10));
      add(this.cpc, `O${order}R${m[2]}`, m.index);
      claimed.push([m.index, m.index + m[0].length]);
    }
    const isClaimed = pos => claimed.some(([s, e]) => pos >= s && pos < e);
    // Article N (Constitution)
    for (const m of text.matchAll(new RegExp(`\\b(?:article|art\\.?|anuchhed|anuchchhed)\\s*${NUM}\\b`, 'gi'))) add(this.constitution, m[1], m.index);
    // Section N [of] <act>, u/s N, s. N
    for (const m of text.matchAll(new RegExp(`\\b(?:sections?|sec\\.?|s\\.|u\\/s\\.?|dhara)\\s*${NUM}\\b`, 'gi'))) {
      add(nearestAct(m.index + m[0].length) || nearestAct(m.index), m[1], m.index);
    }
    // "<act> 302", "<act> section 302", "302 <act>", "302 of the <act>"
    for (const mention of mentions) {
      if (mention.doc.unit === 'Article') continue;
      const after = text.slice(mention.end, mention.end + 20).match(new RegExp(`^\\s*(?:,?\\s*(?:section|sec\\.?|s\\.)\\s*)?${NUM}\\b`, 'i'));
      if (after && /\d/.test(after[1]) && !isClaimed(mention.end + after[0].length - 1)) add(mention.doc, after[1], mention.end);
      const before = text.slice(Math.max(0, mention.start - 24), mention.start).match(new RegExp(`\\b${NUM}\\s*(?:\\(\\d+\\)\\s*)?(?:of\\s+(?:the\\s+)?)?$`, 'i'));
      if (before && /\d/.test(before[1]) && !isClaimed(mention.start - before[0].length)) add(mention.doc, before[1], mention.start);
    }
    return found.sort((a, b) => a.at - b.at).map(({ at, ...rest }) => rest);
  }
}

module.exports = { CitationDetector };
