// Old <-> new criminal code correspondence (IPC->BNS, CrPC->BNSS, Evidence Act->BSA),
// derived from the official texts: the 2023 codes largely re-enact the old provisions,
// so a provision's counterpart is the one with the most similar heading and body.
const { tokenize } = require('../text');

const PAIRS = [
  ['indian-penal-code-1860', 'bharatiya-nyaya-sanhita-2023'],
  ['code-of-criminal-procedure-1973', 'bharatiya-nagarik-suraksha-sanhita-2023'],
  ['indian-evidence-act-1872', 'bharatiya-sakshya-adhiniyam-2023']
];

// One entry per provision; `parts` keeps each chunk so a merged section such as BNS 303
// (definition + punishment) can match the old split ones (IPC 378, 379) part by part.
function provisions(chunks, docId) {
  const map = new Map();
  for (const c of chunks) {
    if (c.docId !== docId || c.unitType !== 'Section') continue;
    if (!map.has(c.provision)) map.set(c.provision, { id: c.provision, heading: c.heading, text: '', parts: [] });
    const p = map.get(c.provision);
    p.text += ' ' + c.text;
    p.parts.push(c.text);
  }
  // Repealed/omitted stubs ("Rep. by Act ...") have nothing to match on.
  return [...map.values()].filter(p => !/^\s*(Rep\.|Omitted|\[Omitted|\[Repealed)/.test(p.text) && !/^(Omitted|Repealed)/i.test(p.heading));
}

const norm = s => s.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();

function tfidf(docs) {
  const df = new Map();
  const tfs = docs.map(d => {
    const tf = new Map();
    for (const t of tokenize(d)) tf.set(t, (tf.get(t) || 0) + 1);
    for (const t of tf.keys()) df.set(t, (df.get(t) || 0) + 1);
    return tf;
  });
  return tfs.map(tf => {
    const v = new Map();
    let norm = 0;
    for (const [t, n] of tf) {
      const w = (1 + Math.log(n)) * Math.log(docs.length / df.get(t));
      v.set(t, w);
      norm += w * w;
    }
    norm = Math.sqrt(norm) || 1;
    for (const [t, w] of v) v.set(t, w / norm);
    return v;
  });
}

const cosine = (a, b) => {
  let s = 0;
  const [small, large] = a.size < b.size ? [a, b] : [b, a];
  for (const [t, w] of small) if (large.has(t)) s += w * large.get(t);
  return s;
};

const jaccard = (a, b) => {
  const A = new Set(tokenize(a));
  const B = new Set(tokenize(b));
  if (!A.size || !B.size) return 0;
  let inter = 0;
  for (const t of A) if (B.has(t)) inter++;
  return inter / (A.size + B.size - inter);
};

/**
 * @returns {Record<string, string[]>} provision -> counterpart provisions (both directions)
 */
function buildCrossref(chunks) {
  const map = {};
  const link = (a, b) => {
    (map[a] = map[a] || []).includes(b) || map[a].push(b);
    (map[b] = map[b] || []).includes(a) || map[b].push(a);
  };
  for (const [oldId, newId] of PAIRS) {
    const olds = provisions(chunks, oldId);
    const news = provisions(chunks, newId);
    // Vectors: every old provision, and every part of every new provision.
    const newParts = news.flatMap((q, j) => q.parts.map(text => ({ j, text: `${q.heading} ${q.heading} ${text}` })));
    const vecs = tfidf([...olds.map(p => `${p.heading} ${p.heading} ${p.text}`), ...newParts.map(x => x.text)]);
    const oldVecs = vecs.slice(0, olds.length);
    const partVecs = vecs.slice(olds.length);
    const byHeading = new Map();
    news.forEach((q, j) => {
      const h = norm(q.heading);
      if (!byHeading.has(h)) byHeading.set(h, []);
      byHeading.get(h).push(j);
    });
    const matched = new Map();

    olds.forEach((p, i) => {
      const body = new Float32Array(news.length);
      newParts.forEach((x, k) => (body[x.j] = Math.max(body[x.j], cosine(oldVecs[i], partVecs[k]))));
      let best = null;
      news.forEach((q, j) => {
        const head = jaccard(p.heading, q.heading);
        const score = 0.6 * body[j] + 0.4 * head;
        if (!best || score > best.score) best = { q, score, body: body[j], head };
      });
      // Re-enacted with the same heading ("Punishment for murder"): take the most similar
      // of the new provisions bearing that heading (BNSS has two "Definitions" sections).
      const same = (byHeading.get(norm(p.heading)) || []).sort((a, b) => body[b] - body[a])[0];
      if (same !== undefined && body[same] >= 0.15) best = { q: news[same], score: 1 };
      if (best && (best.score >= 0.42 || (best.head >= 0.8 && best.body >= 0.2))) {
        link(p.id, best.q.id);
        matched.set(p.id, best.q.id);
      }
    });

    // The old codes split "X" and "Punishment for X" (IPC 378/379) where the new codes
    // merged them: give an unmatched "Punishment for X" the counterpart of "X".
    const oldByHeading = new Map(olds.map(p => [norm(p.heading), p]));
    for (const p of olds) {
      if (matched.has(p.id)) continue;
      const m = norm(p.heading).match(/^punishment (?:for|of) (.+)$/);
      const base = m && oldByHeading.get(m[1]);
      if (base && matched.has(base.id)) link(p.id, matched.get(base.id));
    }
  }
  return map;
}

module.exports = { buildCrossref, PAIRS };
