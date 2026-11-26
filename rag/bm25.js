// Okapi BM25 over the contextual chunk text. Built in memory at startup (~0.5 s).
const { tokenize } = require('./text');

class BM25 {
  constructor(docs, { k1 = 1.2, b = 0.75 } = {}) {
    this.k1 = k1;
    this.b = b;
    this.postings = new Map(); // term -> [[docIndex, tf], ...]
    this.lengths = new Float32Array(docs.length);
    let total = 0;
    docs.forEach((text, d) => {
      const tf = new Map();
      const tokens = tokenize(text);
      for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
      for (const [t, n] of tf) {
        if (!this.postings.has(t)) this.postings.set(t, []);
        this.postings.get(t).push([d, n]);
      }
      this.lengths[d] = tokens.length;
      total += tokens.length;
    });
    this.count = docs.length;
    this.avgLength = total / Math.max(1, docs.length);
  }

  idf(term) {
    const df = (this.postings.get(term) || []).length;
    return Math.log(1 + (this.count - df + 0.5) / (df + 0.5));
  }

  /** @returns {{index: number, score: number}[]} */
  search(query, k, filter) {
    const scores = new Map();
    const terms = [...new Set(tokenize(query))];
    for (const term of terms) {
      const list = this.postings.get(term);
      if (!list) continue;
      const idf = this.idf(term);
      for (const [d, tf] of list) {
        if (filter && !filter(d)) continue;
        const norm = tf + this.k1 * (1 - this.b + (this.b * this.lengths[d]) / this.avgLength);
        scores.set(d, (scores.get(d) || 0) + (idf * tf * (this.k1 + 1)) / norm);
      }
    }
    return [...scores.entries()]
      .map(([index, score]) => ({ index, score }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k);
  }
}

module.exports = { BM25 };
