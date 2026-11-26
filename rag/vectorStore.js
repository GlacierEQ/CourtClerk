// Exact (brute-force) cosine search over a dense matrix.
//
// ~8.3k vectors x 768 dims is ~6.4M multiply-adds per query: ~5 ms in plain JS, so an
// approximate index (HNSW, IVF) would only add build complexity and recall loss.
// Vectors are stored int8-quantised (one scale per row), which rag/eval showed to be
// lossless for ranking while cutting the file 4x.
const fs = require('fs');

function quantize(vectors) {
  const dims = vectors[0].length;
  const codes = new Int8Array(vectors.length * dims);
  const scales = new Float32Array(vectors.length);
  vectors.forEach((v, r) => {
    let max = 0;
    for (let i = 0; i < dims; i++) max = Math.max(max, Math.abs(v[i]));
    const scale = max / 127 || 1;
    scales[r] = scale;
    for (let i = 0; i < dims; i++) codes[r * dims + i] = Math.round(v[i] / scale);
  });
  return { codes, scales, dims };
}

function save(file, vectors) {
  const { codes, scales, dims } = quantize(vectors);
  const header = Buffer.alloc(8);
  header.writeUInt32LE(vectors.length, 0);
  header.writeUInt32LE(dims, 4);
  fs.writeFileSync(file, Buffer.concat([header, Buffer.from(scales.buffer), Buffer.from(codes.buffer)]));
}

class VectorStore {
  constructor({ count, dims, scales, codes }) {
    Object.assign(this, { count, dims, scales, codes });
  }

  static load(file) {
    const buf = fs.readFileSync(file);
    const count = buf.readUInt32LE(0);
    const dims = buf.readUInt32LE(4);
    const scales = new Float32Array(buf.buffer.slice(buf.byteOffset + 8, buf.byteOffset + 8 + count * 4));
    const codes = new Int8Array(buf.buffer.slice(buf.byteOffset + 8 + count * 4, buf.byteOffset + 8 + count * 4 + count * dims));
    return new VectorStore({ count, dims, scales, codes });
  }

  static fromVectors(vectors) {
    const { codes, scales, dims } = quantize(vectors);
    return new VectorStore({ count: vectors.length, dims, scales, codes });
  }

  /** @returns {{index: number, score: number}[]} best `k` rows by cosine similarity */
  search(query, k, filter) {
    const { dims, codes, scales } = this;
    const scores = new Float32Array(this.count);
    for (let r = 0; r < this.count; r++) {
      let dot = 0;
      const off = r * dims;
      for (let i = 0; i < dims; i++) dot += query[i] * codes[off + i];
      scores[r] = dot * scales[r];
    }
    const out = [];
    for (let r = 0; r < this.count; r++) {
      if (filter && !filter(r)) continue;
      if (out.length < k) {
        out.push({ index: r, score: scores[r] });
        if (out.length === k) out.sort((a, b) => b.score - a.score);
      } else if (scores[r] > out[k - 1].score) {
        out[k - 1] = { index: r, score: scores[r] };
        for (let j = k - 1; j > 0 && out[j].score > out[j - 1].score; j--) [out[j], out[j - 1]] = [out[j - 1], out[j]];
      }
    }
    return out.length < k ? out.sort((a, b) => b.score - a.score) : out;
  }
}

module.exports = { VectorStore, save, quantize };
