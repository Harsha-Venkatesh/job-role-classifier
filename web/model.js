// Browser re-implementation of sklearn TfidfVectorizer(ngram (1,2), stop_words english, sublinear_tf) + multinomial logistic regression.
(function (root) {
  function predict(M, text) {
    const stop = M._stop || (M._stop = new Set(M.stop_words));
    const vidx = M._v || (M._v = new Map(M.vocab.map((w, i) => [w, i])));
    const toks = (text.toLowerCase().match(/\b\w\w+\b/gu) || []).filter(t => !stop.has(t));
    const counts = new Map();
    const add = t => { const i = vidx.get(t); if (i !== undefined) counts.set(i, (counts.get(i) || 0) + 1); };
    toks.forEach(add);
    for (let i = 0; i + 1 < toks.length; i++) add(toks[i] + " " + toks[i + 1]);
    const x = new Map(); let norm = 0;
    counts.forEach((c, i) => { const v = (1 + Math.log(c)) * M.idf[i]; x.set(i, v); norm += v * v; });
    norm = Math.sqrt(norm) || 1;
    const logits = M.coef.map((row, k) => { let s = M.intercept[k]; x.forEach((v, i) => { s += row[i] * v / norm; }); return s; });
    const m = Math.max(...logits), e = logits.map(l => Math.exp(l - m)), z = e.reduce((a, b) => a + b, 0);
    const proba = e.map(v => v / z);
    // top contributing terms for the winning class
    const best = proba.indexOf(Math.max(...proba));
    const contrib = []; x.forEach((v, i) => contrib.push([M.vocab[i], M.coef[best][i] * v / norm]));
    contrib.sort((a, b) => b[1] - a[1]);
    return { classes: M.classes, proba, best, top: contrib.slice(0, 6).filter(c => c[1] > 0) };
  }
  root.RolePredictor = { predict };
  if (typeof module !== "undefined") module.exports = { predict };
})(typeof window !== "undefined" ? window : globalThis);
