// Skills -> role advisor. Mirrors code/advisor.py: logistic regression on skill flags + years/15.
(function (root) {
  function rank(A, skillSet, years) {
    const x = A.skills.map(s => skillSet.has(s) ? 1 : 0).concat([Math.min(Math.max(years, 0), 15) / 15]);
    const logits = A.coef.map((row, k) => row.reduce((s, w, i) => s + w * x[i], A.intercept[k]));
    const m = Math.max(...logits), e = logits.map(l => Math.exp(l - m)), z = e.reduce((a, b) => a + b, 0);
    return A.classes.map((c, k) => ({ role: c, p: e[k] / z })).sort((a, b) => b.p - a.p);
  }
  // Real postings that best match: IDF-weighted share of the posting's skills that the user has.
  function match(A, P, skillSet, years, roles, n) {
    const have = new Set(A.skills.map((s, i) => skillSet.has(s) ? i : -1).filter(i => i >= 0));
    const out = [];
    for (const p of P) {
      if (!roles.has(p.r) || p.y > years + 2) continue;
      let tot = 0, got = 0;
      for (const i of p.s) { tot += A.idf[i]; if (have.has(i)) got += A.idf[i]; }
      if (!got) continue;
      out.push({ p, score: (got / tot) * Math.min(1, p.s.length / 5), missing: p.s.filter(i => !have.has(i)).map(i => A.skills[i]) });
    }
    out.sort((a, b) => b.score - a.score || a.missing.length - b.missing.length);
    const seen = new Set(), res = [];
    for (const o of out) { const k = o.p.c + o.p.t; if (seen.has(k)) continue; seen.add(k); res.push(o); if (res.length >= n) break; }
    return res;
  }
  root.Advisor = { rank, match };
  if (typeof module !== "undefined") module.exports = { rank, match };
})(typeof window !== "undefined" ? window : globalThis);
