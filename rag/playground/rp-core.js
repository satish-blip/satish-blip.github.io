/*! (c) 2026 Satish Thuwal. All rights reserved. Not open source: copying, modifying or reusing this file without written permission is not allowed. See https://github.com/satish-blip/satish-blip.github.io/blob/main/LICENSE */
/* RAG playground engine: documents, chunkers, sparse and dense retrievers,
   hybrid fusion and span-based retrieval evaluation. No DOM in this file, so
   it also runs under Node for tests. Chunkers and metrics follow ragkit (the
   Python rag/ package): every chunk keeps its character span in its source
   document, and a retrieved chunk counts as relevant when it overlaps the
   gold evidence span, so different chunkers are scored on the same questions. */
(function (G) {
  'use strict';

  // ------------------------------------------------------------------ utils
  function rng(seed) {
    let s = (seed >>> 0) || 1;
    return function () {
      s |= 0; s = (s + 0x6D2B79F5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffle(a, r) {
    for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); const t = a[i]; a[i] = a[j]; a[j] = t; }
    return a;
  }
  const tick = () => new Promise(r => setTimeout(r, 0));
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

  // -------------------------------------------------------------- tokenizer
  const STOP = new Set(('a about above after again against all am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves also may might must shall s t')
    .split(' '));
  const TOK = /[\p{L}\p{N}]+/gu;
  function stemS(w) { // Harman's S-stemmer: plural endings only, predictable
    if (w.length > 4 && w.endsWith('ies') && !/[ae]ies$/.test(w)) return w.slice(0, -3) + 'y';
    if (w.length > 3 && w.endsWith('es') && !/[aeo]es$/.test(w)) return w.slice(0, -1);
    if (w.length > 3 && w.endsWith('s') && !/[us]s$/.test(w)) return w.slice(0, -1);
    return w;
  }
  function tokenize(text, o) {
    o = o || {};
    const out = [];
    for (const m of String(text).toLowerCase().matchAll(TOK)) {
      let w = m[0];
      if (o.stop !== false && STOP.has(w)) continue;
      if (o.stem !== false) w = stemS(w);
      out.push(w);
    }
    if (o.bigrams) { const n = out.length; for (let i = 0; i + 1 < n; i++) out.push(out[i] + '_' + out[i + 1]); }
    return out;
  }

  // -------------------------------------------------------------- documents
  // doc = {title, text, sections:[{heading,start,end}], src, url, paras?}
  function sectionsFromMarkdown(text) {
    const secs = []; const re = /^(#{1,6})\s+(.+)$/gm; let m; let last = null;
    while ((m = re.exec(text))) {
      if (last) last.end = m.index;
      else if (m.index > 0 && text.slice(0, m.index).trim()) secs.push({ heading: 'Introduction', start: 0, end: m.index });
      last = { heading: m[2].trim(), start: m.index, end: text.length }; secs.push(last);
    }
    if (!secs.length) secs.push({ heading: '', start: 0, end: text.length });
    return secs;
  }
  function makeDoc(title, text, o) {
    o = o || {};
    text = String(text).replace(/\r\n?/g, '\n');
    const sections = o.sections || sectionsFromMarkdown(text);
    return Object.assign({ title: title || 'Untitled', text, sections, src: o.src || 'own', words: (text.match(/\S+/g) || []).length }, o, { text, sections });
  }
  // Build one document from parts [{heading, paras:[...]}]; keeps section spans.
  function docFromParts(title, parts, o) {
    let text = ''; const sections = [];
    parts.forEach((p, i) => {
      const body = p.paras.filter(Boolean).join('\n\n');
      if (!body.trim()) return;
      if (text) text += '\n\n';
      const start = text.length;
      if (p.heading && o && o.headingInText) text += p.heading + '\n';
      text += body;
      sections.push({ heading: p.heading || (i ? 'Section ' + i : 'Introduction'), start, end: text.length });
    });
    return makeDoc(title, text, Object.assign({}, o, { sections }));
  }
  function squadDoc(article, idx) {
    // paragraphs become sections so "section-aware" has something to work with
    let text = ''; const sections = []; const paras = [];
    article.p.forEach((p, i) => {
      if (text) text += '\n\n';
      const s = text.length; text += p; paras.push([s, text.length]);
      sections.push({ heading: 'Paragraph ' + (i + 1), start: s, end: text.length });
    });
    return makeDoc(article.t, text, { sections, src: 'squad', ai: idx, paras, url: 'https://en.wikipedia.org/wiki/' + encodeURIComponent(article.t.replace(/ /g, '_')) });
  }
  // Wikipedia parse HTML -> parts. Needs a DOMParser (browser).
  const SKIP_SECTIONS = /^(references|external links|see also|notes|further reading|bibliography|sources|citations|footnotes|works cited|notes and references)$/i;
  function wikiHtmlToParts(html, DP) {
    const dom = new DP().parseFromString(html, 'text/html');
    const root = dom.querySelector('.mw-parser-output') || dom.body;
    root.querySelectorAll('sup.reference, .mw-editsection, .reference, style, script, table, .navbox, .infobox, .metadata, .hatnote, .thumb, figure, .mw-empty-elt, .reflist, .refbegin, .shortdescription, .noprint, .mw-references-wrap, math, .mwe-math-element').forEach(e => e.remove());
    const parts = [{ heading: 'Introduction', paras: [] }]; let skip = false;
    const walk = (el) => {
      for (const c of el.children) {
        const tag = c.tagName;
        const h = /^H[2-4]$/.test(tag) ? c : (c.classList && c.classList.contains('mw-heading') ? c.querySelector('h2,h3,h4') : null);
        if (h) {
          const t = h.textContent.replace(/\[edit\]/g, '').trim();
          skip = SKIP_SECTIONS.test(t);
          if (!skip) parts.push({ heading: t, paras: [] });
          continue;
        }
        if (skip) continue;
        if (tag === 'P') { const t = c.textContent.replace(/\[\d+\]|\[citation needed\]/g, '').replace(/\s+/g, ' ').trim(); if (t) parts[parts.length - 1].paras.push(t); }
        else if (tag === 'UL' || tag === 'OL') { const t = [...c.querySelectorAll(':scope > li')].map(li => '• ' + li.textContent.replace(/\[\d+\]/g, '').replace(/\s+/g, ' ').trim()).filter(x => x.length > 3).join('\n'); if (t) parts[parts.length - 1].paras.push(t); }
        else if (tag === 'DIV' || tag === 'SECTION') walk(c);
      }
    };
    walk(root);
    return parts;
  }

  // ---------------------------------------------------------------- chunking
  const WORD = /\S+/g;
  function wordSpans(text, lo, hi) {
    lo = lo || 0; hi = hi == null ? text.length : hi;
    const out = []; const s = text.slice(lo, hi); let m; WORD.lastIndex = 0;
    while ((m = WORD.exec(s))) out.push([m.index + lo, m.index + lo + m[0].length]);
    return out;
  }
  function windows(spans, size, overlap) {
    if (!spans.length) return [];
    const step = Math.max(1, size - overlap); const out = [];
    for (let i = 0; i < spans.length; i += step) {
      const w = spans.slice(i, i + size); out.push([w[0][0], w[w.length - 1][1]]);
      if (i + size >= spans.length) break;
    }
    return out;
  }
  const SENT = /[^.!?\n]+(?:[.!?]+["'’”)\]]*|\n|$)/g;
  function sentenceSpans(text, lo, hi) {
    lo = lo || 0; hi = hi == null ? text.length : hi;
    const s = text.slice(lo, hi); const out = []; let m; SENT.lastIndex = 0;
    while ((m = SENT.exec(s))) {
      if (!m[0]) { SENT.lastIndex++; continue; }
      let a = m.index, b = m.index + m[0].length;
      while (a < b && /\s/.test(s[a])) a++;
      while (b > a && /\s/.test(s[b - 1])) b--;
      if (b > a) out.push([a + lo, b + lo]);
    }
    return out;
  }
  function sectionAt(doc, pos) {
    for (const s of doc.sections) if (s.start <= pos && pos < s.end) return s.heading;
    return doc.sections.length ? doc.sections[doc.sections.length - 1].heading : '';
  }
  function trimSpan(text, s, e) { while (s < e && /\s/.test(text[s])) s++; while (e > s && /\s/.test(text[e - 1])) e--; return [s, e]; }

  function chunkDoc(doc, di, cfg, out, parents) {
    const mk = (s, e, o) => {
      o = o || {};
      [s, e] = trimSpan(doc.text, s, e);
      if (e <= s) return null;
      const section = o.section != null ? o.section : sectionAt(doc, s);
      const text = doc.text.slice(s, e);
      const c = { d: di, title: doc.title, section, start: s, end: e, text, parent: o.parent == null ? -1 : o.parent, n: (text.match(/\S+/g) || []).length };
      c.itext = o.prefix ? `${doc.title} > ${section}\n${text}` : text;
      return c;
    };
    const push = (c) => { if (c) out.push(c); };
    const size = Math.max(5, cfg.size | 0), ov = Math.max(0, Math.min(size - 1, cfg.overlap | 0));
    switch (cfg.strategy) {
      case 'fixed':
        windows(wordSpans(doc.text), size, ov).forEach(([s, e]) => push(mk(s, e)));
        break;
      case 'sentence': {
        const ss = sentenceSpans(doc.text); const n = Math.max(1, cfg.sentN | 0), o2 = Math.max(0, Math.min(n - 1, cfg.sentOv | 0));
        windows(ss.map(x => x), n, o2).forEach(([s, e]) => push(mk(s, e)));
        break;
      }
      case 'paragraph': {
        const re = /\n\s*\n/g; let pos = 0, m; const paras = [];
        while ((m = re.exec(doc.text))) { paras.push([pos, m.index]); pos = m.index + m[0].length; }
        paras.push([pos, doc.text.length]);
        paras.forEach(([s, e]) => {
          const ws = wordSpans(doc.text, s, e);
          if (ws.length <= size) push(mk(s, e)); else windows(ws, size, ov).forEach(([a, b]) => push(mk(a, b)));
        });
        break;
      }
      case 'section':
        (doc.sections.length ? doc.sections : [{ heading: '', start: 0, end: doc.text.length }]).forEach(sec => {
          windows(wordSpans(doc.text, sec.start, sec.end), size, ov).forEach(([s, e]) => push(mk(s, e, { section: sec.heading, prefix: cfg.prefix })));
        });
        break;
      case 'recursive': {
        const seps = cfg.seps || ['\n\n', '\n', '. ', ' '];
        const pieces = splitRecursive(doc.text, 0, doc.text.length, size, seps);
        const words = pieces.map(([s, e]) => (doc.text.slice(s, e).match(/\S+/g) || []).length);
        let cur = []; const spans = [];
        const sum = (ix) => ix.reduce((a, j) => a + words[j], 0);
        words.forEach((w, i) => {
          if (cur.length && sum(cur) + w > size) {
            spans.push([pieces[cur[0]][0], pieces[cur[cur.length - 1]][1]]);
            const carry = []; let tot = 0;
            for (let j = cur.length - 1; j >= 0; j--) { if (tot + words[cur[j]] > ov) break; carry.unshift(cur[j]); tot += words[cur[j]]; }
            cur = tot + w <= size ? carry : [];
          }
          cur.push(i);
        });
        if (cur.length) spans.push([pieces[cur[0]][0], pieces[cur[cur.length - 1]][1]]);
        spans.forEach(([s, e]) => push(mk(s, e)));
        break;
      }
      case 'parent': {
        const cs = Math.max(5, cfg.childSize | 0), co = Math.max(0, Math.min(cs - 1, cfg.childOv | 0));
        windows(wordSpans(doc.text), size, ov).forEach(([ps, pe]) => {
          const p = mk(ps, pe); if (!p) return;
          const pi = parents.length; parents.push(p);
          windows(wordSpans(doc.text, ps, pe), cs, co).forEach(([s, e]) => push(mk(s, e, { parent: pi })));
        });
        break;
      }
      default: throw new Error('unknown chunker ' + cfg.strategy);
    }
  }
  function splitRecursive(text, start, end, size, seps) {
    if ((text.slice(start, end).match(/\S+/g) || []).length <= size) return [[start, end]];
    if (!seps.length) return windows(wordSpans(text, start, end), size, 0);
    const sep = seps[0], rest = seps.slice(1); const pieces = []; let pos = start;
    while (pos < end) {
      const cut = text.indexOf(sep, pos); const nxt = (cut === -1 || cut >= end) ? end : Math.min(end, cut + sep.length);
      if (text.slice(pos, nxt).trim()) pieces.push([pos, nxt]);
      pos = nxt;
    }
    if (pieces.length <= 1) return splitRecursive(text, start, end, size, rest);
    const out = []; pieces.forEach(([s, e]) => out.push(...splitRecursive(text, s, e, size, rest)));
    return out;
  }
  function chunkCorpus(docs, cfg) {
    const chunks = [], parents = [];
    docs.forEach((d, i) => chunkDoc(d, i, cfg, chunks, parents));
    chunks.forEach((c, i) => { c.id = i; });
    parents.forEach((p, i) => { p.id = i; });
    return { chunks, parents, cfg: Object.assign({}, cfg) };
  }
  function unitOf(cs, i) { const c = cs.chunks[i]; return c.parent >= 0 ? cs.parents[c.parent] : c; }
  function chunkStats(cs) {
    const n = cs.chunks.map(c => c.n); const s = n.slice().sort((a, b) => a - b);
    const mean = n.reduce((a, b) => a + b, 0) / Math.max(1, n.length);
    return { chunks: n.length, parents: cs.parents.length, mean, min: s[0] || 0, max: s[s.length - 1] || 0, median: s[Math.floor(s.length / 2)] || 0, words: n };
  }

  // -------------------------------------------------------- sparse retrievers
  function SparseIndex(texts, o) {
    o = o || {};
    this.kind = o.kind || 'bm25'; this.o = o;
    const tokOpt = { stop: o.stop !== false, stem: o.stem !== false, bigrams: this.kind === 'tfidf' && o.ngram > 1 };
    this.tokOpt = tokOpt;
    const vocab = new Map(); const df = []; const tfs = []; const lens = new Float32Array(texts.length);
    texts.forEach((t, i) => {
      const m = new Map(); const toks = tokenize(t, tokOpt); lens[i] = toks.length;
      toks.forEach(w => { let id = vocab.get(w); if (id === undefined) { id = vocab.size; vocab.set(w, id); df.push(0); } m.set(id, (m.get(id) || 0) + 1); });
      m.forEach((_, id) => { df[id]++; });
      tfs.push(m);
    });
    const N = texts.length; this.N = N; this.vocab = vocab; this.df = df; this.tfs = tfs; this.lens = lens;
    this.avgdl = lens.reduce((a, b) => a + b, 0) / Math.max(1, N);
    // postings
    const post = Array.from({ length: vocab.size }, () => []);
    tfs.forEach((m, i) => m.forEach((tf, id) => post[id].push(i, tf)));
    this.post = post.map(a => Float32Array.from(a));
    if (this.kind === 'tfidf') {
      this.idf = df.map(d => Math.log((1 + N) / (1 + d)) + 1);
      this.norm = new Float32Array(N);
      tfs.forEach((m, i) => { let s = 0; m.forEach((tf, id) => { const w = (o.sublinear !== false ? 1 + Math.log(tf) : tf) * this.idf[id]; s += w * w; }); this.norm[i] = Math.sqrt(s) || 1; });
    } else {
      this.k1 = o.k1 == null ? 1.5 : o.k1; this.b = o.b == null ? 0.75 : o.b;
      this.idf = df.map(d => Math.log(1 + (N - d + 0.5) / (d + 0.5)));
    }
  }
  SparseIndex.prototype.qterms = function (q) {
    const m = new Map(); tokenize(q, this.tokOpt).forEach(w => { const id = this.vocab.get(w); if (id !== undefined) m.set(id, (m.get(id) || 0) + 1); });
    return m;
  };
  SparseIndex.prototype.tw = function (tf) { return this.o.sublinear !== false ? 1 + Math.log(tf) : tf; };
  SparseIndex.prototype.scores = function (q, drop) {
    const s = new Float32Array(this.N); const qt = this.qterms(q);
    if (drop != null) qt.delete(drop);
    if (this.kind === 'tfidf') {
      let qn = 0; qt.forEach((tf, id) => { const w = this.tw(tf) * this.idf[id]; qn += w * w; }); qn = Math.sqrt(qn) || 1;
      qt.forEach((qtf, id) => { const qw = this.tw(qtf) * this.idf[id] / qn; const p = this.post[id]; for (let j = 0; j < p.length; j += 2) s[p[j]] += qw * this.tw(p[j + 1]) * this.idf[id]; });
      for (let i = 0; i < this.N; i++) if (s[i]) s[i] /= this.norm[i];
    } else {
      const k1 = this.k1, b = this.b, av = this.avgdl || 1;
      qt.forEach((qtf, id) => { const idf = this.idf[id]; const p = this.post[id]; for (let j = 0; j < p.length; j += 2) { const i = p[j], tf = p[j + 1]; s[i] += qtf * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * this.lens[i] / av)); } });
    }
    return s;
  };
  // per-term contribution of query terms to one chunk's score
  SparseIndex.prototype.explain = function (q, i) {
    const qt = this.qterms(q); const out = []; const inv = this.inv || (this.inv = [...this.vocab.keys()]);
    let qn = 1;
    if (this.kind === 'tfidf') { qn = 0; qt.forEach((tf, id) => { const w = this.tw(tf) * this.idf[id]; qn += w * w; }); qn = Math.sqrt(qn) || 1; }
    qt.forEach((qtf, id) => {
      const tf = this.tfs[i].get(id) || 0; let c = 0;
      if (tf) {
        if (this.kind === 'tfidf') c = (this.tw(qtf) * this.idf[id] / qn) * this.tw(tf) * this.idf[id] / this.norm[i];
        else c = qtf * this.idf[id] * tf * (this.k1 + 1) / (tf + this.k1 * (1 - this.b + this.b * this.lens[i] / (this.avgdl || 1)));
      }
      out.push({ term: inv[id], id, tf, df: this.df[id], idf: this.idf[id], c });
    });
    return out.sort((a, b) => b.c - a.c);
  };
  SparseIndex.prototype.bytes = function () { let n = 0; this.post.forEach(p => { n += p.length * 4; }); return n; };

  function topk(scores, k, skipZero) {
    const idx = []; const n = scores.length;
    // partial selection: keep a sorted buffer of size k
    const bs = [], bi = [];
    for (let i = 0; i < n; i++) {
      const v = scores[i]; if (skipZero && !(v > 0)) continue;
      if (bs.length === k && v <= bs[k - 1]) continue;
      let p = bs.length; while (p > 0 && bs[p - 1] < v) p--;
      bs.splice(p, 0, v); bi.splice(p, 0, i); if (bs.length > k) { bs.pop(); bi.pop(); }
    }
    for (let j = 0; j < bi.length; j++) idx.push({ i: bi[j], score: bs[j] });
    return idx;
  }

  // ---------------------------------------------------------- dense: LSA
  // Truncated SVD of the TF-IDF matrix (randomised range finder + power
  // iterations), the classic latent semantic analysis. No download.
  function orthonormalize(Y, n, l) { // columns of Y (n x l, row-major) -> orthonormal (MGS)
    for (let j = 0; j < l; j++) {
      for (let p = 0; p < j; p++) { let d = 0; for (let i = 0; i < n; i++) d += Y[i * l + j] * Y[i * l + p]; for (let i = 0; i < n; i++) Y[i * l + j] -= d * Y[i * l + p]; }
      let nr = 0; for (let i = 0; i < n; i++) nr += Y[i * l + j] * Y[i * l + j]; nr = Math.sqrt(nr) || 1;
      for (let i = 0; i < n; i++) Y[i * l + j] /= nr;
    }
  }
  function jacobiEig(A, n) { // symmetric n x n -> {vals, vecs (column-major n x n)}
    const V = new Float64Array(n * n); for (let i = 0; i < n; i++) V[i * n + i] = 1;
    const a = Float64Array.from(A);
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i * n + j] * a[i * n + j];
      if (off < 1e-18) break;
      for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q]; if (Math.abs(apq) < 1e-15) continue;
        const app = a[p * n + p], aqq = a[q * n + q]; const th = (aqq - app) / (2 * apq);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)); const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = a[k * n + p], akq = a[k * n + q]; a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = a[p * n + k], aqk = a[q * n + k]; a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k * n + p], vkq = V[k * n + q]; V[k * n + p] = c * vkp - s * vkq; V[k * n + q] = s * vkp + c * vkq; }
      }
    }
    const vals = []; for (let i = 0; i < n; i++) vals.push(a[i * n + i]);
    return { vals, V };
  }
  async function fitLSA(texts, dim, progress) {
    const sp = new SparseIndex(texts, { kind: 'tfidf' }); const N = sp.N, Vn = sp.vocab.size;
    const r = Math.max(2, Math.min(dim, N - 1, Vn - 1)); const l = Math.min(r + 10, N, Vn);
    const R = rng(11);
    const gauss = () => { const u = R() || 1e-9, v = R(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    // A as row lists (normalised tf-idf)
    const rows = sp.tfs.map((m, i) => { const ids = [], ws = []; m.forEach((tf, id) => { ids.push(id); ws.push(sp.tw(tf) * sp.idf[id] / sp.norm[i]); }); return { ids, ws }; });
    const AtimesM = (M) => { const Y = new Float64Array(N * l); rows.forEach((rw, i) => { for (let t = 0; t < rw.ids.length; t++) { const id = rw.ids[t], w = rw.ws[t]; for (let j = 0; j < l; j++) Y[i * l + j] += w * M[id * l + j]; } }); return Y; };
    const AtTimes = (Y) => { const M = new Float64Array(Vn * l); rows.forEach((rw, i) => { for (let t = 0; t < rw.ids.length; t++) { const id = rw.ids[t], w = rw.ws[t]; for (let j = 0; j < l; j++) M[id * l + j] += w * Y[i * l + j]; } }); return M; };
    let Om = new Float64Array(Vn * l); for (let i = 0; i < Om.length; i++) Om[i] = gauss();
    let Y = AtimesM(Om); orthonormalize(Y, N, l); progress && progress(0.3); await tick();
    for (let it = 0; it < 2; it++) { const Z = AtTimes(Y); orthonormalize(Z, Vn, l); Y = AtimesM(Z); orthonormalize(Y, N, l); progress && progress(0.3 + 0.25 * (it + 1)); await tick(); }
    // B = Q^T A  (l x Vn) stored as Bt (Vn x l)
    const Bt = AtTimes(Y);
    // B B^T (l x l)
    const BBt = new Float64Array(l * l);
    for (let v = 0; v < Vn; v++) { const o = v * l; for (let a = 0; a < l; a++) { const x = Bt[o + a]; if (!x) continue; for (let b = a; b < l; b++) BBt[a * l + b] += x * Bt[o + b]; } }
    for (let a = 0; a < l; a++) for (let b = 0; b < a; b++) BBt[a * l + b] = BBt[b * l + a];
    const { vals, V } = jacobiEig(BBt, l);
    const order = vals.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).slice(0, r);
    // doc embeddings = Q * U_b * S  -> rows; term projection P = Bt * U_b * S^-1 (Vn x r)
    const X = new Float32Array(N * r); const P = new Float32Array(Vn * r);
    order.forEach(([val, ci], k) => {
      const s = Math.sqrt(Math.max(val, 1e-12));
      for (let i = 0; i < N; i++) { let acc = 0; for (let a = 0; a < l; a++) acc += Y[i * l + a] * V[a * l + ci]; X[i * r + k] = acc * s; }
      for (let v = 0; v < Vn; v++) { let acc = 0; for (let a = 0; a < l; a++) acc += Bt[v * l + a] * V[a * l + ci]; P[v * r + k] = acc / s; }
    });
    normRows(X, N, r);
    progress && progress(1);
    return {
      d: r, X, sp,
      embedQuery(q) {
        const qt = sp.qterms(q); const out = new Float32Array(r); let qn = 0;
        qt.forEach((tf, id) => { const w = sp.tw(tf) * sp.idf[id]; qn += w * w; });
        qn = Math.sqrt(qn) || 1;
        qt.forEach((tf, id) => { const w = sp.tw(tf) * sp.idf[id] / qn; for (let k = 0; k < r; k++) out[k] += w * P[id * r + k]; });
        normRows(out, 1, r); return out;
      },
    };
  }
  function normRows(X, n, d) { for (let i = 0; i < n; i++) { let s = 0; for (let j = 0; j < d; j++) s += X[i * d + j] * X[i * d + j]; s = Math.sqrt(s) || 1; for (let j = 0; j < d; j++) X[i * d + j] /= s; } return X; }

  // ------------------------------------------------------- dense: models
  const DENSE = {
    minilm: { label: 'all-MiniLM-L6-v2', id: 'Xenova/all-MiniLM-L6-v2', pool: 'mean', d: 384, max: 256, mb: 23, hf: 'sentence-transformers/all-MiniLM-L6-v2' },
    mqa: { label: 'multi-qa-MiniLM-L6-cos-v1', id: 'Xenova/multi-qa-MiniLM-L6-cos-v1', pool: 'mean', d: 384, max: 512, mb: 23, hf: 'sentence-transformers/multi-qa-MiniLM-L6-cos-v1' },
    bge: { label: 'bge-small-en-v1.5', id: 'Xenova/bge-small-en-v1.5', pool: 'cls', d: 384, max: 512, mb: 34, q: 'Represent this sentence for searching relevant passages: ', hf: 'BAAI/bge-small-en-v1.5' },
    e5: { label: 'e5-small-v2', id: 'Xenova/e5-small-v2', pool: 'mean', d: 384, max: 512, mb: 34, q: 'query: ', p: 'passage: ', hf: 'intfloat/e5-small-v2' },
    gte: { label: 'gte-small', id: 'Xenova/gte-small', pool: 'mean', d: 384, max: 512, mb: 34, hf: 'thenlper/gte-small' },
    bgebase: { label: 'bge-base-en-v1.5', id: 'Xenova/bge-base-en-v1.5', pool: 'cls', d: 768, max: 512, mb: 110, q: 'Represent this sentence for searching relevant passages: ', hf: 'BAAI/bge-base-en-v1.5' },
    lsa: { label: 'LSA (TF-IDF + SVD)', local: true, d: 128, max: Infinity, mb: 0 },
  };

  // ----------------------------------------------------------- vector index
  function buildVecIndex(V, X, n, d, o) {
    o = o || {};
    let ix;
    switch (o.type) {
      case 'HNSW': ix = new V.HNSW(d, o.M || 16, o.efC || 64, o.efS || 32, 7); break;
      case 'IVF': ix = new V.IVF(d, Math.max(1, Math.min(o.nlist || 16, n)), o.nprobe || 4); break;
      case 'PQ': ix = new V.PQ(d, o.m || 16, 8); break;
      default: ix = new V.Flat(d);
    }
    return ix;
  }
  async function fillVecIndex(ix, X, n, progress) {
    if (ix.type === 'IVFFlat') ix.train(X, n, 1);
    if (ix.type === 'PQ') await ix.trainAsync(X, n, 1, p => progress && progress(p * 0.8));
    if (ix.type === 'HNSWFlat') await ix.addAsync(X, n, progress); else ix.add(X, n);
    progress && progress(1);
    return ix;
  }

  // --------------------------------------------------------------- fusion
  function fuse(lists, o) {
    // lists: {name: [{i, score}]} ranked. Returns [{i, score, parts:{name:{rank,score}}}]
    const m = new Map();
    const names = Object.keys(lists);
    names.forEach(name => {
      const L = lists[name]; if (!L.length) return;
      let lo = Infinity, hi = -Infinity; L.forEach(h => { lo = Math.min(lo, h.score); hi = Math.max(hi, h.score); });
      L.forEach((h, r) => {
        let e = m.get(h.i); if (!e) { e = { i: h.i, score: 0, parts: {} }; m.set(h.i, e); }
        const norm = hi > lo ? (h.score - lo) / (hi - lo) : 1;
        e.parts[name] = { rank: r + 1, score: h.score, norm };
      });
    });
    const out = [...m.values()];
    out.forEach(e => {
      if (o.method === 'rrf') { e.score = 0; names.forEach(n => { if (e.parts[n]) e.score += 1 / (o.k + e.parts[n].rank); }); }
      else { const a = o.alpha; e.score = a * (e.parts.dense ? e.parts.dense.norm : 0) + (1 - a) * (e.parts.sparse ? e.parts.sparse.norm : 0); }
    });
    return out.sort((x, y) => y.score - x.score);
  }

  // ---------------------------------------------------------- evaluation
  function overlap(a0, a1, b0, b1) { return Math.max(0, Math.min(a1, b1) - Math.max(a0, b0)); }
  function covered(spans, s, e) { // union length of spans within [s,e]
    const iv = spans.map(([a, b]) => [Math.max(a, s), Math.min(b, e)]).filter(([a, b]) => b > a).sort((x, y) => x[0] - y[0]);
    let tot = 0, cs = -1, ce = -1;
    iv.forEach(([a, b]) => { if (a > ce) { if (ce > cs) tot += ce - cs; cs = a; ce = b; } else ce = Math.max(ce, b); });
    if (ce > cs) tot += ce - cs;
    return tot;
  }
  const norm = (s) => String(s).toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
  // hits: returned units [{d,start,end,text}] ranked. q: {d,start,end,answers?}
  function scoreQuestion(q, units, ks, idealRel) {
    const rel = units.map(u => u.d === q.d && overlap(u.start, u.end, q.start, q.end) > 0);
    const out = {};
    const first = rel.indexOf(true);
    ks.forEach(k => {
      const top = units.slice(0, k); const rk = rel.slice(0, k);
      out['hit@' + k] = rk.some(Boolean) ? 1 : 0;
      const g = q.end - q.start;
      out['recall@' + k] = g > 0 ? covered(top.filter(u => u.d === q.d).map(u => [u.start, u.end]), q.start, q.end) / g : 0;
      const tot = top.reduce((a, u) => a + (u.end - u.start), 0);
      const gold = top.reduce((a, u) => a + (u.d === q.d ? overlap(u.start, u.end, q.start, q.end) : 0), 0);
      out['precision@' + k] = tot ? gold / tot : 0;
      if (q.answers && q.answers.length) { const a = q.answers.map(norm).filter(Boolean); out['answer@' + k] = top.some(u => { const t = norm(u.text); return a.some(x => t.includes(x)); }) ? 1 : 0; }
    });
    out.mrr = first >= 0 && first < 10 ? 1 / (first + 1) : 0;
    let dcg = 0; rel.slice(0, 10).forEach((r, i) => { if (r) dcg += 1 / Math.log2(i + 2); });
    let idcg = 0; for (let i = 0; i < Math.min(10, Math.max(1, idealRel)); i++) idcg += 1 / Math.log2(i + 2);
    out.ndcg = idcg ? dcg / idcg : 0;
    out.firstRank = first >= 0 ? first + 1 : null;
    out.curve = []; let hit = 0; for (let k = 0; k < 20; k++) { if (rel[k]) hit = 1; out.curve.push(hit); }
    return out;
  }
  function idealCount(units, q) { return units.filter(u => u.d === q.d && overlap(u.start, u.end, q.start, q.end) > 0).length; }

  // question sets ------------------------------------------------------
  function probeQuestions(docs, n, seed, drop) {
    const R = rng(seed); const pool = [];
    docs.forEach((d, di) => sentenceSpans(d.text).forEach(([s, e]) => { const w = (d.text.slice(s, e).match(/\S+/g) || []).length; if (w >= 8 && w <= 40) pool.push([di, s, e]); }));
    shuffle(pool, R);
    return pool.slice(0, n).map(([di, s, e], k) => {
      let q = docs[di].text.slice(s, e);
      if (drop > 0) {
        const words = q.split(/\s+/); const keep = words.filter(w => STOP.has(w.toLowerCase().replace(/[^a-z]/g, '')) ? R() > 0.7 : R() >= drop);
        if (keep.length >= 3) q = keep.join(' ');
      }
      return { id: 'p' + k, q, d: di, start: s, end: e, src: 'probe' };
    });
  }
  function squadQuestions(docs, qa, n, seed) {
    const byAi = new Map(); docs.forEach((d, di) => { if (d.src === 'squad') byAi.set(d.ai, di); });
    const pool = qa.filter(r => byAi.has(r[0]));
    const pick = shuffle(pool.slice(), rng(seed)).slice(0, n);
    return pick.map((r, k) => {
      const di = byAi.get(r[0]); const d = docs[di]; const [ps, pe] = d.paras[r[1]] || [0, d.text.length];
      // gold evidence = the sentence(s) holding the first answer found in the paragraph
      let s = ps, e = pe;
      for (const a of r[3]) {
        const at = d.text.indexOf(a, ps);
        if (at >= 0 && at < pe) { const ss = sentenceSpans(d.text, ps, pe).filter(([x, y]) => y > at && x < at + a.length); if (ss.length) { s = ss[0][0]; e = ss[ss.length - 1][1]; } else { s = at; e = at + a.length; } break; }
      }
      return { id: 's' + k, q: r[2], d: di, start: s, end: e, answers: r[3], src: 'squad' };
    });
  }
  function ownQuestions(docs, lines) {
    const out = [], miss = [];
    lines.split('\n').map(l => l.trim()).filter(Boolean).forEach((l, k) => {
      const parts = l.split('|').map(x => x.trim()); const q = parts[0]; const answers = parts.slice(1).filter(Boolean);
      if (!q || !answers.length) { miss.push(l); return; }
      let hit = null;
      for (const a of answers) { for (let di = 0; di < docs.length && !hit; di++) { const at = docs[di].text.toLowerCase().indexOf(a.toLowerCase()); if (at >= 0) hit = { d: di, start: at, end: at + a.length }; } if (hit) break; }
      if (!hit) { miss.push(l); return; }
      out.push(Object.assign({ id: 'o' + k, q, answers, src: 'own' }, hit));
    });
    return { qs: out, miss };
  }

  function summarize(rows, ks) {
    const keys = Object.keys(rows[0] || {}).filter(k => typeof rows[0][k] === 'number');
    const m = {}; keys.forEach(k => { m[k] = rows.reduce((a, r) => a + (r[k] || 0), 0) / rows.length; });
    m.curve = Array.from({ length: 20 }, (_, i) => rows.reduce((a, r) => a + r.curve[i], 0) / rows.length);
    return m;
  }

  const API = { rng, shuffle, tokenize, stemS, STOP, makeDoc, docFromParts, squadDoc, wikiHtmlToParts, sectionsFromMarkdown, wordSpans, windows, sentenceSpans, chunkCorpus, unitOf, chunkStats, SparseIndex, topk, fitLSA, normRows, DENSE, buildVecIndex, fillVecIndex, fuse, scoreQuestion, idealCount, probeQuestions, squadQuestions, ownQuestions, summarize, overlap, covered, now, tick };
  if (typeof module !== 'undefined' && module.exports) module.exports = API; else G.RPC = API;
})(typeof window !== 'undefined' ? window : globalThis);
