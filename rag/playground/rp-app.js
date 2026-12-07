/*! (c) 2026 Satish Thuwal. All rights reserved. Not open source: copying, modifying or reusing this file without written permission is not allowed. See https://github.com/satish-blip/satish-blip.github.io/blob/main/LICENSE */
/* RAG playground: state, stages (tabs view) and the pipeline runner. */
(function () {
  'use strict';
  const C = window.RPC;
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => [...(r || document).querySelectorAll(s)];
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (x, d) => (x == null || !isFinite(x)) ? '–' : Math.abs(x) >= 1000 ? Math.round(x).toLocaleString('en') : (+(+x).toFixed(d ?? 3)).toString();
  const pct = (x) => (x == null || !isFinite(x)) ? '–' : (100 * x).toFixed(1) + '%';
  const bytes = (b) => b > 1e6 ? (b / 1e6).toFixed(1) + ' MB' : b > 1e3 ? (b / 1e3).toFixed(0) + ' kB' : b + ' B';
  const ms = (t) => t >= 1000 ? (t / 1000).toFixed(1) + ' s' : t >= 10 ? Math.round(t) + ' ms' : (+t).toFixed(2) + ' ms';
  const TJS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6/dist/transformers.min.js';
  const PDF_URL = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.min.mjs';
  const PDF_WORKER = 'https://cdn.jsdelivr.net/npm/pdfjs-dist@4.10.38/build/pdf.worker.min.mjs';
  const WIKI = 'https://en.wikipedia.org/w/api.php';

  // ------------------------------------------------------------- settings
  const DEF = {
    corpus: { tab: 'wiki', wikiN: 30, wikiMin: 300, wikiDate: '2021-11-01T00:00:00Z', wikiLatest: false, wikiTitles: '' },
    chunk: { strategy: 'fixed', size: 500, overlap: 50, sentN: 5, sentOv: 1, childSize: 100, childOv: 20, prefix: true, seps: '\\n\\n | \\n | . | ␠' },
    retr: { method: 'bm25', k1: 1.5, b: 0.75, ngram: 1, sublinear: true, stop: true, stem: true, model: 'bge', index: 'HNSW', M: 16, efC: 100, efS: 64, nlist: 16, nprobe: 4, pqM: 16, fusion: 'rrf', rrfK: 60, alpha: 0.5, cand: 50, hybSparse: 'bm25', topk: 5 },
    test: { src: 'auto', n: 100, seed: 7, drop: 0.3, own: '' },
    gen: { model: 'extract', k: 3, maxTok: 96, prompt: 'Answer the question using only the numbered context passages. Cite the passages you used like [1]. If the context does not contain the answer, say "I don\'t know".\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:' },
  };
  const clone = (o) => JSON.parse(JSON.stringify(o));
  function loadS() {
    const s = clone(DEF);
    try { const o = JSON.parse(localStorage.getItem('rp-settings') || 'null'); if (o) Object.keys(s).forEach(g => Object.assign(s[g], o[g] || {})); } catch (e) { /* ignore */ }
    return s;
  }
  const S = loadS();
  const saveS = () => { try { localStorage.setItem('rp-settings', JSON.stringify(S)); } catch (e) { /* ignore */ } };
  const get = (k) => k.split('.').reduce((o, p) => o && o[p], S);
  const set = (k, v) => { const p = k.split('.'); const last = p.pop(); p.reduce((o, q) => o[q], S)[last] = v; saveS(); };

  // ------------------------------------------------------------ data state
  const D = { docs: [], squad: null, runs: [], last: null, lastGen: null, questions: null, qKey: '' };
  const B = { cs: null, csKey: '', sparse: {}, dense: {}, vix: null, vixKey: '', info: {}, units: null };

  const GENS = {
    extract: { label: 'Best sentence (extractive, no download)', kind: 'extract' },
    flant5s: { label: 'Flan-T5 small · 77M (≈ 110 MB)', kind: 't2t', id: 'Xenova/flan-t5-small', ctx: 380 },
    lamini: { label: 'LaMini-Flan-T5 248M (≈ 280 MB)', kind: 't2t', id: 'Xenova/LaMini-Flan-T5-248M', ctx: 380 },
    flant5b: { label: 'Flan-T5 base · 248M (≈ 280 MB)', kind: 't2t', id: 'Xenova/flan-t5-base', ctx: 380 },
    qwen: { label: 'Qwen2.5-0.5B-Instruct · chat (≈ 500 MB)', kind: 'chat', id: 'onnx-community/Qwen2.5-0.5B-Instruct', dtype: 'q4', ctx: 1400 },
  };
  const METHODS = { tfidf: 'TF-IDF', bm25: 'BM25', dense: 'Dense', hybrid: 'Hybrid' };
  const CHUNKERS = { fixed: 'Fixed words', sentence: 'Sentences', paragraph: 'Paragraphs', section: 'Section-aware', recursive: 'Recursive', parent: 'Parent-child' };

  // --------------------------------------------------------------- helpers
  function toast(t) { const a = $('#toast'); if (!a) return; a.textContent = t; a.classList.add('on'); clearTimeout(a._h); a._h = setTimeout(() => a.classList.remove('on'), 2800); }
  const JOB = { on: false, stop: false };
  async function job(label, fn) {
    if (JOB.on) { toast('Wait for the current step to finish, or press Stop.'); return; }
    JOB.on = true; JOB.stop = false;
    const box = $('#rpRun'); box.hidden = false; prog(label, 0);
    document.body.classList.add('rp-busy');
    try { return await fn(); } catch (e) {
      if (e && e.message === 'stopped') toast('Stopped.'); else { console.error(e); toast('Error: ' + (e && e.message || e)); prog('Error: ' + (e && e.message || e), 0); await new Promise(r => setTimeout(r, 2500)); }
    } finally { JOB.on = false; box.hidden = true; document.body.classList.remove('rp-busy'); refresh(); }
  }
  function prog(msg, p) {
    if (msg != null) $('#rpRunMsg').textContent = msg;
    if (p != null) $('#rpRunBar').style.width = Math.round(Math.max(0, Math.min(1, p)) * 100) + '%';
  }
  const checkStop = () => { if (JOB.stop) throw new Error('stopped'); };
  function download(name, text, type) {
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: type || 'text/plain' })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  // ---------------------------------------------------------- transformers
  let TJS = null; const PIPES = {};
  async function tjs() { if (!TJS) { TJS = await import(TJS_URL); TJS.env.allowLocalModels = false; } return TJS; }
  async function pipe(task, id, o) {
    o = o || {};
    const key = task + '|' + id;
    if (!PIPES[key]) {
      const T = await tjs();
      const files = {};
      PIPES[key] = T.pipeline(task, id, {
        dtype: o.dtype || 'q8',
        progress_callback: (p) => {
          if (p.status === 'progress' && p.total) { files[p.file] = [p.loaded, p.total]; let a = 0, b = 0; Object.values(files).forEach(([x, y]) => { a += x; b += y; }); prog(`Downloading ${id} · ${bytes(a)} of ${bytes(b)} (cached after the first time)`, a / b); }
        },
      }).catch(e => { delete PIPES[key]; throw e; });
    }
    return PIPES[key];
  }

  // --------------------------------------------------------------- corpus
  async function loadSquad() {
    if (D.squad) return D.squad;
    const r = await fetch('../../dl/lab/data/wiki_squad.json'); D.squad = await r.json();
    return D.squad;
  }
  function addDocs(list) {
    const have = new Set(D.docs.map(d => d.src + '|' + d.title));
    let n = 0; list.forEach(d => { if (!d || !d.text || !d.text.trim()) return; const k = d.src + '|' + d.title; if (have.has(k)) return; have.add(k); D.docs.push(d); n++; });
    corpusChanged(); return n;
  }
  function corpusChanged() { B.cs = null; B.csKey = ''; D.questions = null; renderCorpus(); renderCtls('test'); renderTestCtl(); refresh(); }
  async function fetchJSON(params) {
    const u = WIKI + '?' + new URLSearchParams(Object.assign({ format: 'json', formatversion: '2', origin: '*' }, params));
    const r = await fetch(u); if (!r.ok) throw new Error('Wikipedia API ' + r.status); return r.json();
  }
  async function wikiArticle(title) {
    let rev = null;
    const q = { action: 'query', prop: 'revisions', titles: title, redirects: '1', rvprop: 'ids|timestamp', rvlimit: '1' };
    if (!S.corpus.wikiLatest) Object.assign(q, { rvdir: 'older', rvstart: S.corpus.wikiDate });
    const j = await fetchJSON(q);
    const pg = j.query && j.query.pages && j.query.pages[0];
    if (!pg || pg.missing || !pg.revisions || !pg.revisions.length) return null;
    rev = pg.revisions[0];
    const p = await fetchJSON({ action: 'parse', oldid: String(rev.revid), prop: 'text', disableeditsection: '1', disabletoc: '1', disablelimitreport: '1' });
    if (!p.parse || !p.parse.text) return null;
    const html = typeof p.parse.text === 'string' ? p.parse.text : p.parse.text['*'];
    if (/redirectMsg|class="redirectText"/.test(html)) return null;
    const parts = C.wikiHtmlToParts(html, DOMParser);
    const doc = C.docFromParts(pg.title, parts, { src: 'wiki', url: `https://en.wikipedia.org/w/index.php?oldid=${rev.revid}`, rev: rev.revid, ts: rev.timestamp });
    return doc;
  }
  async function wikiRandom() {
    const want = S.corpus.wikiN, min = S.corpus.wikiMin; const got = []; let tried = 0, tooShort = 0, absent = 0;
    const seen = new Set(D.docs.map(d => d.title));
    while (got.length < want && tried < want * 12) {
      checkStop();
      const j = await fetchJSON({ action: 'query', list: 'random', rnnamespace: '0', rnlimit: '50' });
      const titles = j.query.random.map(r => r.title).filter(t => !seen.has(t));
      for (let i = 0; i < titles.length && got.length < want; i += 5) {
        checkStop();
        const res = await Promise.all(titles.slice(i, i + 5).map(t => wikiArticle(t).catch(() => null)));
        res.forEach((d, ix) => { tried++; if (!d) { absent++; return; } if (d.words < min) { tooShort++; return; } if (got.length < want && !seen.has(d.title)) { seen.add(d.title); got.push(d); } });
        prog(`Wikipedia as of ${S.corpus.wikiLatest ? 'today' : S.corpus.wikiDate.slice(0, 10)}: ${got.length} of ${want} articles · ${tried} tried, ${tooShort} under ${min} words, ${absent} did not exist yet`, got.length / want);
      }
    }
    return { got, tried, tooShort, absent };
  }
  async function wikiTitles(list) {
    const got = [], miss = [];
    for (let i = 0; i < list.length; i += 4) {
      checkStop();
      const res = await Promise.all(list.slice(i, i + 4).map(t => wikiArticle(t).catch(() => null)));
      res.forEach((d, ix) => d ? got.push(d) : miss.push(list[i + ix]));
      prog(`Fetching ${got.length + miss.length} of ${list.length} titles`, (got.length + miss.length) / list.length);
    }
    return { got, miss };
  }
  async function readFile(f) {
    const name = f.name.replace(/\.[^.]+$/, ''); const ext = (f.name.match(/\.([^.]+)$/) || [])[1] || ''; const e = ext.toLowerCase();
    if (e === 'pdf') {
      const pdfjs = await import(PDF_URL); pdfjs.GlobalWorkerOptions.workerSrc = PDF_WORKER;
      const pdf = await pdfjs.getDocument({ data: await f.arrayBuffer() }).promise; const parts = [];
      for (let p = 1; p <= pdf.numPages; p++) {
        checkStop(); prog(`Reading ${f.name}: page ${p} of ${pdf.numPages}`, p / pdf.numPages);
        const tc = await (await pdf.getPage(p)).getTextContent(); let s = '';
        tc.items.forEach(it => { s += it.str; if (it.hasEOL) s += '\n'; else if (it.str && !/\s$/.test(it.str)) s += ' '; });
        // join hyphenated line breaks, keep blank-line paragraphs
        s = s.replace(/-\n(\w)/g, '$1').replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
        parts.push({ heading: 'Page ' + p, paras: [s] });
      }
      return [C.docFromParts(name, parts, { src: 'file', file: f.name })];
    }
    const text = await f.text();
    if (e === 'json' || e === 'jsonl') {
      let rows;
      if (e === 'jsonl') rows = text.split('\n').filter(l => l.trim()).map(l => JSON.parse(l));
      else { const j = JSON.parse(text); rows = Array.isArray(j) ? j : (j.docs || j.documents || [j]); }
      return rows.map((r, i) => r && (r.text || r.content) ? C.makeDoc(r.title || `${name} ${i + 1}`, r.text || r.content, Object.assign({ src: r.src || 'file', file: f.name }, r.sections ? { sections: r.sections } : {}, r.url ? { url: r.url } : {})) : null).filter(Boolean);
    }
    if (e === 'html' || e === 'htm') {
      const dom = new DOMParser().parseFromString(text, 'text/html'); dom.querySelectorAll('script,style,nav,footer').forEach(x => x.remove());
      const parts = [{ heading: 'Introduction', paras: [] }];
      dom.body.querySelectorAll('h1,h2,h3,p,li,pre').forEach(el => { if (/^H/.test(el.tagName)) parts.push({ heading: el.textContent.trim(), paras: [] }); else { const t = el.textContent.replace(/\s+/g, ' ').trim(); if (t) parts[parts.length - 1].paras.push(t); } });
      return [C.docFromParts((dom.title || name).trim(), parts, { src: 'file', file: f.name })];
    }
    return [C.makeDoc(name, text, { src: 'file', file: f.name })];
  }

  // ------------------------------------------------------------- pipeline
  function chunkCfg() {
    const c = S.chunk;
    return { strategy: c.strategy, size: +c.size, overlap: +c.overlap, sentN: +c.sentN, sentOv: +c.sentOv, childSize: +c.childSize, childOv: +c.childOv, prefix: !!c.prefix, seps: String(c.seps).split('|').map(x => x.trim().replace(/\\n/g, '\n').replace(/␠/g, ' ')).filter(x => x.length) };
  }
  const docsKey = () => D.docs.map(d => d.src + d.title + d.text.length).join('|');
  function chunks() {
    const key = JSON.stringify(chunkCfg()) + '#' + docsKey();
    if (B.cs && B.csKey === key) return B.cs;
    const t = C.now(); B.cs = C.chunkCorpus(D.docs, chunkCfg()); B.csKey = key; B.info.chunkMs = C.now() - t;
    B.units = B.cs.chunks.map((c, i) => C.unitOf(B.cs, i));
    B.sparse = {}; B.vix = null; B.vixKey = '';
    return B.cs;
  }
  function sparseOpt(kind) { const r = S.retr; return { kind, k1: +r.k1, b: +r.b, ngram: +r.ngram, sublinear: !!r.sublinear, stop: !!r.stop, stem: !!r.stem }; }
  function sparse(kind) {
    const cs = chunks(); const key = JSON.stringify(sparseOpt(kind));
    if (B.sparse[kind] && B.sparse[kind].key === key) return B.sparse[kind].ix;
    const t = C.now(); const ix = new C.SparseIndex(cs.chunks.map(c => c.itext), sparseOpt(kind));
    B.sparse[kind] = { key, ix }; B.info['sparseMs_' + kind] = C.now() - t;
    return ix;
  }
  const needsDense = (m) => (m || S.retr.method) === 'dense' || (m || S.retr.method) === 'hybrid';
  const denseKey = (model) => model + '#' + B.csKey;
  function denseReady(model) { model = model || S.retr.model; return !!B.dense[denseKey(model)]; }
  async function embed(model) {
    model = model || S.retr.model; const cs = chunks(); const key = denseKey(model);
    if (B.dense[key]) return B.dense[key];
    const M = C.DENSE[model]; const t = C.now(); const n = cs.chunks.length;
    let E;
    if (M.local) {
      prog(`Fitting LSA (TF-IDF + truncated SVD) on ${n} chunks`, 0);
      const lsa = await C.fitLSA(cs.chunks.map(c => c.itext), 128, p => prog(null, p));
      E = { X: lsa.X, d: lsa.d, embedQuery: async (q) => lsa.embedQuery(q) };
    } else {
      prog(`Loading ${M.label}`, 0);
      const ex = await pipe('feature-extraction', M.id);
      const X = new Float32Array(n * M.d); const bs = 16; const t0 = C.now();
      for (let i = 0; i < n; i += bs) {
        checkStop();
        const batch = cs.chunks.slice(i, i + bs).map(c => (M.p || '') + c.itext);
        const out = await ex(batch, { pooling: M.pool, normalize: true });
        X.set(out.data, i * M.d);
        const done = Math.min(n, i + bs); const el = C.now() - t0;
        prog(`Embedding chunks with ${M.label}: ${done} of ${n} · about ${ms(el / done * (n - done))} left`, done / n);
      }
      E = { X, d: M.d, embedQuery: async (q) => { const o = await ex([(M.q || '') + q], { pooling: M.pool, normalize: true }); return Float32Array.from(o.data); } };
    }
    E.ms = C.now() - t; E.model = model; B.dense[key] = E; B.info.embedMs = E.ms;
    return E;
  }
  function vixParams() { const r = S.retr; return { type: r.index, M: +r.M, efC: +r.efC, efS: +r.efS, nlist: +r.nlist, nprobe: +r.nprobe, m: +r.pqM }; }
  async function vindex(model) {
    model = model || S.retr.model; const E = await embed(model); const p = vixParams();
    const key = denseKey(model) + JSON.stringify(Object.assign({}, p, { efS: 0, nprobe: 0 }));
    if (B.vix && B.vixKey === key) { B.vix.efS = p.efS; B.vix.nprobe = p.nprobe; return B.vix; }
    const n = E.X.length / E.d;
    let m = p.m; while (E.d % m && m > 1) m--; p.m = m;
    const ix = C.buildVecIndex(window.VIDX, E.X, n, E.d, p); const t = C.now();
    prog(`Building the ${p.type} index over ${n} vectors`, 0);
    await C.fillVecIndex(ix, E.X, n, f => prog(null, f));
    ix.buildMs = C.now() - t; ix.efS = p.efS; ix.nprobe = p.nprobe;
    B.vix = ix; B.vixKey = key; B.info.indexMs = ix.buildMs;
    return ix;
  }
  // Build everything the current settings need.
  async function build(method) {
    method = method || S.retr.method;
    if (!D.docs.length) throw new Error('The knowledge base is empty. Add documents in step 1.');
    prog('Chunking', 0.02); await C.tick(); chunks();
    if (method === 'tfidf' || method === 'bm25') sparse(method);
    if (method === 'hybrid') sparse(S.retr.hybSparse);
    if (needsDense(method)) await vindex();
  }
  function isBuilt(method) {
    method = method || S.retr.method;
    if (!D.docs.length || !B.cs) return false;
    const key = JSON.stringify(chunkCfg()) + '#' + docsKey(); if (B.csKey !== key) return false;
    if (needsDense(method)) return denseReady();
    return true;
  }
  // Ranked chunk hits for one query; parent-child returns each parent once.
  async function search(q, k, o) {
    o = o || {}; const method = o.method || S.retr.method; const cs = chunks();
    const parentMode = cs.parents.length > 0; const want = parentMode ? k * 4 + 10 : k;
    const t = C.now(); let hits, lists = {}, visited = null;
    const dense = async (kk) => { const ix = await vindex(); const E = await embed(); const qv = await E.embedQuery(q); const r = ix.search(qv, kk); visited = ix.visited; return r.i.map((i, j) => ({ i, score: r.s[j] })); };
    if (method === 'tfidf' || method === 'bm25') hits = C.topk(sparse(method).scores(q, o.drop), want, true);
    else if (method === 'dense') hits = await dense(want);
    else {
      const cand = Math.max(+S.retr.cand, want);
      lists.sparse = C.topk(sparse(S.retr.hybSparse).scores(q, o.drop), cand, true);
      lists.dense = await dense(cand);
      hits = C.fuse(lists, { method: S.retr.fusion, k: +S.retr.rrfK, alpha: +S.retr.alpha });
    }
    if (parentMode) { const seen = new Set(); hits = hits.filter(h => { const p = cs.chunks[h.i].parent; if (seen.has(p)) return false; seen.add(p); return true; }); }
    hits = hits.slice(0, k).map((h, r) => Object.assign(h, { rank: r + 1, chunk: cs.chunks[h.i], unit: B.units[h.i] }));
    return { q, method, hits, lists, ms: C.now() - t, visited, n: cs.chunks.length };
  }

  // ----------------------------------------------------------- questions
  function qSource() { const s = S.test.src; if (s !== 'auto') return s; return D.docs.some(d => d.src === 'squad') ? 'squad' : 'probe'; }
  async function questions() {
    const src = qSource(); const key = [src, S.test.n, S.test.seed, S.test.drop, S.test.own, docsKey()].join('|');
    if (D.questions && D.qKey === key) return D.questions;
    let qs = [];
    if (src === 'squad') { await loadSquad(); qs = C.squadQuestions(D.docs, D.squad.qa, +S.test.n, +S.test.seed); }
    else if (src === 'probe') qs = C.probeQuestions(D.docs, +S.test.n, +S.test.seed, +S.test.drop);
    else { const r = C.ownQuestions(D.docs, S.test.own); qs = r.qs; if (r.miss.length) toast(`${r.miss.length} line(s) skipped: no answer text found in the documents.`); }
    D.questions = qs; D.qKey = key; return qs;
  }
  const KS = [1, 3, 5, 10];
  async function evaluate(label, method) {
    method = method || S.retr.method;
    const qs = await questions(); if (!qs.length) throw new Error('No test questions. Pick another question source.');
    await build(method);
    const rows = [], per = []; const t = C.now();
    for (let i = 0; i < qs.length; i++) {
      if (i % 10 === 0) { checkStop(); prog(`Scoring ${label || METHODS[method]}: question ${i + 1} of ${qs.length}`, i / qs.length); await C.tick(); }
      const q = qs[i]; const r = await search(q.q, 20, { method });
      const units = r.hits.map(h => h.unit);
      const sc = C.scoreQuestion(q, units, KS, idealCount(q)); sc.ms = r.ms; rows.push(sc);
      per.push({ q, rank: sc.firstRank, top: r.hits.slice(0, 3).map(h => h.i) });
    }
    const m = C.summarize(rows, KS); m.ms = rows.reduce((a, r) => a + r.ms, 0) / rows.length;
    const run = { id: D.runs.length + 1, label: label || describe(method), method, chunker: S.chunk.strategy, chunkCfg: chunkCfg(), src: qSource(), n: qs.length, m, per, total: C.now() - t, nChunks: B.cs.chunks.length, model: needsDense(method) ? S.retr.model : null, index: needsDense(method) ? S.retr.index : null };
    D.runs.push(run); return run;
  }
  const idealMemo = new Map();
  function idealCount(q) { const k = B.csKey + q.id + q.d + ':' + q.start; if (!idealMemo.has(k)) idealMemo.set(k, C.idealCount(B.units, q)); return idealMemo.get(k); }
  function describe(method) {
    method = method || S.retr.method; const r = S.retr; const c = S.chunk;
    const ch = CHUNKERS[c.strategy] + (c.strategy === 'sentence' ? ` ${c.sentN}/${c.sentOv}` : c.strategy === 'parent' ? ` ${c.size}→${c.childSize}` : ` ${c.size}/${c.overlap}`);
    const ret = method === 'dense' ? `${C.DENSE[r.model].label} · ${r.index}` : method === 'hybrid' ? `${METHODS[r.hybSparse]} + ${C.DENSE[r.model].label} · ${r.fusion === 'rrf' ? 'RRF' : 'α=' + r.alpha}` : METHODS[method];
    return `${ret} · ${ch}`;
  }

  // ----------------------------------------------------------- generation
  async function generate(q) {
    const g = GENS[S.gen.model]; const r = await search(q, +S.gen.k);
    const ctxs = r.hits.map(h => h.unit);
    let ans = '', prompt = '', t = C.now();
    if (g.kind === 'extract') {
      const sp = sparse('bm25'); const qt = sp.qterms(q); let best = null; const inv = sp.inv || (sp.inv = [...sp.vocab.keys()]);
      ctxs.forEach((u, ci) => C.sentenceSpans(u.text).forEach(([s, e]) => {
        const sent = u.text.slice(s, e); const toks = new Set(C.tokenize(sent)); let sc = 0;
        qt.forEach((_, id) => { if (toks.has(inv[id])) sc += sp.idf[id]; });
        sc *= 1 / (1 + 0.15 * ci);
        if (!best || sc > best.sc) best = { sc, sent, ci };
      }));
      ans = best && best.sc > 0 ? `${best.sent} [${best.ci + 1}]` : "I don't know.";
      prompt = '(extractive: no prompt; the sentence that shares the most rare words with the question)';
    } else {
      const budget = g.ctx; let used = 0; const parts = [];
      ctxs.forEach((u, i) => { const w = u.text.split(/\s+/); const take = Math.max(0, Math.min(w.length, budget - used)); if (take > 0) { parts.push(`[${i + 1}] ${u.title}: ${w.slice(0, take).join(' ')}`); used += take; } });
      prompt = S.gen.prompt.replace('{context}', parts.join('\n')).replace('{question}', q);
      prog(`Loading ${g.label}`, 0);
      if (g.kind === 't2t') {
        const p = await pipe('text2text-generation', g.id, { dtype: g.dtype });
        prog('Generating the answer', 0.5);
        const o = await p(prompt, { max_new_tokens: +S.gen.maxTok }); ans = o[0].generated_text;
      } else {
        const p = await pipe('text-generation', g.id, { dtype: g.dtype });
        prog('Generating the answer', 0.5);
        const o = await p([{ role: 'system', content: 'You answer questions from the given context only and cite passages like [1].' }, { role: 'user', content: prompt }], { max_new_tokens: +S.gen.maxTok, do_sample: false });
        const gt = o[0].generated_text; ans = Array.isArray(gt) ? gt[gt.length - 1].content : String(gt);
      }
    }
    D.lastGen = { q, ans, prompt, r, ms: C.now() - t, model: S.gen.model };
    D.last = r;
    return D.lastGen;
  }

  // ======================================================== UI: controls
  // Control specs, rendered from one place so the Tabs view and the
  // Workflow side panel always show the same settings.
  function seg(k, label, opts, hint) {
    const v = String(get(k));
    return `<div class="ctl"><label><span>${label}</span></label><div class="seg" data-k="${k}">${opts.map(([o, t]) => `<button type="button" data-v="${esc(o)}" class="${String(o) === v ? 'on' : ''}">${t}</button>`).join('')}</div>${hint ? `<p class="hint">${hint}</p>` : ''}</div>`;
  }
  function range(k, label, min, max, step, hint) {
    const v = get(k);
    return `<div class="ctl"><label><span>${label}</span><output data-out="${k}">${esc(v)}</output></label><input type="range" data-k="${k}" min="${min}" max="${max}" step="${step || 1}" value="${esc(v)}">${hint ? `<p class="hint">${hint}</p>` : ''}</div>`;
  }
  function select(k, label, opts, hint) {
    const v = String(get(k));
    return `<div class="ctl"><label><span>${label}</span></label><select data-k="${k}">${opts.map(([o, t]) => `<option value="${esc(o)}"${String(o) === v ? ' selected' : ''}>${esc(t)}</option>`).join('')}</select>${hint ? `<p class="hint">${hint}</p>` : ''}</div>`;
  }
  function check(k, label) { return `<label class="small rp-chk"><input type="checkbox" data-k="${k}"${get(k) ? ' checked' : ''}> ${label}</label>`; }
  function text(k, label, ph) { return `<div class="ctl"><label><span>${label}</span></label><input type="text" class="txt" data-k="${k}" value="${esc(get(k))}" placeholder="${esc(ph || '')}"></div>`; }

  const CTL = {
    chunk() {
      const c = S.chunk; const st = c.strategy; let h = '';
      h += select('chunk.strategy', 'Strategy', Object.entries(CHUNKERS), CHUNK_HELP[st]);
      if (st === 'sentence') h += `<div class="lab-ctl2">${range('chunk.sentN', 'Sentences per chunk', 1, 20, 1)}${range('chunk.sentOv', 'Overlap (sentences)', 0, Math.max(0, c.sentN - 1), 1)}</div>`;
      else h += `<div class="lab-ctl2">${range('chunk.size', st === 'parent' ? 'Parent size (words)' : st === 'paragraph' ? 'Split paragraphs longer than (words)' : 'Chunk size (words)', 20, 1000, 10)}${range('chunk.overlap', st === 'parent' ? 'Parent overlap (words)' : 'Overlap (words)', 0, Math.min(300, c.size - 10), 5)}</div>`;
      if (st === 'parent') h += `<div class="lab-ctl2">${range('chunk.childSize', 'Child size (words)', 10, 300, 5)}${range('chunk.childOv', 'Child overlap (words)', 0, Math.max(0, Math.min(100, c.childSize - 5)), 5)}</div>`;
      if (st === 'recursive') h += text('chunk.seps', 'Separators, tried in order (| between them, ␠ = space)', '\\n\\n | \\n | . | ␠');
      if (st === 'section') h += check('chunk.prefix', 'Prefix each chunk with “Title &gt; Section” for the retriever');
      return h;
    },
    retr() {
      const r = S.retr; const m = r.method; let h = '';
      h += seg('retr.method', 'Retriever', Object.entries(METHODS));
      if (m === 'bm25' || (m === 'hybrid' && r.hybSparse === 'bm25')) h += `<div class="lab-ctl2">${range('retr.k1', 'BM25 k1 (term saturation)', 0, 3, 0.1)}${range('retr.b', 'BM25 b (length normalisation)', 0, 1, 0.05)}</div>`;
      if (m === 'tfidf' || (m === 'hybrid' && r.hybSparse === 'tfidf')) h += `<div class="lab-ctl2">${seg('retr.ngram', 'TF-IDF n-grams', [[1, 'Words'], [2, 'Words + bigrams']])}<div class="ctl"><label><span>Term frequency</span></label>${check('retr.sublinear', 'sublinear (1 + log tf)')}</div></div>`;
      if (m !== 'dense') h += `<div class="row rp-chks">${check('retr.stop', 'drop stop words')}${check('retr.stem', 'strip plural endings')}</div>`;
      if (m === 'hybrid') h += `<div class="lab-ctl2">${seg('retr.hybSparse', 'Sparse half', [['bm25', 'BM25'], ['tfidf', 'TF-IDF']])}${seg('retr.fusion', 'Fusion', [['rrf', 'Reciprocal rank'], ['linear', 'Weighted scores']])}</div>` +
        `<div class="lab-ctl2">${r.fusion === 'rrf' ? range('retr.rrfK', 'RRF k', 1, 100, 1) : range('retr.alpha', 'α: weight on dense', 0, 1, 0.05)}${range('retr.cand', 'Candidates from each retriever', 10, 200, 10)}</div>`;
      if (needsDense(m)) {
        h += select('retr.model', 'Embedding model', Object.entries(C.DENSE).map(([k, d]) => [k, d.local ? `${d.label} · 128-d · no download` : `${d.label} · ${d.d}-d · ≈ ${d.mb} MB`]), DENSE_HELP(r.model));
        h += seg('retr.index', 'Vector index (FAISS-style)', [['Flat', 'Flat (exact)'], ['HNSW', 'HNSW'], ['IVF', 'IVF'], ['PQ', 'PQ']]);
        if (r.index === 'HNSW') h += `<div class="lab-ctl2">${range('retr.M', 'M (links per node)', 4, 48, 4)}${range('retr.efC', 'efConstruction', 16, 400, 8)}</div>${range('retr.efS', 'efSearch (query beam)', 8, 256, 8)}`;
        if (r.index === 'IVF') h += `<div class="lab-ctl2">${range('retr.nlist', 'nlist (clusters)', 2, 128, 2)}${range('retr.nprobe', 'nprobe (clusters searched)', 1, 32, 1)}</div>`;
        if (r.index === 'PQ') h += range('retr.pqM', 'Sub-vectors m (bytes per vector)', 4, 64, 4);
      }
      h += range('retr.topk', 'Top-k chunks returned', 1, 20, 1);
      return h;
    },
    test() {
      const t = S.test; let h = '';
      h += select('test.src', 'Test questions', [['auto', 'Automatic (SQuAD questions if the SQuAD sample is loaded, else sentence probes)'], ['squad', 'SQuAD v1.1: crowd-written questions (SQuAD articles only)'], ['probe', 'Sentence probes: a sentence from a document is the query'], ['own', 'My own questions with answers']]);
      h += `<div class="lab-ctl2">${range('test.n', 'Number of questions', 10, 1000, 10)}${range('test.seed', 'Random seed', 1, 99, 1)}</div>`;
      if (qSource() === 'probe') h += range('test.drop', 'Probe difficulty: share of content words dropped', 0, 0.8, 0.1, 'At 0 the query is a sentence copied from the text, which keyword search finds almost always. Dropping words makes the query shorter and vaguer, closer to a real question.');
      if (qSource() === 'own') h += `<div class="ctl"><label><span>One per line: question | answer text (more answers with more |)</span></label><textarea class="txt" rows="5" data-k="test.own" placeholder="Who wrote the first algorithm for a machine? | Ada Lovelace">${esc(t.own)}</textarea></div>`;
      return h;
    },
    gen() {
      let h = select('gen.model', 'Answer model', Object.entries(GENS).map(([k, g]) => [k, g.label]));
      h += `<div class="lab-ctl2">${range('gen.k', 'Passages in the prompt', 1, 10, 1)}${range('gen.maxTok', 'Max answer tokens', 16, 256, 16)}</div>`;
      if (GENS[S.gen.model].kind !== 'extract') h += `<div class="ctl"><label><span>Prompt template · {context} and {question} are filled in</span></label><textarea class="txt mono" rows="7" data-k="gen.prompt">${esc(S.gen.prompt)}</textarea></div>`;
      return h;
    },
    corpusWiki() {
      return `<div class="lab-ctl2">${range('corpus.wikiN', 'Articles to sample', 5, 200, 5)}${range('corpus.wikiMin', 'Skip articles shorter than (words)', 0, 2000, 50)}</div>` + check('corpus.wikiLatest', 'use today’s version instead of the 1 November 2021 revision');
    },
  };
  const CHUNK_HELP = {
    fixed: 'Windows of N words that overlap by M words. Simple, and every chunk has the same size.',
    sentence: 'Groups of whole sentences, so no chunk starts or ends mid-sentence.',
    paragraph: 'One chunk per paragraph (blank line). Very long paragraphs are cut into windows.',
    section: 'Chunks never cross a heading: long sections fall back to windows inside the section. Wikipedia sections, Markdown headings and PDF pages count as sections.',
    recursive: 'Split on the first separator; any piece still too long is split on the next one. Then small pieces are merged back up to the size (LangChain-style).',
    parent: 'Small-to-big: small child chunks are searched, and their larger parent window is returned to the reader.',
  };
  const DENSE_HELP = (m) => { const d = C.DENSE[m]; if (d.local) return 'Latent semantic analysis: a 128-dimensional SVD of the TF-IDF matrix, fitted on your chunks. A real dense retriever that needs no download, but much weaker than the neural models.'; return `${d.hf} · reads at most ${d.max} tokens (about ${Math.round(d.max * 0.75)} words) per chunk; longer chunks are cut.${d.q ? ' Queries get the prefix “' + esc(d.q.trim()) + '”.' : ''} Downloads once, then cached.`; };

  function renderCtls(group) { $$(`.rp-ctls[data-g="${group}"]`).forEach(el => { el.innerHTML = CTL[group](); }); }
  const GROUP_OF = { chunk: 'chunk', retr: 'retr', test: 'test', gen: 'gen', corpus: 'corpusWiki' };
  function onCtl(el, final) {
    const k = el.dataset.k; if (!k) return;
    let v;
    if (el.type === 'checkbox') v = el.checked;
    else if (el.type === 'range') v = +el.value;
    else v = el.value;
    set(k, v);
    $$(`output[data-out="${k}"]`).forEach(o => { o.textContent = v; });
    if (el.type === 'range') $$(`input[data-k="${k}"]`).forEach(o => { if (o !== el) o.value = v; });
    if (final) settingsChanged(k);
  }
  function settingsChanged(k) {
    const g = k.split('.')[0];
    if (g === 'test') D.questions = null;
    renderCtls(GROUP_OF[g]);
    if (g === 'chunk') renderChunks();
    if (g === 'retr' || g === 'chunk') renderIndex();
    if (g === 'test') renderTestCtl();
    refresh();
  }
  document.addEventListener('input', e => { const el = e.target.closest('[data-k]'); if (el && el.tagName !== 'DIV') onCtl(el, el.type === 'text' || el.tagName === 'TEXTAREA' ? false : false); });
  document.addEventListener('change', e => { const el = e.target.closest('[data-k]'); if (el && el.tagName !== 'DIV') onCtl(el, true); });
  document.addEventListener('click', e => {
    const b = e.target.closest('.seg[data-k] button'); if (!b) return;
    const sg = b.parentElement; const k = sg.dataset.k; const cur = get(k);
    const v = typeof cur === 'number' ? +b.dataset.v : b.dataset.v;
    set(k, v); settingsChanged(k);
  });

  // ============================================================ UI: stages
  const STAGES = [
    { id: 'corpus', t: 'Knowledge base', sub: () => D.docs.length ? `${D.docs.length} docs · ${fmt(D.docs.reduce((a, d) => a + d.words, 0), 0)} words` : 'empty' },
    { id: 'chunk', t: 'Chunking', sub: () => B.cs ? `${CHUNKERS[S.chunk.strategy]} · ${B.cs.chunks.length} chunks` : CHUNKERS[S.chunk.strategy] },
    { id: 'index', t: 'Retriever & index', sub: () => (isBuilt() ? '✓ ' : '') + (needsDense() ? `${S.retr.method === 'hybrid' ? 'hybrid' : C.DENSE[S.retr.model].label} · ${S.retr.index}` : METHODS[S.retr.method]) },
    { id: 'search', t: 'Search', sub: () => `top-${S.retr.topk}` },
    { id: 'test', t: 'Retrieval test', sub: () => D.runs.length ? `${D.runs.length} run${D.runs.length > 1 ? 's' : ''} · hit@5 ${pct(D.runs[D.runs.length - 1].m['hit@5'])}` : 'hit@k, MRR, nDCG' },
    { id: 'gen', t: 'Generate', sub: () => GENS[S.gen.model].label.split(' (')[0].split(' · ')[0] },
    { id: 'export', t: 'Export', sub: () => 'Python, YAML, data' },
  ];
  let CUR = 'corpus';
  function sideList() {
    $('#sideList').innerHTML = STAGES.map((s, i) => `<li><a class="sitem${s.id === CUR ? ' on' : ''}" href="#${s.id}" data-stage="${s.id}"><span class="n">${i + 1}</span><span class="t">${s.t}<span class="sub">${esc(s.sub())}</span></span></a></li>`).join('');
  }
  function show(id) {
    if (!STAGES.some(s => s.id === id)) id = 'corpus';
    CUR = id; $$('.stage').forEach(s => { s.hidden = s.dataset.stage !== id; });
    sideList(); const st = STAGES.find(s => s.id === id); $('#stPill').innerHTML = `<b>${st.t}</b>`;
    if (location.hash.slice(1) !== id && !RP.view && !(!RP.ready && /^(workflow|statistical|dependency)$/.test(location.hash.slice(1)))) history.replaceState(null, '', '#' + id);
    if (id === 'export') renderExport();
    if (id === 'chunk') renderChunks();
    if (id === 'index') renderIndex();
    if (id === 'test') renderRuns();
    if (window.RPV && RPV.cur() !== 'tabs') RPV.set('tabs');
    window.scrollTo({ top: 0 });
  }
  document.addEventListener('click', e => { const a = e.target.closest('.sitem'); if (!a) return; e.preventDefault(); show(a.dataset.stage); });

  const head = (n, t, p, act) => `<div class="ws-head"><div class="ws-t"><span class="ws-n">${n}</span><div><h2>${t}</h2><p>${p}</p></div></div><div class="ws-act">${act || ''}</div></div>`;
  const tool = (t, p, body, cls, id) => `<div class="tool ${cls || ''}"${id ? ` id="${id}"` : ''}><div class="tool-h"><div class="grow"><h3>${t}</h3>${p ? `<p>${p}</p>` : ''}</div></div>${body}</div>`;

  function buildStages() {
    $('#stages').innerHTML = `
<section class="stage" data-stage="corpus" id="st-corpus">${head(1, 'Knowledge base', 'Collect the documents the system can answer from: a random sample of Wikipedia as it was on 1 November 2021, the SQuAD articles (they come with test questions), or your own files.', '<a class="btn sm" href="../../dl/nlp/rag/">Learn: RAG →</a>')}
  <div class="pg2">
    ${tool('Add documents', 'Everything is added to one knowledge base, shown on the right.', `
      <div class="seg rp-tabs" id="cpTabs"><button data-v="wiki">Wikipedia 2021-11-01</button><button data-v="squad">SQuAD sample</button><button data-v="files">Your files</button></div>
      <div class="rp-tab" data-tab="wiki">
        <p class="hint">Random articles from English Wikipedia, each read at its last revision before <b>1 November 2021</b> (the <code>20211101</code> dump date) through the Wikipedia API. Articles created later are skipped. Headings are kept, so section-aware chunking works.</p>
        <div class="rp-ctls" data-g="corpusWiki"></div>
        <div class="row rp-btns"><button type="button" class="btn primary" id="wkGo">Sample random articles</button></div>
        <details class="rg-det"><summary>Fetch specific titles instead</summary>
          <textarea id="wkTitles" class="txt" rows="4" placeholder="One title per line, for example:&#10;Ada Lovelace&#10;Retrieval-augmented generation&#10;Indian Institute of Technology Bombay"></textarea>
          <div class="row rp-btns"><button type="button" class="btn sm primary" id="wkTitlesGo">Fetch these titles</button></div>
        </details>
      </div>
      <div class="rp-tab" data-tab="squad">
        <p class="hint">48 Wikipedia articles from the SQuAD v1.1 development set, with 10,570 crowd-written questions and answers: the best source for a real retrieval test. Click an article to add or remove it.</p>
        <div class="row rp-btns"><button type="button" class="btn sm" id="sqAll">All 48</button><button type="button" class="btn sm" id="sqSix">Six</button><button type="button" class="btn sm" id="sqNone">None</button></div>
        <div id="sqChips" class="rg-arts rp-chips"></div>
      </div>
      <div class="rp-tab" data-tab="files">
        <label class="rp-drop" id="fDrop"><input type="file" id="fIn" multiple accept=".txt,.md,.markdown,.html,.htm,.pdf,.json,.jsonl"><b>Drop files here or click to browse</b><span>.txt · .md · .html · .pdf · .json / .jsonl (title + text per record). Read on this page, never uploaded.</span></label>
        <details class="rg-det"><summary>Paste text</summary>
          <input type="text" id="pTitle" class="txt" placeholder="Title" style="width:100%;box-sizing:border-box;margin-top:8px">
          <textarea id="pText" rows="6" class="txt" placeholder="Paste notes, a paper or an article. Markdown headings (# Heading) become sections. A blank line starts a paragraph." style="margin-top:6px"></textarea>
          <div class="row rp-btns"><button type="button" class="btn sm primary" id="pAdd">Add to the knowledge base</button></div>
        </details>
      </div>`, 'rp-src')}
    ${tool('Your knowledge base', '', `<div id="kbStats" class="kpis rp-kpis"></div><div id="kbList" class="rp-kb"></div>
      <div class="row rp-btns"><button type="button" class="btn sm" id="kbSave">Download as JSON</button><button type="button" class="btn sm" id="kbClear">Remove all</button><span class="hint">A saved JSON file can be added back under “Your files”, so a random Wikipedia sample can be reused.</span></div>
      <div id="kbPrev"></div>`)}
  </div>
</section>
<section class="stage" data-stage="chunk" id="st-chunk" hidden>${head(2, 'Chunking', 'Cut the documents into the passages the retriever indexes. Every chunk keeps its character span in its document, so the retrieval test is fair across chunkers.', '<button type="button" class="btn sm" data-go="index">Next: retriever →</button>')}
  <div class="pg2">
    ${tool('Chunking strategy', '', '<div class="rp-ctls" data-g="chunk"></div><div id="chWarn"></div>')}
    ${tool('Result', '', '<div id="chStats" class="kpis rp-kpis"></div><div id="chHist"></div>')}
  </div>
  ${tool('Chunk map', 'Each colour is one chunk; darker text is covered by two chunks (the overlap). Click a chunk to see it on its own.', '<div class="row rp-btns"><select id="chDoc" class="rp-sel"></select></div><div id="chMap" class="rp-map"></div><div id="chOne"></div>')}
</section>
<section class="stage" data-stage="index" id="st-index" hidden>${head(3, 'Retriever and index', 'Choose how chunks are scored against a question and how they are stored for fast search.', '<a class="btn sm" href="../../dl/nlp/rag/">Learn: sparse vs dense →</a>')}
  <div class="pg2">
    ${tool('Retriever', '', '<div class="rp-ctls" data-g="retr"></div>')}
    ${tool('Build', '', '<div class="row rp-btns"><button type="button" class="btn primary" id="ixBuild">Build the index</button></div><div id="ixInfo"></div><div id="ixViz"></div>')}
  </div>
</section>
<section class="stage" data-stage="search" id="st-search" hidden>${head(4, 'Search', 'Ask the index a question and see which chunks come back, with their scores and why.', '<button type="button" class="btn sm" data-view-go="dep">Trace it in the Dependency view →</button>')}
  ${tool('Query', '', `<div class="row rp-q"><input type="search" id="sQ" class="txt" placeholder="Ask about your documents" aria-label="Question"><button type="button" class="btn primary" id="sGo">Search</button><button type="button" class="btn" id="sSample">Test question</button></div><p class="hint" id="sHint"></p>`)}
  <div id="sOut"></div>
</section>
<section class="stage" data-stage="test" id="st-test" hidden>${head(5, 'Retrieval test', 'Score the retriever on many questions whose evidence location is known. A chunk is relevant when it overlaps the gold evidence span.', '')}
  <div class="pg2">
    ${tool('Questions', '', '<div class="rp-ctls" data-g="test"></div><div id="tQs" class="hint"></div>')}
    ${tool('Run', 'Each run is kept below, so change one setting at a time and run again.', `<div class="row rp-btns"><button type="button" class="btn primary" id="tRun">Test the current set-up</button></div>
      <div class="row rp-btns"><button type="button" class="btn sm" id="tCmpR">Compare retrievers</button><button type="button" class="btn sm" id="tCmpC">Compare chunkers</button><button type="button" class="btn sm" id="tCmpK">Compare HNSW efSearch</button><button type="button" class="btn sm" id="tClear">Clear runs</button></div>
      <p class="hint">“Compare retrievers” runs TF-IDF, BM25, the chosen dense model and the hybrid on the same chunks and questions. “Compare chunkers” keeps the retriever and tries all six chunkers (dense models re-embed every time).</p>
      <details class="rg-det"><summary>What the metrics mean</summary><ul class="rp-def">
        <li><b>hit@k</b>: share of questions with at least one relevant chunk in the top k (also called recall@k or top-k accuracy).</li>
        <li><b>recall@k</b>: share of the gold evidence characters covered by the top k.</li>
        <li><b>precision@k</b>: share of the top-k text that is gold evidence. Big chunks score low: the reader has to dig.</li>
        <li><b>answer@k</b> (SQuAD and own questions): a top-k chunk contains a reference answer string.</li>
        <li><b>MRR</b>: mean of 1 / rank of the first relevant chunk (0 if not in the top 10).</li>
        <li><b>nDCG@10</b>: rewards relevant chunks near the top; ideal = all chunks that overlap the evidence.</li></ul></details>`)}
  </div>
  <div id="tOut"></div>
</section>
<section class="stage" data-stage="gen" id="st-gen" hidden>${head(6, 'Generate', 'The reader: a small open model reads the retrieved passages and writes the answer with citations. Runs in your browser.', '')}
  <div class="pg2">
    ${tool('Answer model', '', '<div class="rp-ctls" data-g="gen"></div>')}
    ${tool('Ask', '', `<div class="row rp-q"><input type="search" id="gQ" class="txt" placeholder="Ask a question" aria-label="Question"><button type="button" class="btn primary" id="gGo">Answer</button><button type="button" class="btn" id="gSample">Test question</button></div><div id="gOut"></div>`)}
  </div>
</section>
<section class="stage" data-stage="export" id="st-export" hidden>${head(7, 'Export', 'Take the pipeline with you: the same settings as a config for the rag/ package, a stand-alone Python script, and the data.', '')}
  <div class="pg2">
    ${tool('Config for rag/ (ragkit)', 'Save as <code>configs/playground.yaml</code> and run <code>python scripts/rag_check.py --config configs/playground.yaml</code>.', '<pre class="code" id="exYaml"></pre><div class="row rp-btns"><button type="button" class="btn sm" data-dl="yaml">Download YAML</button><button type="button" class="btn sm" data-copy="exYaml">Copy</button></div>')}
    ${tool('Data', '', `<div class="row rp-btns rp-col"><button type="button" class="btn sm" data-dl="corpus">Knowledge base (JSON)</button><button type="button" class="btn sm" data-dl="chunks">Chunks (JSONL)</button><button type="button" class="btn sm" data-dl="qs">Test questions (JSONL)</button><button type="button" class="btn sm" data-dl="runs">Retrieval-test runs (CSV)</button><button type="button" class="btn sm" id="exReset">Reset all settings</button></div>`)}
  </div>
  ${tool('Stand-alone Python', 'rank_bm25, scikit-learn, sentence-transformers and faiss-cpu, following your settings.', '<pre class="code" id="exPy"></pre><div class="row rp-btns"><button type="button" class="btn sm" data-dl="py">Download .py</button><button type="button" class="btn sm" data-copy="exPy">Copy</button></div>')}
</section>`;
    ['chunk', 'retr', 'test', 'gen', 'corpusWiki'].forEach(renderCtls);
    cpTab(S.corpus.tab);
  }
  function cpTab(t) { S.corpus.tab = t; saveS(); $$('#cpTabs button').forEach(b => b.classList.toggle('on', b.dataset.v === t)); $$('.rp-tab').forEach(x => { x.hidden = x.dataset.tab !== t; }); }

  // ---------------------------------------------------------- corpus view
  function renderCorpus() {
    const sq = D.squad; const on = new Set(D.docs.filter(d => d.src === 'squad').map(d => d.ai));
    if (sq) $('#sqChips').innerHTML = sq.articles.map((a, i) => `<button type="button" class="rg-art${on.has(i) ? ' on' : ''}" data-ai="${i}">${esc(a.t)} <span>${sq.qa.filter(r => r[0] === i).length}</span></button>`).join('');
    const words = D.docs.reduce((a, d) => a + d.words, 0);
    const bySrc = {}; D.docs.forEach(d => { bySrc[d.src] = (bySrc[d.src] || 0) + 1; });
    $('#kbStats').innerHTML = kpi('Documents', fmt(D.docs.length, 0), Object.entries(bySrc).map(([k, v]) => `${v} ${({ wiki: 'Wikipedia', squad: 'SQuAD', file: 'file', own: 'pasted' })[k] || k}`).join(' · ')) + kpi('Words', fmt(words, 0), D.docs.length ? `${fmt(words / D.docs.length, 0)} per document` : '') + kpi('Sections', fmt(D.docs.reduce((a, d) => a + d.sections.length, 0), 0), '');
    $('#kbList').innerHTML = D.docs.length ? `<table class="rp-tbl"><thead><tr><th>Title</th><th>Source</th><th class="r">Words</th><th class="r">Sections</th><th></th></tr></thead><tbody>${D.docs.map((d, i) => `<tr><td><a href="#" data-prev="${i}">${esc(d.title)}</a></td><td>${esc(d.src === 'wiki' ? 'Wikipedia ' + (d.ts || '').slice(0, 10) : d.src === 'squad' ? 'SQuAD' : d.file || 'pasted')}</td><td class="r">${fmt(d.words, 0)}</td><td class="r">${d.sections.length}</td><td><button type="button" class="rp-x" data-rm="${i}" aria-label="Remove ${esc(d.title)}">×</button></td></tr>`).join('')}</tbody></table>` : '<p class="hint">Empty. Add documents on the left.</p>';
    sideList();
  }
  function kpi(k, v, s) { return `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div>${s ? `<div class="s">${s}</div>` : ''}</div>`; }
  function docPreview(i) {
    const d = D.docs[i]; if (!d) return;
    $('#kbPrev').innerHTML = `<div class="rp-prev"><div class="rp-prev-h"><b>${esc(d.title)}</b>${d.url ? ` · <a href="${esc(d.url)}" target="_blank" rel="noopener">source</a>` : ''}<button type="button" class="rp-x" data-close-prev>×</button></div>${d.sections.slice(0, 40).map(s => `<h4>${esc(s.heading)}</h4><p>${esc(d.text.slice(s.start, s.end).slice(0, 700))}${s.end - s.start > 700 ? '…' : ''}</p>`).join('')}</div>`;
  }

  // ---------------------------------------------------------- chunk view
  function renderChunks() {
    if (!$('#chStats')) return;
    if (!D.docs.length) { $('#chStats').innerHTML = '<p class="hint">Add documents first.</p>'; $('#chHist').innerHTML = ''; $('#chMap').innerHTML = ''; return; }
    const cs = chunks(); const st = C.chunkStats(cs);
    $('#chStats').innerHTML = kpi('Chunks', fmt(st.chunks, 0), cs.parents.length ? `${cs.parents.length} parents returned` : `${fmt(st.chunks / D.docs.length, 1)} per document`) + kpi('Words per chunk', fmt(st.mean, 0), `median ${st.median} · ${st.min}–${st.max}`) + kpi('Indexed text', fmt(cs.chunks.reduce((a, c) => a + c.n, 0), 0), 'words incl. overlap');
    $('#chHist').innerHTML = RPV_hist(st.words, 'Words per chunk');
    const tokens = st.mean * 1.33; const dm = C.DENSE[S.retr.model];
    $('#chWarn').innerHTML = needsDense() && !dm.local && st.max * 1.33 > dm.max ? `<p class="rp-note warn">${dm.label} reads at most ${dm.max} tokens (≈ ${Math.round(dm.max * 0.75)} words). ${pct(st.words.filter(w => w * 1.33 > dm.max).length / st.words.length)} of these chunks are longer (mean ≈ ${Math.round(tokens)} tokens), so their tails are invisible to the dense retriever. Smaller chunks or a 512-token model fix this.</p>` : '';
    const sel = $('#chDoc'); const cur = +sel.value || 0;
    sel.innerHTML = D.docs.map((d, i) => `<option value="${i}"${i === cur ? ' selected' : ''}>${esc(d.title)}</option>`).join('');
    chunkMap(Math.min(cur, D.docs.length - 1));
  }
  function chunkMap(di) {
    const d = D.docs[di]; const cs = B.cs; if (!d || !cs) return;
    const mine = cs.chunks.filter(c => c.d === di); const text = d.text.slice(0, 20000);
    const pts = new Set([0, text.length]); mine.forEach(c => { if (c.start < text.length) pts.add(c.start); if (c.end < text.length) pts.add(c.end); });
    d.sections.forEach(s => { if (s.start < text.length) pts.add(s.start); });
    const P = [...pts].sort((a, b) => a - b); let h = '';
    const secStart = new Map(d.sections.map(s => [s.start, s.heading]));
    for (let j = 0; j + 1 < P.length; j++) {
      const a = P[j], b = P[j + 1]; if (secStart.has(a) && d.sections.length > 1) h += `<span class="rp-sec">§ ${esc(secStart.get(a))}</span>`;
      const cov = mine.filter(c => c.start <= a && c.end >= b); const seg = esc(text.slice(a, b));
      if (!cov.length) { h += `<span class="rp-gap">${seg}</span>`; continue; }
      const c0 = cov[cov.length - 1]; h += `<span class="rp-c c${c0.id % 6}${cov.length > 1 ? ' ov' : ''}" data-ci="${c0.id}" title="chunk ${c0.id + 1}">${seg}</span>`;
    }
    $('#chMap').innerHTML = h + (d.text.length > 20000 ? '<p class="hint">Showing the first 20,000 characters.</p>' : '');
  }

  // ---------------------------------------------------------- index view
  function renderIndex() {
    if (!$('#ixInfo')) return;
    const built = isBuilt(); const r = S.retr;
    let h = `<p class="hint">${built ? 'Built for the current settings.' : D.docs.length ? 'Not built for the current settings yet. Searching or testing builds it too.' : 'Add documents first.'}${needsDense() && !C.DENSE[r.model].local && !denseReady() ? ` The first build downloads ${C.DENSE[r.model].label} (≈ ${C.DENSE[r.model].mb} MB) and embeds every chunk: about a minute per 1,000 chunks on a laptop.` : ''}</p>`;
    if (B.cs && built) {
      const n = B.cs.chunks.length; const tiles = [kpi('Chunks indexed', fmt(n, 0), '')];
      const sk = r.method === 'hybrid' ? r.hybSparse : r.method;
      if (B.sparse[sk]) { const sp = B.sparse[sk].ix; tiles.push(kpi('Vocabulary', fmt(sp.vocab.size, 0), `${METHODS[sk]} inverted index · ${bytes(sp.bytes())}`)); }
      if (needsDense() && B.vix) { const E = B.dense[denseKey(r.model)]; tiles.push(kpi('Embeddings', `${n}×${E.d}`, `${C.DENSE[r.model].label} · ${ms(E.ms)}`)); tiles.push(kpi(`${r.index} index`, bytes(B.vix.bytes()), `built in ${ms(B.vix.buildMs)}`)); }
      h += `<div class="kpis rp-kpis">${tiles.join('')}</div>`;
    }
    $('#ixInfo').innerHTML = h;
    $('#ixViz').innerHTML = needsDense() && B.vix && built ? RPV_embedMap() : '';
    sideList();
  }

  // ---------------------------------------------------------- search view
  function hl(text, q) {
    const terms = new Set(C.tokenize(q, { stem: false }).concat(C.tokenize(q)));
    return esc(text).replace(/[\p{L}\p{N}]+/gu, w => { const l = w.toLowerCase(); return terms.has(l) || terms.has(C.stemS(l)) ? `<mark>${w}</mark>` : w; });
  }
  // Text of a returned unit, cut to max characters around the gold evidence when
  // there is one, with query words highlighted and the evidence underlined.
  function snippet(u, q, gold, max) {
    let a = 0, b = u.text.length;
    if (b > max) { if (gold) { const g0 = Math.max(0, gold.start - u.start); a = Math.max(0, Math.min(g0 - Math.floor(max / 3), b - max)); } b = Math.min(b, a + max); }
    const parts = [];
    if (gold) { const g0 = Math.max(a, gold.start - u.start), g1 = Math.min(b, gold.end - u.start); if (g1 > g0) { parts.push([a, g0, 0], [g0, g1, 1], [g1, b, 0]); } }
    if (!parts.length) parts.push([a, b, 0]);
    return (a > 0 ? '…' : '') + parts.map(([x, y, g]) => g ? `<u class="rp-gold">${hl(u.text.slice(x, y), q)}</u>` : hl(u.text.slice(x, y), q)).join('') + (b < u.text.length ? '…' : '');
  }
  function hitCard(h, q, gold) {
    const u = h.unit; const parts = h.parts ? Object.entries(h.parts).map(([k, p]) => `${k} #${p.rank}`).join(' · ') : '';
    const isGold = gold && u.d === gold.d && C.overlap(u.start, u.end, gold.start, gold.end) > 0;
    const parentNote = h.chunk.parent >= 0 ? `<p class="hint">Matched child chunk: “${esc(h.chunk.text.slice(0, 160))}${h.chunk.text.length > 160 ? '…' : ''}” → returning its ${u.n}-word parent.</p>` : '';
    return `<div class="rp-hit${isGold ? ' gold' : ''}"><div class="rp-hit-h"><span class="rp-rank">${h.rank}</span><b>${esc(u.title)}</b><span class="muted">› ${esc(u.section || '')}</span><span class="rp-sc">score ${fmt(h.score, 4)}${parts ? ' · ' + parts : ''}</span>${isGold ? '<span class="rp-tag ok">gold evidence</span>' : ''}</div>${parentNote}<p>${snippet(u, q, isGold ? gold : null, 1400)}</p></div>`;
  }
  async function doSearch(q, gold) {
    if (!q) return;
    await job('Searching', async () => {
      await build(); const r = await search(q, +S.retr.topk); r.gold = gold || null; D.last = r;
      const goldRank = gold ? r.hits.findIndex(h => h.unit.d === gold.d && C.overlap(h.unit.start, h.unit.end, gold.start, gold.end) > 0) : -1;
      $('#sOut').innerHTML = `<div class="rp-meta">${r.hits.length} of ${fmt(r.n, 0)} chunks · ${ms(r.ms)}${r.visited != null ? ` · ${S.retr.index} visited ${fmt(r.visited, 0)} vectors (${pct(r.visited / r.n)})` : ''} · ${esc(describe())}${gold ? ` · ${goldRank >= 0 ? `<b class="ok">gold evidence at rank ${goldRank + 1}</b>` : `<b class="bad">gold evidence not in the top ${S.retr.topk}</b>`}${gold.answers ? ` · answer: “${esc(gold.answers[0])}”` : ''}` : ''}</div>` + r.hits.map(h => hitCard(h, q, gold)).join('');
    });
  }
  async function sampleQ(target) {
    const qs = await questions(); if (!qs.length) { toast('No test questions for this knowledge base.'); return null; }
    const q = qs[Math.floor(Math.random() * qs.length)]; $(target).value = q.q; return q;
  }

  // ------------------------------------------------------------ test view
  async function renderTestCtl() {
    if (!$('#tQs')) return;
    if (!D.docs.length) { $('#tQs').textContent = 'Add documents first.'; return; }
    const qs = await questions().catch(() => []);
    $('#tQs').innerHTML = `${qs.length} questions ready (${({ squad: 'SQuAD', probe: 'sentence probes', own: 'your own' })[qSource()]}).${qs[0] ? ` Example: “${esc(qs[0].q)}”` : ''}`;
  }
  function renderRuns() {
    renderTestCtl();
    const R = D.runs; if (!$('#tOut')) return;
    if (!R.length) { $('#tOut').innerHTML = ''; return; }
    const last = R[R.length - 1]; const m = last.m; const hasAns = m['answer@5'] != null;
    let h = `<div class="kpis rp-kpis">${kpi('hit@1', pct(m['hit@1']), '')}${kpi('hit@5', pct(m['hit@5']), '')}${kpi('hit@10', pct(m['hit@10']), '')}${kpi('MRR', fmt(m.mrr, 3), '')}${kpi('nDCG@10', fmt(m.ndcg, 3), '')}${hasAns ? kpi('answer@5', pct(m['answer@5']), '') : kpi('precision@5', pct(m['precision@5']), '')}${kpi('Latency', ms(m.ms), 'per query')}</div>`;
    h += `<div class="pg2">${tool('hit@k for every run', 'How often the evidence is in the top k, as k grows.', RPV_curves(R))}${tool('Runs', '', runTable(R))}</div>`;
    const miss = last.per.filter(p => !p.rank || p.rank > 5).slice(0, 12);
    h += tool(`Misses in the latest run (${last.per.filter(p => !p.rank || p.rank > 5).length} of ${last.n} not in the top 5)`, 'Click one to search it and see what came back instead.', miss.length ? `<ul class="rp-miss">${miss.map(p => `<li><a href="#" data-miss="${esc(p.q.id)}">${esc(p.q.q)}</a> <span class="muted">· ${p.rank ? 'rank ' + p.rank : 'not in the top 20'} · evidence in ${esc(D.docs[p.q.d] ? D.docs[p.q.d].title : '?')}</span></li>`).join('')}</ul>` : '<p class="hint">None.</p>');
    $('#tOut').innerHTML = h;
  }
  function runTable(R) {
    const ans = R.some(r => r.m['answer@5'] != null);
    const best = {}; ['hit@1', 'hit@5', 'hit@10', 'mrr', 'ndcg', 'answer@5', 'precision@5'].forEach(k => { best[k] = Math.max(...R.map(r => r.m[k] ?? -1)); });
    const cell = (r, k, p) => `<td class="r${r.m[k] === best[k] ? ' best' : ''}">${p ? pct(r.m[k]) : fmt(r.m[k], 3)}</td>`;
    return `<div class="tblwrap"><table class="rp-tbl"><thead><tr><th>#</th><th>Set-up</th><th class="r">Qs</th><th class="r">hit@1</th><th class="r">hit@5</th><th class="r">hit@10</th><th class="r">MRR</th><th class="r">nDCG</th><th class="r">${ans ? 'ans@5' : 'prec@5'}</th><th class="r">ms/q</th></tr></thead><tbody>${R.map(r => `<tr><td>${r.id}</td><td>${esc(r.label)}<br><span class="muted">${r.nChunks} chunks · ${esc(r.src)}</span></td><td class="r">${r.n}</td>${cell(r, 'hit@1', 1)}${cell(r, 'hit@5', 1)}${cell(r, 'hit@10', 1)}${cell(r, 'mrr')}${cell(r, 'ndcg')}${cell(r, ans ? 'answer@5' : 'precision@5', 1)}<td class="r">${fmt(r.m.ms, 1)}</td></tr>`).join('')}</tbody></table></div>`;
  }

  // ------------------------------------------------------------- gen view
  function renderGen(G) {
    const cite = (s) => esc(s).replace(/\[(\d+)\]/g, '<sup class="rp-cite">[$1]</sup>');
    $('#gOut').innerHTML = `<div class="rp-ans"><div class="k">Answer · ${esc(GENS[G.model].label.split(' (')[0])} · ${ms(G.ms)}</div><p>${cite(G.ans)}</p></div>` +
      G.r.hits.map((h, i) => `<div class="rp-hit"><div class="rp-hit-h"><span class="rp-rank">${i + 1}</span><b>${esc(h.unit.title)}</b><span class="muted">› ${esc(h.unit.section || '')}</span></div><p>${hl(h.unit.text.slice(0, 600), G.q)}${h.unit.text.length > 600 ? '…' : ''}</p></div>`).join('') +
      `<details class="rg-det"><summary>The prompt sent to the model</summary><pre class="code">${esc(G.prompt)}</pre></details>`;
  }

  // ---------------------------------------------------------- export view
  function yaml() {
    const r = S.retr, c = S.chunk; const wiki = D.docs.filter(d => d.src === 'wiki').length;
    const strat = { fixed: 'fixed', section: 'section', recursive: 'recursive', parent: 'parent_child' }[c.strategy] || 'fixed';
    const dm = C.DENSE[r.model];
    return `# RAG playground settings for the rag/ package (ragkit).
# ${c.strategy === 'sentence' || c.strategy === 'paragraph' ? `Note: ragkit has no "${c.strategy}" chunker; "fixed" is used instead.\n# ` : ''}${dm.local ? 'Note: ragkit has no LSA embedder; bge-small-en-v1.5 is used instead.\n# ' : ''}Run: python scripts/rag_check.py --config configs/playground.yaml
corpus:
  source: ${wiki ? 'wiki' : 'files'}
  name: playground
  wiki:
    backend: remote
    dump_date: '20211101'
    n_articles: ${wiki || S.corpus.wikiN}
    seed: 42
    min_words: ${S.corpus.wikiMin}
  files:
    paths: []   # list your .txt / .md / .pdf files here
chunking:
  strategy: ${strat}
  size: ${c.size}
  overlap: ${c.overlap}
  add_heading_prefix: ${c.prefix ? 'true' : 'false'}
  separators: ${JSON.stringify(chunkCfg().seps)}
  child_size: ${c.childSize}
  child_overlap: ${c.childOv}
retrieval:
  method: ${r.method}
  top_k: ${r.topk}
  tfidf:
    ngram_max: ${r.ngram}
    sublinear_tf: ${r.sublinear ? 'true' : 'false'}
    min_df: 1
  bm25:
    k1: ${r.k1}
    b: ${r.b}
    variant: lucene
  dense:
    model: ${dm.hf || 'BAAI/bge-small-en-v1.5'}
    batch_size: 32
    device: auto
    faiss:
      index_type: ${r.index === 'Flat' ? 'flat' : 'hnsw'}
      hnsw_m: ${r.M}
      ef_construction: ${r.efC}
      ef_search: ${r.efS}
  hybrid:
    rrf_k: ${r.rrfK}
    candidates: ${r.cand}
eval:
  question_source: ${qSource() === 'own' ? 'file' : 'probe'}
  n_questions: ${S.test.n}
  seed: ${S.test.seed}
  ks: [1, 3, 5, 10]
`;
  }
  function python() {
    const r = S.retr, c = S.chunk; const dm = C.DENSE[r.model];
    const chunkFn = {
      fixed: `def chunk(text, size=${c.size}, overlap=${c.overlap}):\n    words = text.split()\n    step = max(1, size - overlap)\n    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]`,
      sentence: `import re\ndef chunk(text, n=${c.sentN}, overlap=${c.sentOv}):\n    sents = [s.strip() for s in re.findall(r"[^.!?\\n]+(?:[.!?]+|\\n|$)", text) if s.strip()]\n    step = max(1, n - overlap)\n    return [" ".join(sents[i:i + n]) for i in range(0, max(1, len(sents) - overlap), step)]`,
      paragraph: `def chunk(text, size=${c.size}):\n    out = []\n    for p in text.split("\\n\\n"):\n        w = p.split()\n        out += [" ".join(w[i:i + size]) for i in range(0, len(w), size)] if w else []\n    return out`,
      section: `# docs carry sections: [(heading, text), ...]\ndef chunk_sections(title, sections, size=${c.size}, overlap=${c.overlap}, prefix=${c.prefix ? 'True' : 'False'}):\n    out = []\n    for head, body in sections:\n        w = body.split(); step = max(1, size - overlap)\n        for i in range(0, max(1, len(w) - overlap), step):\n            t = " ".join(w[i:i + size])\n            out.append(f"{title} > {head}\\n{t}" if prefix else t)\n    return out`,
      recursive: `from langchain_text_splitters import RecursiveCharacterTextSplitter  # pip install langchain-text-splitters\nsplitter = RecursiveCharacterTextSplitter(separators=${JSON.stringify(chunkCfg().seps)}, chunk_size=${c.size}, chunk_overlap=${c.overlap},\n                                          length_function=lambda s: len(s.split()))\ndef chunk(text):\n    return splitter.split_text(text)`,
      parent: `def windows(words, size, overlap):\n    step = max(1, size - overlap)\n    return [words[i:i + size] for i in range(0, max(1, len(words) - overlap), step)]\n\ndef chunk(text):  # returns (child_text, parent_text) pairs: search children, return parents\n    out = []\n    for p in windows(text.split(), ${c.size}, ${c.overlap}):\n        for ch in windows(p, ${c.childSize}, ${c.childOv}):\n            out.append((" ".join(ch), " ".join(p)))\n    return out`,
    }[c.strategy];
    const sparseCode = (k) => k === 'bm25'
      ? `from rank_bm25 import BM25Okapi\nimport re\ntok = lambda s: re.findall(r"\\w+", s.lower())\nbm25 = BM25Okapi([tok(c) for c in chunks], k1=${r.k1}, b=${r.b})\ndef sparse_search(q, k):\n    s = bm25.get_scores(tok(q))\n    top = np.argsort(-s)[:k]\n    return [(int(i), float(s[i])) for i in top]`
      : `from sklearn.feature_extraction.text import TfidfVectorizer\nvec = TfidfVectorizer(sublinear_tf=${r.sublinear ? 'True' : 'False'}, ngram_range=(1, ${r.ngram}), stop_words="english")\nM = vec.fit_transform(chunks)\ndef sparse_search(q, k):\n    s = (M @ vec.transform([q]).T).toarray().ravel()\n    top = np.argsort(-s)[:k]\n    return [(int(i), float(s[i])) for i in top]`;
    const denseCode = `from sentence_transformers import SentenceTransformer\nimport faiss\nenc = SentenceTransformer("${dm.hf || 'BAAI/bge-small-en-v1.5'}")\nX = enc.encode([${dm.p ? `"${dm.p}" + c` : 'c'} for c in chunks], normalize_embeddings=True, batch_size=32).astype("float32")\n` +
      (r.index === 'HNSW' ? `index = faiss.IndexHNSWFlat(X.shape[1], ${r.M}, faiss.METRIC_INNER_PRODUCT)\nindex.hnsw.efConstruction = ${r.efC}\nindex.add(X)\nindex.hnsw.efSearch = ${r.efS}\n`
        : r.index === 'IVF' ? `q = faiss.IndexFlatIP(X.shape[1])\nindex = faiss.IndexIVFFlat(q, X.shape[1], ${r.nlist}, faiss.METRIC_INNER_PRODUCT)\nindex.train(X); index.add(X); index.nprobe = ${r.nprobe}\n`
          : r.index === 'PQ' ? `index = faiss.IndexPQ(X.shape[1], ${r.pqM}, 8, faiss.METRIC_INNER_PRODUCT)\nindex.train(X); index.add(X)\n` : `index = faiss.IndexFlatIP(X.shape[1])\nindex.add(X)\n`) +
      `def dense_search(q, k):\n    v = enc.encode([${dm.q ? `"${dm.q}" + q` : 'q'}], normalize_embeddings=True).astype("float32")\n    s, i = index.search(v, k)\n    return [(int(a), float(b)) for a, b in zip(i[0], s[0]) if a >= 0]`;
    let search = '';
    if (r.method === 'bm25' || r.method === 'tfidf') search = sparseCode(r.method) + `\nsearch = sparse_search`;
    else if (r.method === 'dense') search = denseCode + `\nsearch = dense_search`;
    else search = sparseCode(r.hybSparse) + '\n\n' + denseCode + `\n\ndef search(q, k, cand=${r.cand}):\n    lists = [sparse_search(q, cand), dense_search(q, cand)]\n    fused = {}\n` + (r.fusion === 'rrf' ? `    for L in lists:\n        for rank, (i, _) in enumerate(L, 1):\n            fused[i] = fused.get(i, 0) + 1 / (${r.rrfK} + rank)\n` : `    for w, L in zip([${(1 - r.alpha).toFixed(2)}, ${(+r.alpha).toFixed(2)}], lists):\n        s = np.array([x for _, x in L]); lo, hi = s.min(), s.max()\n        for i, x in L:\n            fused[i] = fused.get(i, 0) + w * ((x - lo) / (hi - lo) if hi > lo else 1)\n`) + `    return sorted(fused.items(), key=lambda t: -t[1])[:k]`;
    return `# RAG pipeline exported from the RAG playground (${describe()})
# pip install numpy rank_bm25 scikit-learn sentence-transformers faiss-cpu
import json, numpy as np

docs = json.load(open("knowledge_base.json"))  # "Knowledge base (JSON)" from the playground

${chunkFn}

${c.strategy === 'section' ? 'chunks = [c for d in docs for c in chunk_sections(d["title"], [(s["heading"], d["text"][s["start"]:s["end"]]) for s in d["sections"]])]' : c.strategy === 'parent' ? 'pairs = [p for d in docs for p in chunk(d["text"])]\nchunks = [c for c, _ in pairs]          # indexed\nparents = [p for _, p in pairs]         # returned' : 'chunks = [c for d in docs for c in chunk(d["text"])]'}
print(len(chunks), "chunks")

${search}

for i, score in search("your question here", ${r.topk}):
    print(round(score, 4), ${c.strategy === 'parent' ? 'parents[i][:200]' : 'chunks[i][:200]'})
`;
  }
  function renderExport() { if ($('#exYaml')) { $('#exYaml').textContent = yaml(); $('#exPy').textContent = python(); } }

  // ---------------------------------------------------------- refresh all
  function refresh() { sideList(); if (window.RPV) RPV.refresh(); }

  // ---------------------------------------------------------- event wiring
  function wire() {
    document.addEventListener('click', async e => {
      const t = e.target;
      const tb = t.closest('#cpTabs button'); if (tb) { cpTab(tb.dataset.v); return; }
      const chip = t.closest('#sqChips [data-ai]');
      if (chip) { const ai = +chip.dataset.ai; const i = D.docs.findIndex(d => d.src === 'squad' && d.ai === ai); if (i >= 0) D.docs.splice(i, 1); else D.docs.push(C.squadDoc(D.squad.articles[ai], ai)); corpusChanged(); return; }
      const go = t.closest('[data-go]'); if (go) { show(go.dataset.go); return; }
      const rm = t.closest('[data-rm]'); if (rm) { D.docs.splice(+rm.dataset.rm, 1); corpusChanged(); return; }
      const pv = t.closest('[data-prev]'); if (pv) { e.preventDefault(); docPreview(+pv.dataset.prev); return; }
      if (t.closest('[data-close-prev]')) { $('#kbPrev').innerHTML = ''; return; }
      const ci = t.closest('#chMap [data-ci]'); if (ci) { const c = B.cs.chunks[+ci.dataset.ci]; $('#chOne').innerHTML = `<div class="rp-hit"><div class="rp-hit-h"><span class="rp-rank">${c.id + 1}</span><b>${esc(c.title)}</b><span class="muted">› ${esc(c.section)} · ${c.n} words · characters ${c.start}–${c.end}${c.parent >= 0 ? ' · parent ' + (c.parent + 1) : ''}</span></div><pre class="rp-pre">${esc(c.itext)}</pre></div>`; return; }
      const ms_ = t.closest('[data-miss]'); if (ms_) { e.preventDefault(); const q = D.questions && D.questions.find(x => x.id === ms_.dataset.miss); if (q) { show('search'); $('#sQ').value = q.q; doSearch(q.q, q); } return; }
      const dl = t.closest('[data-dl]'); if (dl) { exportFile(dl.dataset.dl); return; }
      const cp = t.closest('[data-copy]'); if (cp) { navigator.clipboard.writeText($('#' + cp.dataset.copy).textContent).then(() => toast('Copied.')); return; }
      switch (t.id) {
        case 'wkGo': job('Sampling Wikipedia', async () => { const r = await wikiRandom(); const n = addDocs(r.got); toast(`Added ${n} Wikipedia articles (${r.tried} tried).`); }); break;
        case 'wkTitlesGo': { const list = $('#wkTitles').value.split('\n').map(s => s.trim()).filter(Boolean); if (!list.length) return; job('Fetching titles', async () => { const r = await wikiTitles(list); addDocs(r.got); toast(`Added ${r.got.length}.${r.miss.length ? ' Not found on ' + S.corpus.wikiDate.slice(0, 10) + ': ' + r.miss.join(', ') : ''}`); }); break; }
        case 'sqAll': D.docs = D.docs.filter(d => d.src !== 'squad').concat(D.squad.articles.map((a, i) => C.squadDoc(a, i))); corpusChanged(); break;
        case 'sqNone': D.docs = D.docs.filter(d => d.src !== 'squad'); corpusChanged(); break;
        case 'sqSix': D.docs = D.docs.filter(d => d.src !== 'squad').concat(SIX.map(i => C.squadDoc(D.squad.articles[i], i))); corpusChanged(); break;
        case 'pAdd': { const tx = $('#pText').value; if (!tx.trim()) return; addDocs([C.makeDoc($('#pTitle').value.trim() || 'Pasted text', tx, { src: 'own' })]); $('#pText').value = ''; toast('Added.'); break; }
        case 'kbClear': D.docs = []; corpusChanged(); break;
        case 'kbSave': exportFile('corpus'); break;
        case 'ixBuild': job('Building', async () => { await build(); renderIndex(); toast('Index built.'); }); break;
        case 'sGo': doSearch($('#sQ').value.trim()); break;
        case 'sSample': { const q = await sampleQ('#sQ'); if (q) doSearch(q.q, q); break; }
        case 'gGo': { const q = $('#gQ').value.trim(); if (q) job('Answering', async () => { await build(); renderGen(await generate(q)); }); break; }
        case 'gSample': { const q = await sampleQ('#gQ'); if (q) job('Answering', async () => { await build(); renderGen(await generate(q.q)); }); break; }
        case 'tRun': job('Testing', async () => { await evaluate(); renderRuns(); }); break;
        case 'tCmpR': job('Comparing retrievers', async () => {
          const fails = [];
          for (const m of ['tfidf', 'bm25', 'dense', 'hybrid']) { try { await evaluate(describe(m), m); renderRuns(); } catch (err) { if (err.message === 'stopped') throw err; fails.push(`${METHODS[m]}: ${err.message}`); } }
          if (fails.length) toast('Skipped ' + fails.join('; '));
        }); break;
        case 'tCmpC': job('Comparing chunkers', async () => { const keep = S.chunk.strategy; try { for (const st of Object.keys(CHUNKERS)) { S.chunk.strategy = st; await evaluate(); renderRuns(); } } finally { S.chunk.strategy = keep; renderCtls('chunk'); } }); break;
        case 'tCmpK': job('Comparing efSearch', async () => { const keepM = S.retr.method, keepI = S.retr.index, keepE = S.retr.efS; try { if (!needsDense()) S.retr.method = 'dense'; S.retr.index = 'HNSW'; for (const ef of [8, 16, 32, 64, 128]) { S.retr.efS = ef; await evaluate(`${describe()} · efSearch ${ef}`); renderRuns(); } S.retr.index = 'Flat'; await evaluate(`${describe()} (exact)`); renderRuns(); } finally { S.retr.method = keepM; S.retr.index = keepI; S.retr.efS = keepE; renderCtls('retr'); } }); break;
        case 'tClear': D.runs = []; renderRuns(); refresh(); break;
        case 'rpRunStop': JOB.stop = true; break;
        case 'exReset': localStorage.removeItem('rp-settings'); location.reload(); break;
      }
    });
    $('#chDoc') && document.addEventListener('change', e => { if (e.target.id === 'chDoc') chunkMap(+e.target.value); });
    document.addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.id === 'sQ') doSearch(e.target.value.trim()); if (e.key === 'Enter' && e.target.id === 'gQ') $('#gGo').click(); });
    const fin = $('#fIn'); const drop = $('#fDrop');
    const take = (files) => job('Reading files', async () => { let all = []; for (const f of files) { prog('Reading ' + f.name, 0); try { all = all.concat(await readFile(f)); } catch (err) { toast(`Could not read ${f.name}: ${err.message}`); } } const n = addDocs(all); toast(`Added ${n} document${n === 1 ? '' : 's'}.`); });
    fin.addEventListener('change', () => { if (fin.files.length) take([...fin.files]); fin.value = ''; });
    ['dragover', 'dragenter'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('on'); }));
    ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('on'); }));
    drop.addEventListener('drop', e => { if (e.dataTransfer.files.length) take([...e.dataTransfer.files]); });
  }
  function exportFile(kind) {
    if (kind === 'yaml') return download('playground.yaml', yaml(), 'text/yaml');
    if (kind === 'py') return download('rag_pipeline.py', python(), 'text/x-python');
    if (kind === 'corpus') return download('knowledge_base.json', JSON.stringify(D.docs.map(d => ({ title: d.title, text: d.text, sections: d.sections, src: d.src, url: d.url || null, rev: d.rev || null })), null, 1), 'application/json');
    if (kind === 'chunks') { const cs = chunks(); return download('chunks.jsonl', cs.chunks.map(c => JSON.stringify({ id: c.id, doc: D.docs[c.d].title, section: c.section, start: c.start, end: c.end, parent: c.parent >= 0 ? c.parent : null, text: c.text })).join('\n'), 'application/jsonl'); }
    if (kind === 'qs') return questions().then(qs => download('questions.jsonl', qs.map(q => JSON.stringify({ question: q.q, title: D.docs[q.d].title, start: q.start, end: q.end, answer_text: D.docs[q.d].text.slice(q.start, q.end), answers: q.answers || null })).join('\n'), 'application/jsonl'));
    if (kind === 'runs') { const keys = ['hit@1', 'hit@3', 'hit@5', 'hit@10', 'recall@5', 'precision@5', 'answer@5', 'mrr', 'ndcg', 'ms']; return download('runs.csv', ['run,setup,questions,source,chunks,' + keys.join(',')].concat(D.runs.map(r => [r.id, '"' + r.label.replace(/"/g, "'") + '"', r.n, r.src, r.nChunks].concat(keys.map(k => r.m[k] == null ? '' : (+r.m[k]).toFixed(4))).join(','))).join('\n'), 'text/csv'); }
  }

  // --------------------------------------------------------------- start
  const SIX = [0, 1, 2, 3, 4, 5];
  const RP = window.RP = { S, D, B, C, CTL, STAGES, METHODS, CHUNKERS, GENS, KS, $, $$, esc, fmt, pct, ms, bytes, kpi, tool, show, cur: () => CUR, job, prog, build, isBuilt, search, chunks, sparse, embed, vindex, evaluate, describe, needsDense, renderCtls, refresh, hl, questions, qSource, toast, view: null };
  let RPV_hist = () => '', RPV_curves = () => '', RPV_embedMap = () => '';
  RP.setCharts = (o) => { RPV_hist = o.hist; RPV_curves = o.curves; RPV_embedMap = o.embedMap; };

  function headH() { const h = $('#appHead'); if (!h) return; const f = () => document.documentElement.style.setProperty('--head-h', Math.round(h.getBoundingClientRect().height) + 'px'); new ResizeObserver(f).observe(h); f(); }
  async function start() {
    headH(); buildStages(); wire();
    try {
      await loadSquad();
      const SQ = D.squad.articles.map(a => a.t);
      ['Super Bowl 50', 'Nikola Tesla', 'Apollo program', 'Oxygen', 'Black Death', 'Amazon rainforest'].forEach((t, j) => { SIX[j] = Math.max(0, SQ.indexOf(t)); });
      SIX.forEach(i => D.docs.push(C.squadDoc(D.squad.articles[i], i)));
    } catch (e) { console.warn('SQuAD sample not loaded', e); }
    renderCorpus(); renderCtls('test');
    const h = location.hash.slice(1); show(STAGES.some(s => s.id === h) ? h : 'corpus');
    RP.ready = true; document.dispatchEvent(new Event('rp-ready'));
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start); else start();
})();
