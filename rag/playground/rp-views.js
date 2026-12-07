/*! (c) 2026 Satish Thuwal. All rights reserved. Not open source: copying, modifying or reusing this file without written permission is not allowed. See https://github.com/satish-blip/satish-blip.github.io/blob/main/LICENSE */
/* RAG playground: charts and the Workflow, Statistical and Dependency views. */
(function () {
  'use strict';
  const boot = () => {
    const RP = window.RP; const C = RP.C; const { $, $$, esc, fmt, pct, ms, kpi, tool, S, D, B } = RP;
    const pal = () => { const cs = getComputedStyle(document.documentElement); const g = (v) => cs.getPropertyValue(v).trim(); return [g('--c1') || '#0f766e', g('--c2') || '#ea580c', g('--c3') || '#7c3aed', g('--c4') || '#db2777', g('--c5') || '#0284c7', g('--c6') || '#65a30d', '#6366f1', '#84cc16', '#0ea5e9', '#f43f5e']; };

    // ------------------------------------------------------------ charts
    function hist(vals, label, bins) {
      if (!vals.length) return '';
      bins = bins || 24; const lo = Math.min(...vals), hi = Math.max(...vals); const w = (hi - lo) / bins || 1;
      const cnt = new Array(bins).fill(0); vals.forEach(v => { cnt[Math.min(bins - 1, Math.floor((v - lo) / w))]++; });
      const W = 520, H = 170, L = 38, Bm = 30, mx = Math.max(...cnt); const bw = (W - L - 6) / bins;
      const bars = cnt.map((c, i) => `<rect x="${L + i * bw + 1}" y="${H - Bm - (c / mx) * (H - Bm - 10)}" width="${Math.max(1, bw - 2)}" height="${(c / mx) * (H - Bm - 10)}" rx="2" fill="${pal()[0]}"><title>${fmt(lo + i * w, 0)}–${fmt(lo + (i + 1) * w, 0)}: ${c}</title></rect>`).join('');
      return `<svg class="rp-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)} histogram">${bars}<line x1="${L}" x2="${W - 4}" y1="${H - Bm}" y2="${H - Bm}" class="ax"/><text x="${L}" y="${H - 12}" class="tk">${fmt(lo, 0)}</text><text x="${W - 6}" y="${H - 12}" class="tk" text-anchor="end">${fmt(hi, 0)}</text><text x="${(W + L) / 2}" y="${H - 2}" class="lb" text-anchor="middle">${esc(label)}</text><text x="${L - 6}" y="16" class="tk" text-anchor="end">${mx}</text><text x="${L - 6}" y="${H - Bm}" class="tk" text-anchor="end">0</text></svg>`;
    }
    function curves(runs) {
      const R = runs.slice(-8); if (!R.length) return '';
      const W = 520, H = 230, L = 40, Bm = 30, T = 10, Rr = 10; const K = 20;
      const x = (k) => L + (k - 1) / (K - 1) * (W - L - Rr), y = (v) => T + (1 - v) * (H - T - Bm);
      const P = pal();
      let g = ''; [0, 0.25, 0.5, 0.75, 1].forEach(v => { g += `<line x1="${L}" x2="${W - Rr}" y1="${y(v)}" y2="${y(v)}" class="gr"/><text x="${L - 6}" y="${y(v) + 4}" class="tk" text-anchor="end">${v * 100}%</text>`; });
      [1, 5, 10, 15, 20].forEach(k => { g += `<text x="${x(k)}" y="${H - 14}" class="tk" text-anchor="middle">${k}</text>`; });
      const lines = R.map((r, j) => `<polyline fill="none" stroke="${P[j % P.length]}" stroke-width="2.2" points="${r.m.curve.map((v, i) => `${x(i + 1)},${y(v)}`).join(' ')}"><title>#${r.id} ${esc(r.label)}</title></polyline>`).join('');
      const leg = R.map((r, j) => `<span><i style="background:${P[j % P.length]}"></i>#${r.id} ${esc(r.label.length > 46 ? r.label.slice(0, 46) + '…' : r.label)}</span>`).join('');
      return `<svg class="rp-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="hit at k curves">${g}${lines}<text x="${(W + L) / 2}" y="${H - 1}" class="lb" text-anchor="middle">k (chunks returned)</text></svg><div class="rp-leg">${leg}</div>`;
    }
    function hbars(rows, o) { // rows [{label, v, tip}]
      o = o || {}; if (!rows.length) return ''; const mx = o.max || Math.max(...rows.map(r => Math.abs(r.v)), 1e-9);
      return `<div class="rp-hb">${rows.map(r => `<div class="rp-hb-r" title="${esc(r.tip || '')}"><span class="l">${esc(r.label)}</span><span class="b"><i style="width:${Math.max(0.5, 100 * Math.abs(r.v) / mx)}%;background:${r.c || pal()[0]}"></i></span><span class="v">${o.pct ? pct(r.v) : fmt(r.v, 3)}</span></div>`).join('')}</div>`;
    }
    function pca2(X, n, d, max) {
      const step = Math.max(1, Math.floor(n / (max || 1500))); const idx = []; for (let i = 0; i < n; i += step) idx.push(i);
      const mu = new Float64Array(d); idx.forEach(i => { for (let j = 0; j < d; j++) mu[j] += X[i * d + j]; }); mu.forEach((v, j) => { mu[j] = v / idx.length; });
      const comps = []; const R = C.rng(5);
      for (let c = 0; c < 2; c++) {
        let v = new Float64Array(d).map(() => R() - 0.5);
        for (let it = 0; it < 40; it++) {
          const nv = new Float64Array(d);
          idx.forEach(i => { let s = 0; for (let j = 0; j < d; j++) s += (X[i * d + j] - mu[j]) * v[j]; for (let j = 0; j < d; j++) nv[j] += s * (X[i * d + j] - mu[j]); });
          comps.forEach(u => { let s = 0; for (let j = 0; j < d; j++) s += nv[j] * u[j]; for (let j = 0; j < d; j++) nv[j] -= s * u[j]; });
          let nr = 0; nv.forEach(a => { nr += a * a; }); nr = Math.sqrt(nr) || 1; v = nv.map(a => a / nr);
        }
        comps.push(v);
      }
      return idx.map(i => { const p = comps.map(u => { let s = 0; for (let j = 0; j < d; j++) s += (X[i * d + j] - mu[j]) * u[j]; return s; }); return { i, x: p[0], y: p[1] }; });
    }
    function embedMap(hits) {
      const E = B.dense[RP.S.retr.model + '#' + B.csKey]; if (!E || !B.cs) return '';
      const n = E.X.length / E.d; const pts = E._pca || (E._pca = pca2(E.X, n, E.d)); const P = pal();
      const xs = pts.map(p => p.x), ys = pts.map(p => p.y); const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const W = 520, H = 300; const sx = (v) => 10 + (v - x0) / ((x1 - x0) || 1) * (W - 20), sy = (v) => 10 + (1 - (v - y0) / ((y1 - y0) || 1)) * (H - 20);
      const hit = new Set((hits || []).map(h => h.i));
      const dots = pts.map(p => { const c = B.cs.chunks[p.i]; return `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="${hit.has(p.i) ? 6 : 3}" fill="${P[c.d % P.length]}" fill-opacity="${hits && !hit.has(p.i) ? 0.25 : 0.75}"${hit.has(p.i) ? ' stroke="var(--ink)" stroke-width="2"' : ''}><title>${esc(c.title)} › ${esc(c.section)}\n${esc(c.text.slice(0, 120))}…</title></circle>`; }).join('');
      const docs = [...new Set(pts.map(p => B.cs.chunks[p.i].d))].slice(0, 10);
      return `<div class="rp-sub"><b>Embedding map</b> <span class="muted">· first two principal components of ${fmt(pts.length, 0)} chunk vectors, coloured by document${hits ? '; ringed dots are the hits' : ''}</span></div><svg class="rp-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Embedding map">${dots}</svg><div class="rp-leg">${docs.map(d => `<span><i style="background:${P[d % P.length]}"></i>${esc(D.docs[d] ? D.docs[d].title : '')}</span>`).join('')}</div>`;
    }
    RP.setCharts({ hist, curves, embedMap: () => embedMap() });

    // ------------------------------------------------------- view switch
    let VIEW = 'tabs';
    const HASH = { flow: 'workflow', stat: 'statistical', dep: 'dependency' };
    function setView(v) {
      VIEW = v; RP.view = v === 'tabs' ? null : v;
      document.body.classList.toggle('wf-on', v === 'flow'); document.body.classList.toggle('stv-on', v === 'stat'); document.body.classList.toggle('dep-on', v === 'dep');
      $$('.viewseg [data-view]').forEach(b => b.classList.toggle('on', b.dataset.view === v));
      if (v === 'tabs') { history.replaceState(null, '', '#' + RP.cur()); RP.show(RP.cur()); return; }
      history.replaceState(null, '', '#' + HASH[v]);
      $('#stPill').innerHTML = `<b>${({ flow: 'Workflow', stat: 'Statistical', dep: 'Dependency' })[v]} view</b>`;
      render(); window.scrollTo({ top: 0 });
    }
    function render() { if (VIEW === 'flow') flow(); else if (VIEW === 'stat') stat(); else if (VIEW === 'dep') dep(); }
    window.RPV = { set: setView, cur: () => VIEW, refresh: () => { if (VIEW !== 'tabs' && !document.body.classList.contains('rp-busy')) render(); else if (VIEW === 'flow') flowNodes(); } };
    document.addEventListener('click', e => {
      const b = e.target.closest('.viewseg [data-view]'); if (b) { setView(b.dataset.view); return; }
      const g = e.target.closest('[data-view-go]'); if (g) { setView(g.dataset.viewGo); return; }
      const tb = e.target.closest('[data-tabs-go]'); if (tb) { RP.show(tb.dataset.tabsGo); setView('tabs'); }
    });

    // --------------------------------------------------------- workflow
    let SEL = 'chunk';
    function nodes() {
      const r = S.retr; const m = r.method; const built = RP.isBuilt(); const cs = B.cs;
      const N = [];
      N.push({ id: 'corpus', t: 'Documents', s: D.docs.length ? `${D.docs.length} docs · ${fmt(D.docs.reduce((a, d) => a + d.words, 0), 0)} words` : 'empty', c: 0, x: 0, y: 0, ok: D.docs.length > 0 });
      N.push({ id: 'chunk', t: 'Chunker', s: `${RP.CHUNKERS[S.chunk.strategy]} · ${S.chunk.strategy === 'sentence' ? S.chunk.sentN + ' sent.' : S.chunk.size + '/' + S.chunk.overlap}${cs && built ? ` · ${cs.chunks.length} chunks` : ''}`, c: 1, x: 1, y: 0, ok: !!cs });
      if (m === 'hybrid') {
        N.push({ id: 'sparse', t: RP.METHODS[r.hybSparse], s: r.hybSparse === 'bm25' ? `k1 ${r.k1} · b ${r.b}` : 'cosine', c: 2, x: 2, y: -0.6, ok: built, grp: 'retr' });
        N.push({ id: 'embed', t: 'Embed', s: C.DENSE[r.model].label, c: 2, x: 2, y: 0.6, ok: built, grp: 'retr' });
        N.push({ id: 'vix', t: `${r.index} index`, s: r.index === 'HNSW' ? `M ${r.M} · ef ${r.efS}` : r.index === 'IVF' ? `nlist ${r.nlist} · nprobe ${r.nprobe}` : r.index === 'PQ' ? `m ${r.pqM}` : 'exact', c: 3, x: 3, y: 0.6, ok: built, grp: 'retr' });
        N.push({ id: 'fuse', t: 'Fusion', s: r.fusion === 'rrf' ? `RRF k=${r.rrfK} · ${r.cand} cand.` : `α ${r.alpha} · ${r.cand} cand.`, c: 3, x: 4, y: 0, ok: built, grp: 'retr' });
      } else if (m === 'dense') {
        N.push({ id: 'embed', t: 'Embed', s: C.DENSE[r.model].label, c: 2, x: 2, y: 0, ok: built, grp: 'retr' });
        N.push({ id: 'vix', t: `${r.index} index`, s: r.index === 'HNSW' ? `M ${r.M} · efSearch ${r.efS}` : r.index === 'IVF' ? `nlist ${r.nlist} · nprobe ${r.nprobe}` : r.index === 'PQ' ? `m ${r.pqM}` : 'exact search', c: 3, x: 3, y: 0, ok: built, grp: 'retr' });
      } else {
        N.push({ id: 'sparse', t: RP.METHODS[m], s: m === 'bm25' ? `k1 ${r.k1} · b ${r.b}` : `${r.ngram > 1 ? 'uni+bigrams' : 'words'} · cosine`, c: 2, x: 2, y: 0, ok: built, grp: 'retr' });
        N.push({ id: 'inv', t: 'Inverted index', s: B.sparse[m] && built ? `${fmt(B.sparse[m].ix.vocab.size, 0)} terms` : 'term → chunks', c: 3, x: 3, y: 0, ok: built, grp: 'retr' });
      }
      const xk = m === 'hybrid' ? 5 : 4;
      N.push({ id: 'topk', t: 'Top-k', s: `k = ${r.topk}${S.chunk.strategy === 'parent' ? ' · parents' : ''}`, c: 4, x: xk, y: 0, ok: built, grp: 'retr' });
      N.push({ id: 'gen', t: 'Generator', s: RP.GENS[S.gen.model].label.split(' (')[0], c: 5, x: xk + 1, y: -0.6, ok: !!D.lastGen });
      N.push({ id: 'test', t: 'Retrieval test', s: D.runs.length ? `hit@5 ${pct(D.runs[D.runs.length - 1].m['hit@5'])} · MRR ${fmt(D.runs[D.runs.length - 1].m.mrr, 2)}` : `${S.test.n} questions`, c: 5, x: xk + 1, y: 0.6, ok: D.runs.length > 0 });
      const E = [];
      const id = (x) => N.find(n => n.id === x);
      const link = (a, b) => { if (id(a) && id(b)) E.push([a, b]); };
      link('corpus', 'chunk');
      if (m === 'hybrid') { link('chunk', 'sparse'); link('chunk', 'embed'); link('embed', 'vix'); link('sparse', 'fuse'); link('vix', 'fuse'); link('fuse', 'topk'); }
      else if (m === 'dense') { link('chunk', 'embed'); link('embed', 'vix'); link('vix', 'topk'); }
      else { link('chunk', 'sparse'); link('sparse', 'inv'); link('inv', 'topk'); }
      link('topk', 'gen'); link('topk', 'test');
      return { N, E };
    }
    const NW = 172, NH = 84, GX = 204, GY = 110;
    function flow() {
      const wf = $('#wf');
      if (!wf.dataset.init) {
        wf.dataset.init = 1;
        wf.innerHTML = `<div class="wf-bar row rp-wfbar"><b class="rp-wft">Workflow</b><span class="grow muted">The whole pipeline as connected steps. Click a step to set it up on the right; wires show how data flows. Green steps are built for the current settings.</span><button type="button" class="btn" id="wfBuild">Build index</button><button type="button" class="btn primary" id="wfRun">▶ Run workflow</button></div><div class="rp-wfgrid"><div class="rp-canvas" id="wfCanvas"></div><aside class="rp-props" id="wfProps"></aside></div>`;
        wf.addEventListener('click', e => {
          const n = e.target.closest('.rp-node'); if (n) { SEL = n.dataset.id; flowNodes(); props(); return; }
          if (e.target.id === 'wfBuild') RP.job('Building', async () => { await RP.build(); });
          if (e.target.id === 'wfRun') RP.job('Running the workflow', async () => { await RP.build(); await RP.evaluate(); });
        });
      }
      flowNodes(); props();
    }
    function flowNodes() {
      const cv = $('#wfCanvas'); if (!cv) return;
      const { N, E } = nodes(); const P = pal();
      const ys = N.map(n => n.y); const y0 = Math.min(...ys);
      const pos = (n) => ({ x: 24 + n.x * GX, y: 40 + (n.y - y0) * GY });
      const W = 24 + Math.max(...N.map(n => n.x)) * GX + NW + 30, H = 40 + (Math.max(...ys) - y0) * GY + NH + 40;
      const wires = E.map(([a, b]) => { const A = pos(N.find(n => n.id === a)), Bp = pos(N.find(n => n.id === b)); const x1 = A.x + NW, y1 = A.y + NH / 2, x2 = Bp.x, y2 = Bp.y + NH / 2; const mx = (x1 + x2) / 2; return `<path class="rp-wire" d="M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}"/><circle cx="${x1}" cy="${y1}" r="4" class="rp-port"/><circle cx="${x2}" cy="${y2}" r="4" class="rp-port"/>`; }).join('');
      const sel = (n) => SEL === n.id || (n.grp && SEL === n.grp && false);
      const sc = Math.min(1, (cv.clientWidth - 8) / W) || 1;
      cv.innerHTML = `<div class="rp-cv-in" style="width:${W}px;height:${H}px;transform:scale(${sc.toFixed(3)});transform-origin:0 0"><svg width="${W}" height="${H}" class="rp-wires">${wires}</svg>${N.map(n => { const p = pos(n); return `<button type="button" class="rp-node${sel(n) ? ' sel' : ''}${n.ok ? ' ok' : ''}" data-id="${n.id}" style="left:${p.x}px;top:${p.y}px;width:${NW}px;height:${NH}px;--tc:${P[n.c % P.length]}"><span class="t">${esc(n.t)}</span><span class="s">${esc(n.s)}</span><span class="st">${n.ok ? '● ready' : '○ not run'}</span></button>`; }).join('')}</div>`;
    }
    function props() {
      const pp = $('#wfProps'); if (!pp) return; const id = SEL; let h = '';
      const T = { corpus: 'Documents', chunk: 'Chunker', sparse: 'Sparse retriever', inv: 'Inverted index', embed: 'Embedding model', vix: 'Vector index', fuse: 'Fusion', topk: 'Top-k', gen: 'Generator', test: 'Retrieval test' };
      h += `<h3>${T[id] || id}</h3>`;
      if (id === 'corpus') {
        h += `<p class="hint">${D.docs.length} documents. Sample Wikipedia (as of 1 November 2021) here, or open the Knowledge base step for SQuAD articles and your own files.</p><div class="rp-ctls" data-g="corpusWiki">${RP.CTL.corpusWiki()}</div><div class="row rp-btns"><button type="button" class="btn sm primary" onclick="document.getElementById('wkGo').click()">Sample random articles</button><button type="button" class="btn sm" data-tabs-go="corpus">Open the step</button></div>`;
      } else if (id === 'chunk') h += `<div class="rp-ctls" data-g="chunk">${RP.CTL.chunk()}</div><div class="row rp-btns"><button type="button" class="btn sm" data-tabs-go="chunk">See the chunk map</button></div>`;
      else if (['sparse', 'inv', 'embed', 'vix', 'fuse', 'topk'].includes(id)) h += `<div class="rp-ctls" data-g="retr">${RP.CTL.retr()}</div>`;
      else if (id === 'gen') h += `<div class="rp-ctls" data-g="gen">${RP.CTL.gen()}</div><div class="row rp-btns"><button type="button" class="btn sm" data-tabs-go="gen">Ask a question</button></div>`;
      else if (id === 'test') h += `<div class="rp-ctls" data-g="test">${RP.CTL.test()}</div>${D.runs.length ? hbars(['hit@1', 'hit@3', 'hit@5', 'hit@10'].map(k => ({ label: k, v: D.runs[D.runs.length - 1].m[k] })), { pct: 1, max: 1 }) : ''}<div class="row rp-btns"><button type="button" class="btn sm" data-tabs-go="test">All runs</button></div>`;
      pp.innerHTML = h;
    }

    // ------------------------------------------------------- statistical
    function stat() {
      const el = $('#stv'); const docs = D.docs; let h = `<div class="rp-vh"><div><b>Statistical view</b> <span class="muted">Every number behind the pipeline on one page: corpus, chunks, index and retrieval quality.</span></div><button type="button" class="btn sm" data-view="tabs">Back to tabs</button></div>`;
      if (!docs.length) { el.innerHTML = h + '<p class="hint">Add documents first.</p>'; return; }
      const cs = RP.chunks(); const st = C.chunkStats(cs); const words = docs.map(d => d.words);
      h += `<div class="stv-sec rp-sec2"><h2>Corpus</h2><div class="kpis rp-kpis">${kpi('Documents', fmt(docs.length, 0), '')}${kpi('Words', fmt(words.reduce((a, b) => a + b, 0), 0), `mean ${fmt(words.reduce((a, b) => a + b, 0) / docs.length, 0)} per doc`)}${kpi('Longest', fmt(Math.max(...words), 0), esc(docs[words.indexOf(Math.max(...words))].title))}${kpi('Sections', fmt(docs.reduce((a, d) => a + d.sections.length, 0), 0), '')}</div>
        <div class="pg2">${tool('Words per document', '', hist(words, 'Words per document', 16))}${tool('Biggest documents', '', hbars(docs.map(d => ({ label: d.title, v: d.words })).sort((a, b) => b.v - a.v).slice(0, 10)))}</div></div>`;
      h += `<div class="stv-sec rp-sec2"><h2>Chunks · ${esc(RP.CHUNKERS[S.chunk.strategy])}</h2><div class="kpis rp-kpis">${kpi('Chunks', fmt(st.chunks, 0), cs.parents.length ? cs.parents.length + ' parents' : '')}${kpi('Mean words', fmt(st.mean, 1), `median ${st.median}`)}${kpi('Range', `${st.min}–${st.max}`, 'words')}${kpi('Duplication', fmt(cs.chunks.reduce((a, c) => a + c.n, 0) / Math.max(1, words.reduce((a, b) => a + b, 0)), 2) + '×', 'indexed words / corpus words')}</div>
        <div class="pg2">${tool('Words per chunk', '', hist(st.words, 'Words per chunk'))}${tool('Chunks per document', '', hbars(docs.map((d, i) => ({ label: d.title, v: cs.chunks.filter(c => c.d === i).length })).sort((a, b) => b.v - a.v).slice(0, 10)))}</div></div>`;
      // index
      const r = S.retr; const sk = r.method === 'hybrid' ? r.hybSparse : (r.method === 'dense' ? null : r.method);
      let ih = '';
      if (sk) {
        const sp = RP.sparse(sk); const dfs = sp.df.slice(); const N = sp.N;
        const top = [...sp.vocab.keys()].map((t, i) => ({ t, df: dfs[i] })).sort((a, b) => b.df - a.df).slice(0, 10);
        ih += `<div class="kpis rp-kpis">${kpi('Vocabulary', fmt(sp.vocab.size, 0), 'distinct terms')}${kpi('Avg chunk length', fmt(sp.avgdl, 1), 'terms after stop words')}${kpi('Postings', fmt(sp.post.reduce((a, p) => a + p.length / 2, 0), 0), RP.bytes(sp.bytes()))}${kpi('Singletons', pct(dfs.filter(x => x === 1).length / dfs.length), 'terms in one chunk only')}</div>`;
        ih += `<div class="pg2">${tool('Most common terms (document frequency)', 'Common terms get a low IDF: they barely help ranking.', hbars(top.map(x => ({ label: x.t, v: x.df / N, tip: `in ${x.df} of ${N} chunks · idf ${fmt(sp.idf[sp.vocab.get(x.t)], 2)}` })), { pct: 1, max: 1 }))}${tool(`${RP.METHODS[sk]} scoring`, '', sk === 'bm25' ? `<p class="rp-f">score(q, c) = Σ<sub>t∈q</sub> idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|c|/avgdl))</p><p class="rp-f">idf(t) = ln(1 + (N − df + 0.5)/(df + 0.5))</p><p class="hint">k1 = ${r.k1} caps how much repeating a word helps; b = ${r.b} penalises long chunks. N = ${N}, avgdl = ${fmt(sp.avgdl, 1)}.</p>` : `<p class="rp-f">w(t, c) = (1 + ln tf) · idf(t),  idf(t) = ln((1 + N)/(1 + df)) + 1</p><p class="rp-f">score(q, c) = cos(w(q), w(c))</p><p class="hint">Same formula as scikit-learn's TfidfVectorizer(sublinear_tf=${r.sublinear ? 'True' : 'False'}).</p>`)}</div>`;
      }
      if (RP.needsDense() && B.vix && RP.isBuilt()) {
        const ix = B.vix; const E = B.dense[r.model + '#' + B.csKey];
        let extra = '';
        if (ix.type === 'HNSWFlat') { const lv = Array.from(ix.levels); const maxL = Math.max(...lv); const cnt = Array.from({ length: maxL + 1 }, (_, l) => lv.filter(x => x >= l).length); const deg0 = ix.links.reduce((a, L) => a + L[0].length, 0) / ix.n; extra = tool('HNSW layers', `Nodes per layer (a node on layer L is also on every layer below). Mean links per node on layer 0: ${fmt(deg0, 1)} (M = ${ix.M}).`, hbars(cnt.map((c, l) => ({ label: 'layer ' + l, v: c })).reverse())); }
        ih += `<div class="kpis rp-kpis">${kpi('Vectors', `${fmt(ix.n, 0)} × ${E.d}`, C.DENSE[r.model].label)}${kpi('Embedding time', ms(E.ms), fmt(E.ms / ix.n, 1) + ' ms per chunk')}${kpi(r.index + ' memory', RP.bytes(ix.bytes()), `vs ${RP.bytes(ix.n * E.d * 4)} raw`)}${kpi('Build time', ms(ix.buildMs), '')}</div><div class="pg2">${tool('Embedding map', '', embedMap(D.last && D.last.hits))}${extra || tool('Index', '', '<p class="hint">Flat search compares the query with every vector: exact but linear in the number of chunks.</p>')}</div>`;
      } else if (RP.needsDense()) ih += `<p class="hint">Build the dense index to see its statistics. <button type="button" class="btn sm" data-tabs-go="index">Open the step</button></p>`;
      h += `<div class="stv-sec rp-sec2"><h2>Index · ${esc(RP.describe())}</h2>${ih}</div>`;
      // retrieval
      if (D.runs.length) {
        const last = D.runs[D.runs.length - 1]; const m = last.m; const ks = RP.KS;
        const ranks = last.per.map(p => p.rank || 21);
        h += `<div class="stv-sec rp-sec2"><h2>Retrieval quality · run #${last.id}</h2><div class="pg2">${tool('Metrics at k', esc(last.label), `<table class="rp-tbl"><thead><tr><th>k</th><th class="r">hit@k</th><th class="r">recall@k</th><th class="r">precision@k</th>${m['answer@1'] != null ? '<th class="r">answer@k</th>' : ''}</tr></thead><tbody>${ks.map(k => `<tr><td>${k}</td><td class="r">${pct(m['hit@' + k])}</td><td class="r">${pct(m['recall@' + k])}</td><td class="r">${pct(m['precision@' + k])}</td>${m['answer@1'] != null ? `<td class="r">${pct(m['answer@' + k])}</td>` : ''}</tr>`).join('')}</tbody></table><p class="hint">MRR ${fmt(m.mrr, 3)} · nDCG@10 ${fmt(m.ndcg, 3)} · ${fmt(m.ms, 1)} ms per query · ${last.n} ${esc(last.src)} questions.</p>`)}${tool('Rank of the first relevant chunk', '21 = not in the top 20.', hist(ranks, 'Rank', 21))}</div>${tool('All runs', '', `<div class="pg2"><div>${curves(D.runs)}</div><div>${hbars(D.runs.slice(-10).map(r => ({ label: '#' + r.id + ' ' + r.label, v: r.m['hit@5'] })), { pct: 1, max: 1 })}<p class="hint">hit@5 per run.</p></div></div>`)}</div>`;
      } else h += `<div class="stv-sec rp-sec2"><h2>Retrieval quality</h2><p class="hint">No test runs yet. <button type="button" class="btn sm" data-tabs-go="test">Run a retrieval test</button></p></div>`;
      el.innerHTML = h;
    }

    // -------------------------------------------------------- dependency
    let DEPQ = '';
    function dep() {
      const el = $('#dep'); const L = D.last;
      let h = `<div class="rp-vh"><div><b>Dependency view</b> <span class="muted">How one question travels through the pipeline: which words and vectors decide the ranking, how the retrievers' lists merge, and how far the top-k moves when you drop one word of the question.</span></div><button type="button" class="btn sm" data-view="tabs">Back to tabs</button></div>`;
      h += `<div class="tool"><div class="row rp-q"><input type="search" id="dQ" class="txt" placeholder="Type a question to trace" value="${esc(L ? L.q : DEPQ)}"><button type="button" class="btn primary" id="dGo">Trace</button><button type="button" class="btn" id="dSample">Test question</button></div><p class="hint">Retriever: ${esc(RP.describe())} · top-${S.retr.topk}. Change it in the Workflow view or step 3.</p></div>`;
      if (!L) { el.innerHTML = h + `<div class="tool rp-empty"><h3>Trace a question first</h3><p>Type a question above, or press “Test question”. This view then follows it through every step.</p></div>`; wireDep(); return; }
      // 1. pipeline strip
      const sp = (L.method === 'bm25' || L.method === 'tfidf') ? RP.sparse(L.method) : L.method === 'hybrid' ? RP.sparse(S.retr.hybSparse) : null;
      const allTok = C.tokenize(L.q, { stop: false, stem: false }); const kept = sp ? C.tokenize(L.q, sp.tokOpt) : allTok;
      const strip = [['Question', `${allTok.length} words`], [sp ? 'Terms' : 'Embedding', sp ? `${new Set(kept).size} kept · ${allTok.length - kept.length} stop words dropped` : `${C.DENSE[S.retr.model].d}-d vector`]];
      if (L.method === 'hybrid') strip.push(['Candidates', `${L.lists.sparse.length} sparse + ${L.lists.dense.length} dense`], ['Fusion', S.retr.fusion === 'rrf' ? 'reciprocal rank' : 'weighted scores']);
      else strip.push(['Scored', `${fmt(L.visited != null ? L.visited : L.n, 0)} of ${fmt(L.n, 0)} chunks`]);
      if (B.cs.parents.length) strip.push(['Parents', 'children → parent windows']);
      strip.push(['Top-k', `${L.hits.length} passages · ${fmt(L.hits.reduce((a, x) => a + x.unit.n, 0), 0)} words`], ['Reader', RP.GENS[S.gen.model].label.split(' (')[0]]);
      h += `<div class="rp-strip">${strip.map(([a, b], i) => `<div class="rp-st"><span class="n">${i + 1}</span><b>${a}</b><span>${esc(b)}</span></div>`).join('<span class="rp-arr">→</span>')}</div>`;
      // 2. query terms
      if (sp) {
        const qt = [...sp.qterms(L.q).entries()]; const inv = [...sp.vocab.keys()];
        h += tool('Question terms and their weight', 'Rare words (high IDF) decide a sparse ranking; words that are not in any chunk are ignored.', `<div class="rp-terms">${allTok.map(w => { const t = sp.tokOpt.stem ? C.stemS(w) : w; const id = sp.vocab.get(t); const stop = sp.tokOpt.stop && C.STOP.has(w); return `<span class="rp-term${stop ? ' stop' : id === undefined ? ' oov' : ''}" title="${stop ? 'stop word: dropped' : id === undefined ? 'not in any chunk' : `idf ${fmt(sp.idf[id], 2)} · in ${sp.df[id]} chunks`}">${esc(w)}${!stop && id !== undefined ? `<i>${fmt(sp.idf[id], 1)}</i>` : ''}</span>`; }).join('')}</div>` + (qt.length ? hbars(qt.map(([id]) => ({ label: inv[id], v: sp.idf[id] })).sort((a, b) => b.v - a.v), {}) : ''));
      }
      // 3. rank flow / hits
      if (L.method === 'hybrid') h += tool('How the two lists merge', `Left: the ${RP.METHODS[S.retr.hybSparse]} ranking. Middle: the dense ranking. Right: the fused top-k. Lines join the same chunk.`, rankFlow(L));
      // 4. contributions
      if (sp) {
        const qt = [...sp.qterms(L.q).keys()]; const inv = [...sp.vocab.keys()];
        const mat = L.hits.map(x => { const ex = sp.explain(L.q, x.i); const m = new Map(ex.map(e => [e.id, e.c])); return qt.map(id => m.get(id) || 0); });
        const mx = Math.max(1e-9, ...mat.flat());
        h += tool('Why each chunk ranks where it does', `${RP.METHODS[sp.kind]} contribution of every question term to each returned chunk${L.method === 'hybrid' ? ' (sparse half)' : ''}. Darker = more score.${B.cs.parents.length ? ' Scores belong to the matched child chunk.' : ''}`, `<div class="tblwrap"><table class="rp-heat"><thead><tr><th>#</th><th>Chunk</th>${qt.map(id => `<th>${esc(inv[id])}</th>`).join('')}<th class="r">total</th></tr></thead><tbody>${L.hits.map((x, i) => `<tr><td>${x.rank}</td><td class="rp-heat-t">${esc(x.unit.title)} <span class="muted">› ${esc(x.unit.section || '')}</span></td>${mat[i].map(v => `<td style="background:color-mix(in srgb,var(--c1) ${Math.round(85 * v / mx)}%,transparent)">${v ? fmt(v, 2) : ''}</td>`).join('')}<td class="r"><b>${fmt(mat[i].reduce((a, b) => a + b, 0), 2)}</b></td></tr>`).join('')}</tbody></table></div>`);
      }
      if (RP.needsDense(L.method) && B.vix) h += tool('Where the question lands among the chunk vectors', 'Dense retrieval returns the chunks whose vectors are closest to the question vector (cosine similarity).', `<div class="pg2"><div>${embedMap(L.hits)}</div><div>${hbars(L.hits.map(x => ({ label: `#${x.rank} ${x.unit.title}`, v: x.parts && x.parts.dense ? x.parts.dense.score : x.score })), { max: 1 })}<p class="hint">Cosine similarity of each hit${L.method === 'hybrid' ? ' (dense half; 0 = not in the dense candidates)' : ''}.</p></div></div>`);
      // 5. sensitivity
      h += tool('Sensitivity: drop one word of the question', 'Each bar re-runs the search without one word. Overlap = share of the original top-k still returned; a short bar means the ranking depends on that word.', `<div id="dSens"><button type="button" class="btn sm primary" id="dSensGo">Run the sensitivity check</button></div>`);
      // 6. context
      const words = L.hits.reduce((a, x) => a + x.unit.n, 0);
      h += tool('What the reader gets', `${L.hits.length} passages, ${fmt(words, 0)} words (≈ ${fmt(words * 1.33, 0)} tokens). Flan-T5 reads 512 tokens and Qwen2.5 about 2,000 here, so later passages may be cut.`, L.hits.map(x => `<div class="rp-hit"><div class="rp-hit-h"><span class="rp-rank">${x.rank}</span><b>${esc(x.unit.title)}</b><span class="muted">› ${esc(x.unit.section || '')} · ${x.unit.n} words</span><span class="rp-sc">${fmt(x.score, 4)}</span></div><p>${RP.hl(x.unit.text.slice(0, 420), L.q)}${x.unit.text.length > 420 ? '…' : ''}</p></div>`).join(''));
      el.innerHTML = h; wireDep();
    }
    function rankFlow(L) {
      const k = L.hits.length; const show = Math.max(k, 8);
      const cols = [L.lists.sparse.slice(0, show), L.lists.dense.slice(0, show), L.hits];
      const W = 780, rowH = 30, H = 34 + show * rowH, cw = 236, xs = [4, 272, 540];
      const P = pal(); const fused = new Set(L.hits.map(h => h.i));
      const title = (i) => { const c = B.cs.chunks[i]; const t = c.title + ' › ' + (c.section || ''); return t.length > 27 ? t.slice(0, 26) + '…' : t; };
      let s = ['Sparse', 'Dense', 'Fused top-k'].map((t, j) => `<text x="${xs[j]}" y="16" class="lb">${t}</text>`).join('');
      const ypos = cols.map(col => new Map(col.map((h, r) => [h.i, 30 + r * rowH])));
      [0, 1].forEach(j => cols[j].forEach((h) => { const y2 = ypos[2].get(h.i); if (y2 == null) return; const y1 = ypos[j].get(h.i); s += `<path d="M${xs[j] + cw},${y1 + 11} C${(xs[j] + cw + xs[2]) / 2},${y1 + 11} ${(xs[j] + cw + xs[2]) / 2},${y2 + 11} ${xs[2]},${y2 + 11}" fill="none" stroke="${P[j]}" stroke-opacity=".55" stroke-width="2"/>`; }));
      cols.forEach((col, j) => col.forEach((h, r) => { const y = 30 + r * rowH; const on = fused.has(h.i); s += `<rect x="${xs[j]}" y="${y}" width="${cw}" height="22" rx="6" class="rp-fb${on ? ' on' : ''}"/><text x="${xs[j] + 8}" y="${y + 15}" class="tx">${r + 1}. ${esc(title(h.i))}</text>`; }));
      return `<svg class="rp-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Rank flow">${s}</svg>`;
    }
    function wireDep() {
      const go = async (q, gold) => { if (!q) return; DEPQ = q; await RP.job('Tracing', async () => { await RP.build(); const r = await RP.search(q, +S.retr.topk); r.gold = gold || null; D.last = r; }); };
      $('#dGo') && ($('#dGo').onclick = () => go($('#dQ').value.trim()));
      $('#dQ') && ($('#dQ').onkeydown = (e) => { if (e.key === 'Enter') go(e.target.value.trim()); });
      $('#dSample') && ($('#dSample').onclick = async () => { const qs = await RP.questions(); if (!qs.length) return; const q = qs[Math.floor(Math.random() * qs.length)]; go(q.q, q); });
      $('#dSensGo') && ($('#dSensGo').onclick = () => sens());
    }
    async function sens() {
      const L = D.last; if (!L) return; const words = [...new Set(C.tokenize(L.q, { stop: false, stem: false }))].slice(0, 16);
      const base = L.hits.map(h => h.unit.id + ':' + (h.chunk.parent >= 0 ? 'p' : 'c')); const rows = [];
      await RP.job('Sensitivity check', async () => {
        for (let i = 0; i < words.length; i++) {
          RP.prog(`Dropping “${words[i]}” (${i + 1} of ${words.length})`, i / words.length);
          const q2 = L.q.replace(new RegExp(`\\b${words[i].replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'gi'), ' ').replace(/\s+/g, ' ').trim();
          const r = await RP.search(q2 || '-', L.hits.length); const got = r.hits.map(h => h.unit.id + ':' + (h.chunk.parent >= 0 ? 'p' : 'c'));
          const ov = got.filter(x => base.includes(x)).length / Math.max(1, base.length);
          rows.push({ label: words[i], v: ov, tip: got[0] === base[0] ? 'same top-1' : 'top-1 changes to ' + (r.hits[0] ? r.hits[0].unit.title : '—'), top1: got[0] === base[0] });
        }
      });
      D.last = L;
      const el = $('#dSens'); if (!el) return;
      rows.sort((a, b) => a.v - b.v);
      el.innerHTML = hbars(rows.map(r => Object.assign(r, { label: r.label + (r.top1 ? '' : ' ✱'), c: r.v < 0.5 ? '#ea580c' : undefined })), { pct: 1, max: 1 }) + '<p class="hint">✱ = the top passage changes without this word. Orange = less than half of the top-k survives.</p>';
    }

    addEventListener('resize', () => { if (VIEW === 'flow') flowNodes(); });
    // start in the view named by the hash (for example #dependency)
    const h0 = location.hash.slice(1); const inv = { workflow: 'flow', statistical: 'stat', dependency: 'dep' };
    if (inv[h0]) setView(inv[h0]);
  };
  if (window.RP && window.RP.ready) boot(); else document.addEventListener('rp-ready', boot, { once: true });
})();
