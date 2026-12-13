/*! (c) 2026 Satish Thuwal. All rights reserved. Not open source: copying, modifying or reusing this file without written permission is not allowed. See https://github.com/satish-blip/satish-blip.github.io/blob/main/LICENSE */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const MEAN = 1e6;
  const PAR = {
    exp: { name: "Exponential", xi: 0, col: "#db2777" },
    logn: { name: "Lognormal", xi: 0, col: "#1d4ed8", s: 1, mu: Math.log(MEAN) - 0.5 },
    par: { name: "Pareto", xm: 250000, alpha: MEAN / (MEAN - 250000), col: "#ea580c" }
  };
  PAR.par.xi = 1 / PAR.par.alpha;

  /* ---------- formatting ---------- */
  const fmt = (v, d = 0) => (isFinite(v) ? v.toLocaleString("en-GB", { maximumFractionDigits: d, minimumFractionDigits: d }) : "∞");
  const fm = (v) => {
    if (!isFinite(v)) return "∞";
    const a = Math.abs(v);
    if (a >= 1e9) return (v / 1e9).toFixed(2) + "bn";
    if (a >= 1e6) return (v / 1e6).toFixed(2) + "m";
    if (a >= 1e4) return (v / 1e3).toFixed(1) + "k";
    return fmt(v, 0);
  };
  const stat = (label, val, sub) => `<div class="xl-stat"><span>${label}</span><b>${val}</b>${sub ? `<small>${sub}</small>` : ""}</div>`;

  /* ---------- maths ---------- */
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function erf(x) {
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  const Phi = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
  const trueSurv = {
    exp: (x) => (x <= 0 ? 1 : Math.exp(-x / MEAN)),
    logn: (x) => (x <= 0 ? 1 : 1 - Phi((Math.log(x) - PAR.logn.mu) / PAR.logn.s)),
    par: (x) => (x <= PAR.par.xm ? 1 : Math.pow(PAR.par.xm / x, PAR.par.alpha))
  };
  function simulate(n, seed) {
    const r = rng(seed), out = { exp: [], logn: [], par: [] };
    for (let i = 0; i < n; i++) {
      out.exp.push(-MEAN * Math.log(1 - r()));
      const u1 = 1 - r(), u2 = r();
      const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
      out.logn.push(Math.exp(PAR.logn.mu + PAR.logn.s * z));
      out.par.push(PAR.par.xm * Math.pow(1 - r(), -1 / PAR.par.alpha));
    }
    for (const k in out) out[k] = Float64Array.from(out[k]).sort();
    return out;
  }
  function quantile(sorted, p) { // numpy default (linear)
    const h = (sorted.length - 1) * p, lo = Math.floor(h), hi = Math.min(lo + 1, sorted.length - 1);
    return sorted[lo] + (h - lo) * (sorted[hi] - sorted[lo]);
  }
  function mef(sorted) {
    const n = sorted.length, th = [], e = [];
    const suf = new Float64Array(n + 1);
    for (let i = n - 1; i >= 0; i--) suf[i] = suf[i + 1] + sorted[i];
    for (let i = 0; i < n - 10; i++) {
      const m = n - i - 1;
      if (m < 1) break;
      th.push(sorted[i]); e.push(suf[i + 1] / m - sorted[i]);
    }
    return { th, e };
  }
  /* GPD */
  function gpdSurv(y, xi, s) {
    if (y <= 0) return 1;
    if (Math.abs(xi) < 1e-9) return Math.exp(-y / s);
    const b = 1 + (xi * y) / s;
    return b <= 0 ? 0 : Math.pow(b, -1 / xi);
  }
  function gpdPdf(y, xi, s) {
    if (y < 0) return 0;
    if (Math.abs(xi) < 1e-9) return Math.exp(-y / s) / s;
    const b = 1 + (xi * y) / s;
    return b <= 0 ? 0 : Math.pow(b, -1 / xi - 1) / s;
  }
  function gpdQ(p, xi, s) {
    if (Math.abs(xi) < 1e-9) return -s * Math.log(1 - p);
    return (s / xi) * (Math.pow(1 - p, -xi) - 1);
  }
  // integral of GPD survival from a to b (a,b >= 0)
  function gpdInt(a, b, xi, s) {
    if (b <= a) return 0;
    if (Math.abs(xi) < 1e-9) return s * (Math.exp(-a / s) - Math.exp(-b / s));
    if (Math.abs(xi - 1) < 1e-9) return s * (Math.log(1 + b / s) - Math.log(1 + a / s));
    const g = (t) => { const v = 1 + (xi * t) / s; return v <= 0 ? 0 : Math.pow(v, 1 - 1 / xi); };
    return (s / (1 - xi)) * (g(a) - g(b));
  }
  function nll(y, xi, s) {
    if (s <= 0) return Infinity;
    const n = y.length; let t = n * Math.log(s);
    if (Math.abs(xi) < 1e-9) { for (const v of y) t += v / s; return t; }
    let acc = 0;
    for (const v of y) { const b = 1 + (xi * v) / s; if (b <= 0) return Infinity; acc += Math.log(b); }
    return t + (1 + 1 / xi) * acc;
  }
  function nelderMead(f, x0, steps, iters = 400) {
    let pts = [x0, [x0[0] + steps[0], x0[1]], [x0[0], x0[1] + steps[1]]].map((p) => ({ p, v: f(p) }));
    for (let k = 0; k < iters; k++) {
      pts.sort((a, b) => a.v - b.v);
      const [b, g, w] = pts;
      if (Math.abs(w.v - b.v) < 1e-10 * (1 + Math.abs(b.v))) break;
      const c = [(b.p[0] + g.p[0]) / 2, (b.p[1] + g.p[1]) / 2];
      const at = (t) => { const p = [c[0] + t * (w.p[0] - c[0]), c[1] + t * (w.p[1] - c[1])]; return { p, v: f(p) }; };
      const r = at(-1);
      if (r.v < b.v) { const e = at(-2); pts[2] = e.v < r.v ? e : r; }
      else if (r.v < g.v) pts[2] = r;
      else {
        const ct = r.v < w.v ? at(-0.5) : at(0.5);
        if (ct.v < Math.min(w.v, r.v)) pts[2] = ct;
        else pts = [b, ...[g, w].map((q) => { const p = [b.p[0] + 0.5 * (q.p[0] - b.p[0]), b.p[1] + 0.5 * (q.p[1] - b.p[1])]; return { p, v: f(p) }; })];
      }
    }
    pts.sort((a, b) => a.v - b.v);
    return pts[0].p;
  }
  function fitGpd(y) {
    const n = y.length;
    if (n < 5) return null;
    let m = 0; for (const v of y) m += v; m /= n;
    const f = (p) => nll(y, p[0], Math.exp(p[1]));
    let best = null;
    for (const x0 of [0.1, 0.5, -0.1]) {
      const p = nelderMead(f, [x0, Math.log(m * (1 - Math.min(x0, 0.6)))], [0.15, 0.3]);
      const v = f(p);
      if (!best || v < best.v) best = { p, v };
    }
    const xi = best.p[0], s = Math.exp(best.p[1]);
    const seXi = xi > -0.5 ? (1 + xi) / Math.sqrt(n) : NaN;
    const seS = xi > -0.5 ? s * Math.sqrt((2 * (1 + xi)) / n) : NaN;
    return { xi, s, seXi, seS, n };
  }
  function exceed(sorted, u) {
    const y = [];
    for (let i = sorted.length - 1; i >= 0 && sorted[i] > u; i--) y.push(sorted[i] - u);
    return y.reverse();
  }
  // E[min((X-a)+, b-a)] for the empirical sample
  function empLayer(sorted, a, b) {
    let t = 0;
    for (let i = sorted.length - 1; i >= 0 && sorted[i] > a; i--) t += Math.min(sorted[i], b) - a;
    return t / sorted.length;
  }
  function trueLayer(S, a, b) { // Simpson on a log-spaced variable for wide layers
    if (b <= a) return 0;
    const N = 2000, la = Math.log(a + 1), lb = Math.log(b + 1), h = (lb - la) / N;
    let t = 0;
    for (let i = 0; i <= N; i++) {
      const z = la + i * h, x = Math.exp(z) - 1, w = i === 0 || i === N ? 1 : i % 2 ? 4 : 2;
      t += w * S(x) * (x + 1);
    }
    return (t * h) / 3;
  }
  function modelLayer(sorted, u, fit, D, L) {
    const pu = exceed(sorted, u).length / sorted.length;
    const lo = Math.min(D, u), hi = Math.min(D + L, u);
    // empirical part from D to min(D+L,u): E[min((X-lo)+, hi-lo)]
    const emp = hi > lo ? empLayer(sorted, lo, hi) : 0;
    const a = Math.max(D, u) - u, b = D + L - u;
    const tail = b > a ? pu * gpdInt(a, b, fit.xi, fit.s) : 0;
    return emp + tail;
  }

  /* ---------- plotting ---------- */
  const css = (v, d) => (getComputedStyle(document.documentElement).getPropertyValue(v) || d).trim() || d;
  function layout(title, xt, yt, extra) {
    const ink = css("--ink", "#1f2937"), muted = css("--muted", "#6b7280"), line = css("--line", "#e5e7eb");
    const ax = (t) => ({ title: { text: t, font: { size: 12, color: muted } }, gridcolor: line, zerolinecolor: line, linecolor: line, tickfont: { size: 11, color: muted }, automargin: true });
    return Object.assign({
      title: { text: title, font: { size: 14, color: ink }, x: 0.02 },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Hanken Grotesk, sans-serif", color: ink },
      margin: { l: 56, r: 16, t: 42, b: 30 }, height: 340,
      legend: { orientation: "h", y: -0.3, yanchor: "top", font: { size: 11 } },
      xaxis: ax(xt), yaxis: ax(yt)
    }, extra || {});
  }
  const draw = (id, traces, lay) => { if (window.Plotly) Plotly.react($(id), traces, lay, { displayModeBar: false, responsive: true }); };

  /* ---------- state ---------- */
  let S = null;
  const state = () => ({ par: $("fPar").value, pct: +$("fPct").value });

  /* ---------- section 2: GPD explorer ---------- */
  function renderGpd() {
    const s = +$("gSig").value, xi = +$("gXi").value, u = 100000;
    $("gSigV").textContent = fmt(s); $("gXiV").textContent = xi.toFixed(2);
    const top = Math.max(gpdQ(0.995, 0.42, 50801), Math.min(gpdQ(0.995, xi, s), 4e6));
    const xs = [], p1 = [], p0 = [], s1 = [], s0 = [];
    for (let i = 0; i <= 300; i++) {
      const y = (top * i) / 300; xs.push(u + y);
      p1.push(gpdPdf(y, xi, s)); p0.push(gpdPdf(y, 0.42, 50801));
      s1.push(gpdSurv(y, xi, s)); s0.push(gpdSurv(y, 0.42, 50801));
    }
    const mean = xi < 1 ? u + s / (1 - xi) : Infinity;
    $("gStats").innerHTML =
      stat("Mean", fm(mean), xi >= 1 ? "infinite for ξ ≥ 1" : "u + σ / (1 − ξ)") +
      stat("99.5th pct", fm(u + gpdQ(0.995, xi, s))) +
      stat("Mean excess slope", xi < 1 ? (xi / (1 - xi)).toFixed(2) : "—", "ξ / (1 − ξ)") +
      stat("Upper bound", xi < 0 ? fm(u - s / xi) : "none", xi < 0 ? "u − σ / ξ" : "");
    const tr = (y, name, col, dash) => ({ x: xs, y, name, mode: "lines", line: { color: col, width: dash ? 1.6 : 2.6, dash: dash ? "dash" : "solid" } });
    draw("gPdf", [tr(p1, "Your GPD", "#0f766e"), tr(p0, "Notebook reference", "#94a3b8", 1)], layout("Density", "Loss", "f(x)", { yaxis: Object.assign(layout().yaxis, { title: { text: "f(x)" }, showexponent: "all", exponentformat: "e" }) }));
    draw("gSurv", [tr(s1, "Your GPD", "#0f766e"), tr(s0, "Notebook reference", "#94a3b8", 1)], layout("Survival P(X > x), log scale", "Loss", "P(X > x)", { yaxis: Object.assign(layout().yaxis, { type: "log", exponentformat: "e" }) }));
  }

  /* ---------- section 3: simulation ---------- */
  function renderSim() {
    const n = Math.max(200, Math.min(20000, Math.round(+$("sN").value || 1500)));
    const seed = Math.max(1, Math.round(+$("sSeed").value || 1));
    S = simulate(n, seed);
    let rows = "<thead><tr><th>Parent</th><th>Parameters</th><th>Tail</th><th>Sample mean</th><th>Largest loss</th><th>99th pct</th></tr></thead><tbody>";
    const desc = { exp: ["λ = 1 × 10⁻⁶", "Light, ξ = 0"], logn: ["μ = " + PAR.logn.mu.toFixed(2) + ", σ = 1", "Moderate, ξ → 0"], par: ["xₘ = 250,000, α = 1.33", "Heavy, ξ = 0.75"] };
    for (const k of ["exp", "logn", "par"]) {
      const x = S[k]; let m = 0; for (const v of x) m += v; m /= x.length;
      rows += `<tr><td>${PAR[k].name}</td><td>${desc[k][0]}</td><td>${desc[k][1]}</td><td>${fmt(m)}</td><td>${fm(x[x.length - 1])}</td><td>${fm(quantile(x, 0.99))}</td></tr>`;
    }
    $("sTbl").innerHTML = rows + "</tbody>";
    const hist = ["exp", "logn", "par"].map((k) => ({ x: Array.from(S[k], (v) => Math.log10(v)), type: "histogram", name: PAR[k].name, opacity: 0.55, marker: { color: PAR[k].col }, nbinsx: 60 }));
    draw("sHist", hist, layout("Losses on a log scale", "log₁₀(loss)", "Count", { barmode: "overlay" }));
    const mt = ["exp", "logn", "par"].map((k) => { const m = mef(S[k]); return { x: m.th, y: m.e, name: PAR[k].name, mode: "lines", line: { color: PAR[k].col, width: 2 } }; });
    draw("sMef", mt, layout("Mean excess function e(u)", "Threshold u", "e(u)", { xaxis: Object.assign(layout().xaxis, { type: "log", title: { text: "Threshold u (log scale)" } }) }));
    renderFit();
  }

  /* ---------- section 4: fit ---------- */
  let F = null;
  function renderFit() {
    const { par, pct } = state();
    $("fPctV").textContent = pct.toFixed(1) + "%";
    const x = S[par], u = quantile(x, pct / 100), y = exceed(x, u);
    const fit = fitGpd(y);
    F = { par, pct, u, y, fit };
    if (!fit) {
      $("fStats").innerHTML = stat("Exceedances", y.length, "too few to fit");
      $("fNote").innerHTML = '<span class="xl-warn">Fewer than 5 exceedances: lower the threshold.</span>';
      renderPrice();
      return;
    }
    let emp = 0; for (const v of y) emp += v; emp /= y.length;
    const gm = fit.xi < 1 ? fit.s / (1 - fit.xi) : Infinity;
    const trueXi = PAR[par].xi;
    $("fStats").innerHTML =
      stat("Threshold u", fm(u), pct.toFixed(1) + "th percentile") +
      stat("Exceedances", y.length) +
      stat("Shape ξ", fit.xi.toFixed(2), isFinite(fit.seXi) ? `95% ≈ ${(fit.xi - 1.96 * fit.seXi).toFixed(2)} to ${(fit.xi + 1.96 * fit.seXi).toFixed(2)}` : "") +
      stat("Scale σ", fm(fit.s), isFinite(fit.seS) ? `± ${fm(1.96 * fit.seS)}` : "") +
      stat("Mean excess", fm(emp), "GPD: " + fm(gm)) +
      stat("99.9th pct excess", fm(gpdQ(0.999, fit.xi, fit.s)), "largest: " + fm(y[y.length - 1]));
    // QQ
    const n = y.length, th = y.map((_, i) => gpdQ((i + 1) / (n + 1), fit.xi, fit.s));
    const mx = Math.max(th[n - 1], y[n - 1]);
    draw("fQq", [
      { x: th, y, mode: "markers", name: "Exceedances", marker: { color: PAR[par].col, size: 6 } },
      { x: [0, mx], y: [0, mx], mode: "lines", name: "y = x", line: { color: "#94a3b8", dash: "dash", width: 1.5 } }
    ], layout("Q–Q plot of the excesses", "Fitted GPD quantile", "Observed excess"));
    // stability
    const ps = [], xs = [], lo = [], hi = [];
    for (let p = 80; p <= 99.0001; p += 0.5) {
      const uu = quantile(x, p / 100), yy = exceed(x, uu), f = fitGpd(yy);
      if (!f) continue;
      ps.push(p); xs.push(f.xi); lo.push(f.xi - 1.96 * f.seXi); hi.push(f.xi + 1.96 * f.seXi);
    }
    draw("fStab", [
      { x: ps.concat(ps.slice().reverse()), y: hi.concat(lo.slice().reverse()), fill: "toself", fillcolor: "rgba(124,58,237,.14)", line: { width: 0 }, name: "≈95% band", hoverinfo: "skip" },
      { x: ps, y: xs, mode: "lines+markers", name: "Fitted ξ", line: { color: "#7c3aed", width: 2 }, marker: { size: 4 } },
      { x: [80, 99], y: [trueXi, trueXi], mode: "lines", name: "True tail ξ", line: { color: "#0f766e", dash: "dash", width: 1.5 } },
      { x: [pct, pct], y: [Math.min(...lo, trueXi) , Math.max(...hi, trueXi)], mode: "lines", name: "Chosen threshold", line: { color: "#ea580c", width: 1.2, dash: "dot" } }
    ], layout("Shape stability across thresholds", "Threshold percentile", "ξ"));
    const off = fit.xi - trueXi;
    let note = `<b>${PAR[par].name}.</b> `;
    if (par === "par") note += `The true tail index is ξ = ${trueXi.toFixed(2)}; the fit gives ${fit.xi.toFixed(2)} from ${n} exceedances, ${off < 0 ? "under" : "over"}-estimating it by ${Math.abs(off).toFixed(2)}. ${Math.abs(off) > 0.15 ? "An error this size moves a high layer's cost a long way: compare the GPD and true columns in section 5." : "Close: with this many exceedances the shape is reasonably well pinned down."}`;
    else if (par === "exp") note += `The exponential is the ξ = 0 case exactly; the fit gives ${fit.xi.toFixed(2)} and a scale near the true mean excess of 1.0m.`;
    else note += `The lognormal's excesses converge to ξ = 0 only slowly, so finite thresholds usually show a small positive ξ, and a small sample can push it below zero. A negative estimate here should not be read as a bounded tail.`;
    note += " The band uses the asymptotic standard error (1 + ξ)/√n; on a few dozen points it is optimistic.";
    $("fNote").innerHTML = note;
    renderPrice();
  }

  /* ---------- section 5: price ---------- */
  function renderPrice() {
    const D = Math.max(0, +$("pD").value || 0), L = Math.max(1, +$("pL").value || 1), lam = Math.max(0, +$("pF").value || 0);
    const { par, u, fit } = F, x = S[par];
    if (!fit) { $("pTbl").innerHTML = ""; $("pNote").innerHTML = '<span class="xl-warn">Fit the tail first (section 4).</span>'; return; }
    const gpd = modelLayer(x, u, fit, D, L), emp = empLayer(x, D, D + L), tru = trueLayer(trueSurv[par], D, D + L);
    let hits = 0; for (let i = x.length - 1; i >= 0 && x[i] > D; i--) hits++;
    const row = (name, v, note) => `<tr><td>${name}</td><td>${fmt(v)}</td><td>${fmt(v * lam)}</td><td>${((v * lam) / L * 100).toFixed(2)}%</td><td>${note}</td></tr>`;
    $("pTbl").innerHTML = "<thead><tr><th>Method</th><th>Per ground-up claim</th><th>Annual expected layer loss</th><th>Loss cost / limit</th><th>Note</th></tr></thead><tbody>" +
      row("GPD tail (EVT)", gpd, `ξ = ${fit.xi.toFixed(2)}, u = ${fm(u)}`) +
      row("Empirical burning cost", emp, `${hits} of ${x.length} claims reach the layer`) +
      row("True parent (known here)", tru, "what the answer should be") + "</tbody>";
    // curve vs retention
    const Ds = [], g = [], e = [], t = [];
    const start = Math.max(u, 1e5), end = Math.max(D * 4, x[x.length - 1] * 1.5, start * 10);
    for (let i = 0; i <= 60; i++) {
      const d = start * Math.pow(end / start, i / 60); Ds.push(d);
      g.push(modelLayer(x, u, fit, d, L) * lam); e.push(empLayer(x, d, d + L) * lam || null); t.push(trueLayer(trueSurv[par], d, d + L) * lam);
    }
    const yax = Object.assign(layout().yaxis, { type: "log", exponentformat: "e", title: { text: "Annual expected loss" } });
    draw("pCurve", [
      { x: Ds, y: g, name: "GPD tail", mode: "lines", line: { color: "#7c3aed", width: 2.4 } },
      { x: Ds, y: e, name: "Empirical", mode: "lines", line: { color: PAR[par].col, width: 1.6, shape: "hv" } },
      { x: Ds, y: t, name: "True parent", mode: "lines", line: { color: "#0f766e", width: 1.6, dash: "dash" } },
      { x: [D], y: [gpd * lam || null], name: "Your layer", mode: "markers", marker: { color: "#ea580c", size: 10, symbol: "diamond" } }
    ], layout(`Cost of a ${fm(L)}-wide layer as the retention rises`, "Retention D (log scale)", "", { xaxis: Object.assign(layout().xaxis, { type: "log", title: { text: "Retention D (log scale)" } }), yaxis: yax }));
    // sensitivity to xi
    const xis = [], c = [];
    for (let k = -0.2; k <= 1.0001; k += 0.02) {
      xis.push(k);
      // keep the fitted mean excess fixed: sigma = m (1 - xi)
      const m = fit.xi < 1 ? fit.s / (1 - fit.xi) : fit.s;
      const s = Math.max(m * (1 - k), 1);
      c.push(modelLayer(x, u, { xi: k, s }, D, L) * lam);
    }
    draw("pXi", [
      { x: xis, y: c, name: "Layer cost", mode: "lines", line: { color: "#0891b2", width: 2.4 } },
      { x: [fit.xi], y: [gpd * lam], name: "Fitted ξ", mode: "markers", marker: { color: "#7c3aed", size: 10 } },
      { x: [PAR[par].xi], y: [tru * lam], name: "Truth", mode: "markers", marker: { color: "#0f766e", size: 10, symbol: "x" } }
    ], layout("How the layer cost depends on ξ", "Shape ξ (mean excess held at the fitted value)", "Annual expected loss"));
    let note = "";
    if (D < u) note += `<span class="xl-warn">The retention is below the threshold (${fm(u)}): the part of the layer under the threshold uses the empirical losses.</span> `;
    if (hits < 10) note += `Only ${hits} sample claim${hits === 1 ? "" : "s"} reach${hits === 1 ? "es" : ""} the layer, so the burning cost is unstable; this is where a fitted tail earns its keep. `;
    const r = tru > 0 ? gpd / tru : NaN;
    if (isFinite(r)) note += `The GPD price is ${(r * 100).toFixed(0)}% of the true cost. The right-hand chart holds the mean excess at its fitted value and varies only ξ: the steeper it is, the more the price rests on a parameter that a few dozen points barely pin down.`;
    $("pNote").innerHTML = note;
  }

  /* ---------- maths typesetting ---------- */
  function tex() {
    if (!window.katex) return;
    document.querySelectorAll("[data-tex]").forEach((el) => katex.render(el.dataset.tex, el, { throwOnError: false }));
    document.querySelectorAll("[data-tex-d]").forEach((el) => katex.render(el.dataset.texD, el, { throwOnError: false, displayMode: true }));
  }

  function init() {
    tex();
    ["gSig", "gXi"].forEach((id) => $(id).addEventListener("input", renderGpd));
    ["sN", "sSeed"].forEach((id) => $(id).addEventListener("change", renderSim));
    $("sNew").addEventListener("click", () => { $("sSeed").value = 1 + Math.floor(Math.random() * 999998); renderSim(); });
    $("fPar").addEventListener("change", renderFit);
    $("fPct").addEventListener("input", renderFit);
    ["pD", "pL", "pF"].forEach((id) => $(id).addEventListener("change", renderPrice));
    renderGpd(); renderSim();
    addEventListener("themechange", () => setTimeout(() => { renderGpd(); renderSim(); }, 30));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
