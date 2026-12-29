/*! Cinema-First Theater Player for Loss Distributions #/intro (preserves LDINTRO.lib & Sandbox) */
(function () {
  "use strict";

  const CHAPTERS_M1 = [
    { t: 0.0,    label: "Title · What Is a Distribution?" },
    { t: 11.4,   label: "1 · One Policy (3, 1, 5 Claims)" },
    { t: 28.0,   label: "2 · 1,000 Policy-Years → Histogram" },
    { t: 48.0,   label: "3 · The Poisson Formula" },
    { t: 68.18,  label: "4 · Plug In k" },
    { t: 90.04,  label: "5 · Mean = Balance Point" },
    { t: 110.26, label: "6 · Variance & Spread" },
    { t: 136.0,  label: "7 · Different Worlds, Different Shapes" },
    { t: 162.29, label: "End · Probability, Statistics & Judgement" }
  ];

  const SPEEDS = [0.75, 1, 1.25, 1.5];

  function fmtTime(sec) {
    if (!isFinite(sec) || sec < 0) return "0:00";
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return m + ":" + (s < 10 ? "0" : "") + s;
  }

  function chapterAt(t) {
    let cur = CHAPTERS_M1[0];
    for (let i = 0; i < CHAPTERS_M1.length; i++) {
      if (t >= CHAPTERS_M1[i].t) cur = CHAPTERS_M1[i];
    }
    return cur;
  }

  function mount(container) {
    if (!container || container._ldcMounted) return;
    container._ldcMounted = true;

    const ldIntro = window.LDINTRO;
    const motion = window.MOTION;
    const stats = motion && motion.stats;
    const toData = ldIntro && ldIntro.lib && ldIntro.lib.toData
      ? ldIntro.lib.toData
      : function () { if (window.APP && window.APP.shell) window.APP.shell.go("data"); };

    container.innerHTML = `
      <div class="ldc-shell">
        <div class="ldc-card">
          <div class="ldc-vids" role="tablist" aria-label="Videos">
            <button type="button" class="ldc-vid on" data-vid="1" role="tab" aria-selected="true">
              <span class="ldc-num">1</span><span>What is a distribution?</span><span class="ldc-badge">Cinema 3D</span>
            </button>
            <button type="button" class="ldc-vid" data-vid="1m" role="tab" aria-selected="false">
              <span class="ldc-num">1M</span><span>Behind the math</span>
            </button>
            <button type="button" class="ldc-vid" data-vid="2" role="tab" aria-selected="false">
              <span class="ldc-num">2</span><span>The family of distributions</span>
            </button>
            <button type="button" class="ldc-vid" data-vid="2m" role="tab" aria-selected="false">
              <span class="ldc-num">2M</span><span>Behind the math</span>
            </button>
            <button type="button" class="ldc-vid" data-vid="3" role="tab" aria-selected="false">
              <span class="ldc-num">3</span><span>Fitting a distribution</span>
            </button>
          </div>

          <div id="ldCinemaWrap">
            <div class="ldc-theater" id="ldTheater" tabindex="0" aria-label="What is a distribution? Cinema video player">
              <video class="ldc-video" id="ldVideo" preload="metadata" playsinline poster="media/video1_poster.jpg">
                <source src="media/video1_what_is_a_distribution.webm" type="video/webm">
                <source src="media/video1_what_is_a_distribution.mp4" type="video/mp4">
                <track id="ldTrack" kind="subtitles" srclang="en" label="English" src="media/video1_what_is_a_distribution.vtt" default>
              </video>
              <button type="button" class="ldc-bigplay" id="ldBigPlay" aria-label="Play video">
                <span class="ldc-bigplay-circle">
                  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>
                </span>
              </button>
              <div class="ldc-captions" id="ldCaptions" aria-live="polite"></div>
              <div class="ldc-controls" id="ldControls">
                <div class="ldc-scrub-wrap" id="ldScrub" role="slider" aria-label="Seek timeline" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0">
                  <div class="ldc-track" id="ldTrackBar">
                    <div class="ldc-fill" id="ldFill"></div>
                  </div>
                  <div class="ldc-tip" id="ldTip">0:00</div>
                </div>
                <div class="ldc-row">
                  <button type="button" class="ldc-btn" id="ldPlayBtn" aria-label="Play or pause">▶ Play</button>
                  <button type="button" class="ldc-btn" id="ldBack10" aria-label="Rewind 10 seconds">↺ 10s</button>
                  <span class="ldc-time" id="ldTime">0:00 / 2:50</span>
                  <span class="ldc-chapter-now" id="ldChapNow">Title · What Is a Distribution?</span>
                  <span class="ldc-spacer"></span>
                  <button type="button" class="ldc-btn on" id="ldCCBtn" aria-label="Toggle captions" aria-pressed="true">CC</button>
                  <button type="button" class="ldc-btn" id="ldSpeedBtn" aria-label="Playback speed">1× </button>
                  <button type="button" class="ldc-btn" id="ldMuteBtn" aria-label="Mute or unmute">🔊</button>
                  <button type="button" class="ldc-btn" id="ldFullBtn" aria-label="Fullscreen">⛶</button>
                </div>
              </div>
            </div>
          </div>

          <div id="ldMath1" hidden></div>
          <div id="ldFamily" hidden></div>
          <div id="ldMath2" hidden></div>
          <div id="ldFit" hidden></div>
        </div>

        <details class="ldc-sandbox" id="ldSandboxDetails">
          <summary>
            <span>Try it yourself — Interactive Poisson Sandbox <span class="ldc-sandbox-sub">Move λ, drop 50 simulated years, compare bars with the Poisson law</span></span>
            <span class="ldc-btn" style="color:var(--ink,#151a2d);background:color-mix(in srgb,var(--ink,#151a2d) 6%,transparent);border-color:var(--line,#e4e7f0)">Open Sandbox ▾</span>
          </summary>
          <div class="ldc-sandbox-body">
            <div class="mo-sbx-ctl" id="ldSbx" style="margin-top:12px">
              <div class="ctl"><label>λ, claims per year on average <output id="sbLamO">3.0</output></label><input type="range" id="sbLam" min="0.5" max="40" step="0.5" value="3"></div>
              <div class="ctl"><label>Tail starts at k <output id="sbKO">7</output></label><input type="range" id="sbK" min="0" max="20" step="1" value="7"></div>
              <div class="ctl"><div class="btnrow" style="margin:0"><button type="button" class="btn primary sm" id="sbAdd">+50 years</button><button type="button" class="btn sm" id="sbClr">Clear</button></div></div>
              <div class="ctl"><label class="switch"><input type="checkbox" id="sbNorm" checked> Normal overlay</label></div>
            </div>
            <div class="mo-sbx-kpis" id="sbKpis">
              <div class="kpi hero"><span class="k">Exact P(X ≥ k)</span><b class="v">–</b><span class="s">Poisson law</span></div>
              <div class="kpi"><span class="k">Simulated share ≥ k</span><b class="v">–</b><span class="s">no years yet</span></div>
              <div class="kpi"><span class="k">Normal tail</span><b class="v">–</b><span class="s">with continuity correction</span></div>
            </div>
            <div id="ldSandboxStage"></div>
          </div>
        </details>

        <div class="mo-cheat">
          <div class="mo-card c1"><h3><span class="n">1</span>What probability means</h3><p>The long-run share of years that land in an outcome. Every outcome together sums to <b>1.00</b>: 100% of the mass is somewhere.</p></div>
          <div class="mo-card c2"><h3><span class="n">2</span>Mean and spread</h3><p>The <b>mean</b> (the average) is the physical balance point where the distribution rests level. The <b>variance</b> (and <b>SD</b>) measures how far the mass spreads out.</p></div>
          <div class="mo-card c3"><h3><span class="n">3</span>Discrete → continuous</h3><p>Claim counts use bar heights (<b>PMF</b>, mass). Claim amounts, and Poisson with large λ, use areas under a curve (<b>PDF</b>, density).</p></div>
        </div>

        <div class="tool"><div class="btnrow" style="justify-content:space-between;align-items:center"><p class="hint" style="margin:0">Next: real claim amounts and the severity curves fitted to them.</p><button type="button" class="btn primary" id="ldGoData">Explore real loss data →</button></div></div>
      </div>
    `;

    const $ = (s) => container.querySelector(s);
    const video = $("#ldVideo");
    const theater = $("#ldTheater");
    const bigPlay = $("#ldBigPlay");
    const playBtn = $("#ldPlayBtn");
    const back10 = $("#ldBack10");
    const timeEl = $("#ldTime");
    const chapNow = $("#ldChapNow");
    const ccBtn = $("#ldCCBtn");
    const captionsEl = $("#ldCaptions");
    const speedBtn = $("#ldSpeedBtn");
    const muteBtn = $("#ldMuteBtn");
    const fullBtn = $("#ldFullBtn");
    const scrub = $("#ldScrub");
    const trackBar = $("#ldTrackBar");
    const fill = $("#ldFill");
    const tip = $("#ldTip");

    let ccOn = true;
    let speedIdx = 1;

    function togglePlay() {
      if (video.paused) video.play().catch(function () {});
      else video.pause();
    }

    function renderTicks() {
      trackBar.querySelectorAll(".ldc-tick").forEach(function (el) { el.remove(); });
      const dur = video.duration || 55;
      CHAPTERS_M1.forEach(function (ch) {
        if (ch.t <= 0 || ch.t >= dur) return;
        const tick = document.createElement("span");
        tick.className = "ldc-tick";
        tick.style.left = (ch.t / dur * 100) + "%";
        trackBar.appendChild(tick);
      });
    }

    function syncTime() {
      const dur = video.duration || 55;
      const cur = video.currentTime || 0;
      const pct = dur ? Math.min(100, Math.max(0, cur / dur * 100)) : 0;
      fill.style.width = pct + "%";
      scrub.setAttribute("aria-valuenow", String(Math.round(pct)));
      timeEl.textContent = fmtTime(cur) + " / " + fmtTime(dur);
      chapNow.textContent = chapterAt(cur).label;
    }

    video.addEventListener("loadedmetadata", function () {
      renderTicks();
      syncTime();
      if (video.textTracks && video.textTracks[0]) {
        const tt = video.textTracks[0];
        tt.mode = "hidden";
        tt.oncuechange = function () {
          const cue = tt.activeCues && tt.activeCues[0];
          if (ccOn && cue && cue.text) {
            captionsEl.textContent = cue.text;
            captionsEl.classList.add("on");
          } else {
            captionsEl.classList.remove("on");
          }
        };
      }
    });

    video.addEventListener("timeupdate", syncTime);
    video.addEventListener("play", function () {
      theater.classList.add("playing");
      playBtn.textContent = "❚❚ Pause";
    });
    video.addEventListener("pause", function () {
      theater.classList.remove("playing");
      playBtn.textContent = "▶ Play";
    });
    video.addEventListener("ended", function () {
      theater.classList.remove("playing");
      playBtn.textContent = "↺ Replay";
    });

    bigPlay.onclick = togglePlay;
    playBtn.onclick = togglePlay;
    video.onclick = togglePlay;
    back10.onclick = function () { video.currentTime = Math.max(0, video.currentTime - 10); };

    ccBtn.onclick = function () {
      ccOn = !ccOn;
      ccBtn.classList.toggle("on", ccOn);
      ccBtn.setAttribute("aria-pressed", String(ccOn));
      if (!ccOn) captionsEl.classList.remove("on");
    };

    speedBtn.onclick = function () {
      speedIdx = (speedIdx + 1) % SPEEDS.length;
      video.playbackRate = SPEEDS[speedIdx];
      speedBtn.textContent = SPEEDS[speedIdx] + "×";
    };

    muteBtn.onclick = function () {
      video.muted = !video.muted;
      muteBtn.textContent = video.muted ? "🔇" : "🔊";
    };

    fullBtn.onclick = function () {
      if (document.fullscreenElement) document.exitFullscreen();
      else if (theater.requestFullscreen) theater.requestFullscreen();
    };

    function scrubRatio(ev) {
      const r = trackBar.getBoundingClientRect();
      return Math.min(1, Math.max(0, (ev.clientX - r.left) / Math.max(1, r.width)));
    }

    scrub.addEventListener("mousemove", function (ev) {
      const ratio = scrubRatio(ev);
      const t = ratio * (video.duration || 55);
      tip.style.left = (ratio * 100) + "%";
      tip.textContent = fmtTime(t) + " · " + chapterAt(t).label;
    });

    scrub.addEventListener("click", function (ev) {
      const ratio = scrubRatio(ev);
      if (isFinite(video.duration)) video.currentTime = ratio * video.duration;
    });

    theater.addEventListener("keydown", function (ev) {
      if (ev.code === "Space") { ev.preventDefault(); togglePlay(); }
      else if (ev.code === "ArrowLeft") { ev.preventDefault(); video.currentTime = Math.max(0, video.currentTime - 5); }
      else if (ev.code === "ArrowRight") { ev.preventDefault(); video.currentTime = Math.min(video.duration || 55, video.currentTime + 5); }
      else if (ev.key === "m" || ev.key === "M") { muteBtn.click(); }
      else if (ev.key === "c" || ev.key === "C") { ccBtn.click(); }
      else if (ev.key === "f" || ev.key === "F") { fullBtn.click(); }
    });

    // Playlist switcher: Cinema Video 1 + preserved legacy videos 1M, 2, 2M, 3
    const others = {
      "1m": { box: "#ldMath1", api: () => window.LDMATH1 },
      "2":  { box: "#ldFamily", api: () => window.LDFAMILY },
      "2m": { box: "#ldMath2", api: () => window.LDMATH2 },
      "3":  { box: "#ldFit", api: () => window.LDFIT }
    };

    container.querySelectorAll(".ldc-vid").forEach(function (btn) {
      btn.onclick = function () {
        const id = btn.dataset.vid;
        container.querySelectorAll(".ldc-vid").forEach(function (b) {
          b.classList.toggle("on", b === btn);
          b.setAttribute("aria-selected", b === btn ? "true" : "false");
        });
        const cinemaWrap = $("#ldCinemaWrap");
        if (id === "1") {
          cinemaWrap.hidden = false;
        } else {
          cinemaWrap.hidden = true;
          if (!video.paused) video.pause();
        }
        Object.keys(others).forEach(function (k) {
          const item = others[k];
          const el = $(item.box);
          const api = item.api();
          if (el) el.hidden = k !== id;
          if (k !== id && api && api.stage && api.stage.playing) api.stage.pause();
        });
        if (id !== "1" && others[id]) {
          const api = others[id].api();
          if (api && api.mount) {
            const st = api.mount($(others[id].box));
            if (st && !st.playing) st.play();
          }
        }
      };
    });

    // Lazily mount the Interactive Poisson Sandbox when the user opens the drawer
    const sbxDetails = $("#ldSandboxDetails");
    let sbxStage = null;
    const lamIn = $("#sbLam"), kIn = $("#sbK");
    let lam = 3, K = 7, simTotal = 0, simGe = 0;

    function updateKpis() {
      if (!stats) return;
      const exact = stats.poisSf(K, lam);
      const norm = 1 - stats.normCdf((K - 0.5 - lam) / Math.sqrt(lam));
      const kpis = $("#sbKpis").querySelectorAll(".kpi");
      if (kpis[0]) {
        kpis[0].querySelector(".v").textContent = (100 * exact).toFixed(exact < 0.001 ? 4 : 2) + "%";
        kpis[0].querySelector(".s").textContent = "P(X ≥ " + K + ") with λ = " + lam.toFixed(1);
      }
      if (kpis[1]) {
        kpis[1].querySelector(".v").textContent = simTotal ? (simGe / simTotal * 100).toFixed(1) + "%" : "–";
        kpis[1].querySelector(".s").textContent = simTotal ? (simGe + " of " + simTotal + " simulated years") : "no years yet";
      }
      if (kpis[2]) {
        kpis[2].querySelector(".v").textContent = (100 * norm).toFixed(norm < 0.001 ? 4 : 2) + "%";
      }
    }

    function recalcSimGe() {
      const ctx = ldIntro && ldIntro.SANDBOX && ldIntro.SANDBOX.ctx;
      const st = ctx && ctx.state;
      if (!st || !st.ph) { simTotal = 0; simGe = 0; return; }
      let tot = 0, ge = 0;
      for (let i = 0; i < st.ph.n; i++) {
        tot += st.ph.count[i];
        if (i + st.k0 >= K) ge += st.ph.count[i];
      }
      st.ph.bodies.forEach(function (b) { tot++; if (b.k + st.k0 >= K) ge++; });
      st.queue.forEach(function (q) { tot++; if (q.k >= K) ge++; });
      simTotal = tot;
      simGe = ge;
    }

    sbxDetails.addEventListener("toggle", function () {
      if (sbxDetails.open && !sbxStage && motion && ldIntro && ldIntro.SANDBOX) {
        sbxStage = motion.create($("#ldSandboxStage"), {
          title: "Interactive Poisson Sandbox",
          scenes: [ldIntro.SANDBOX],
          sandbox: ldIntro.SANDBOX,
          autoplay: false
        });
        sbxStage.sandboxOn();
        updateKpis();
      }
    });

    lamIn.oninput = function () {
      lam = +lamIn.value;
      $("#sbLamO").textContent = lam.toFixed(1);
      K = Math.ceil(lam + 2 * Math.sqrt(lam));
      kIn.min = Math.max(0, Math.floor(lam - 4 * Math.sqrt(lam)));
      kIn.max = Math.max(10, Math.ceil(lam + 4 * Math.sqrt(lam)));
      kIn.value = K;
      $("#sbKO").textContent = K;
      if (ldIntro && ldIntro.SANDBOX) ldIntro.SANDBOX.setLam(lam);
      if (sbxStage) sbxStage.redraw();
      updateKpis();
    };
    kIn.oninput = function () {
      K = +kIn.value;
      $("#sbKO").textContent = K;
      recalcSimGe();
      if (sbxStage) sbxStage.redraw();
      updateKpis();
    };
    $("#sbAdd").onclick = function () {
      if (!sbxDetails.open) sbxDetails.open = true;
      if (ldIntro && ldIntro.SANDBOX) ldIntro.SANDBOX.add(50);
      if (sbxStage && !sbxStage.playing) sbxStage.play();
      recalcSimGe();
      updateKpis();
    };
    $("#sbClr").onclick = function () {
      if (ldIntro && ldIntro.SANDBOX) ldIntro.SANDBOX.clear();
      simTotal = 0; simGe = 0;
      if (sbxStage) sbxStage.redraw();
      updateKpis();
    };
    $("#ldGoData").onclick = toData;
    updateKpis();
  }

  window.LDCINEMA = { mount: mount, chapters: CHAPTERS_M1 };
})();
