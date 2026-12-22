/* Figure 3 — the concentration dial.  kappa = d * V / sigma^2  (here V = 1).
   Idealised model of the paper's Theorem 1: the query is a noisy copy of memory #1, and each of the
   other M-1 memories sits at squared distance kappa*sigma^2, so the log-weight gap is N(kappa/2, kappa). */
(function () {
  const chart = document.getElementById("kp-chart");
  if (!chart) return;
  const $ = (id) => document.getElementById(id);
  const sM = $("kp-M"), sD = $("kp-d"), sS = $("kp-s");
  const oM = $("kp-M-out"), oD = $("kp-d-out"), oS = $("kp-s-out");
  const kEl = $("kp-kappa"), eEl = $("kp-ess"), verdict = $("kp-verdict"), bars = $("kp-bars");

  const rand = TR.rng(21);
  const Z = Float64Array.from({ length: 10000 }, () => TR.normal(rand));

  const KMIN = -1, KMAX = 4.3;
  const W = 560, H = 380, ml = 62, mr = 16, mt = 30, mb = 58;
  const pw = W - ml - mr, ph = H - mt - mb;
  const X = (k) => ml + ((Math.log10(k) - KMIN) / (KMAX - KMIN)) * pw;
  const Y = (e) => mt + ph - (Math.log10(Math.max(1, e)) / 4) * ph;
  chart.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const mk = (tag, a, p) => TR.svg(tag, a, p || chart);

  // static layers
  const zones = mk("g");
  const grid = mk("g");
  [0.1, 1, 10, 100, 1000, 10000].forEach((k) => {
    mk("line", { x1: X(k), x2: X(k), y1: mt, y2: mt + ph, stroke: "var(--line)" }, grid);
    const t = mk("text", { x: X(k), y: mt + ph + 20, "text-anchor": "middle", "font-size": 13, fill: "var(--muted)" }, grid);
    t.textContent = k >= 1000 ? k / 1000 + "k" : k;
  });
  [1, 10, 100, 1000, 10000].forEach((e) => {
    mk("line", { x1: ml, x2: ml + pw, y1: Y(e), y2: Y(e), stroke: "var(--line)" }, grid);
    const t = mk("text", { x: ml - 10, y: Y(e) + 4.5, "text-anchor": "end", "font-size": 13, fill: "var(--muted)" }, grid);
    t.textContent = e >= 1000 ? e / 1000 + "k" : e;
  });
  const xl = mk("text", { x: ml + pw / 2, y: H - 12, "text-anchor": "middle", "font-size": 14, "font-weight": 600, fill: "var(--ink)" });
  xl.textContent = "concentration κ  →";
  xl.setAttribute("class", "big"); 
  const yl = mk("text", { transform: `translate(16 ${mt + ph / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": 14, "font-weight": 600, fill: "var(--ink)" });
  yl.textContent = "memories effectively voting";
  yl.setAttribute("class", "big");

  // faint context curves, one per tabulated bank size
  const ctx = mk("g");
  window.TR_ESS.M.forEach((M, i) => {
    const d = window.TR_ESS.logK.map((lk, j) => (j ? "L" : "M") + X(Math.pow(10, lk)).toFixed(1) + " " + Y(window.TR_ESS.ess[i][j]).toFixed(1)).join("");
    mk("path", { d, fill: "none", stroke: "var(--muted)", "stroke-opacity": 0.28, "stroke-width": 1.4 }, ctx);
  });

  // dynamic layers
  const zBlend = mk("rect", { y: mt, height: ph, fill: "var(--green)", "fill-opacity": 0.1 }, zones);
  const zReplay = mk("rect", { y: mt, height: ph, fill: "var(--red)", "fill-opacity": 0.1 }, zones);
  const zt = (txt, c) => { const t = mk("text", { y: mt + 17, "font-size": 12.5, "font-weight": 700, "text-anchor": "middle", fill: c }, zones); t.textContent = txt; return t; };
  const tBlend = zt("blending", "var(--green)"), tTrans = zt("transition", "var(--muted)"), tReplay = zt("replay", "var(--red)");
  const curve = mk("path", { fill: "none", stroke: "var(--blue)", "stroke-width": 4, "stroke-linecap": "round", "stroke-linejoin": "round" });
  const onsetLine = mk("line", { y1: mt, y2: mt + ph, stroke: "var(--red)", "stroke-width": 2, "stroke-dasharray": "6 5" });
  const dotRing = mk("circle", { r: 15, fill: "var(--orange)", "fill-opacity": 0.28 });
  const dot = mk("circle", { r: 8.5, fill: "var(--orange)", stroke: "var(--ink)", "stroke-width": 2.4 });
  const dotLab = mk("text", { "font-size": 13, "font-weight": 700, fill: "var(--ink)" });
  dotLab.textContent = "you are here";

  // bars panel
  const BW = 330, BH = 410;
  bars.setAttribute("viewBox", `0 0 ${BW} ${BH}`);
  const bt = mk("text", { x: 4, y: 20, "font-size": 15, "font-weight": 700, fill: "var(--ink)" }, bars);
  bt.textContent = "Who gets the vote?";
  bt.setAttribute("class", "big");
  const bsub = mk("text", { x: 4, y: 40, "font-size": 12.5, fill: "var(--muted)" }, bars);
  bsub.textContent = "share of the weight, biggest first";
  const BARS = 9;
  const rows = [];
  for (let i = 0; i <= BARS; i++) {
    const y = 62 + i * 31;
    const lab = mk("text", { x: 4, y: y + 15, "font-size": 12.5, fill: "var(--muted)", "font-weight": 600 }, bars);
    const bg = mk("rect", { x: 96, y, width: 170, height: 21, rx: 0, fill: "var(--line)", "fill-opacity": 0.5 }, bars);
    const r = mk("rect", { x: 96, y, width: 0, height: 21, rx: 0 }, bars);
    const pct = mk("text", { x: 274, y: y + 15, "font-size": 12.5, "font-weight": 700, fill: "var(--ink)" }, bars);
    rows.push({ lab, r, pct });
  }
  const bkey = mk("g", { transform: `translate(4 ${BH - 14})`, "font-size": 12.5 }, bars);
  mk("rect", { x: 0, y: -10, width: 12, height: 12, rx: 0, fill: "var(--orange)" }, bkey);
  const kt = mk("text", { x: 18, y: 0, fill: "var(--muted)" }, bkey);
  kt.textContent = "= the memory the query was made from";

  function update() {
    const M = Math.max(10, Math.round(+TR.logMap(+sM.value, 10, 10000).toPrecision(2)));
    const d = Math.round(TR.logMap(+sD.value, 2, 512));
    const s2 = TR.logMap(+sS.value, 0.05, 50);
    const kappa = d / s2;
    oM.textContent = M.toLocaleString("en");
    oD.textContent = d;
    oS.textContent = s2 < 1 ? s2.toFixed(2) : s2.toFixed(1);

    // sample one draw at this kappa
    const n = M - 1, sk = Math.sqrt(kappa);
    const w = new Float64Array(M);
    w[0] = 1; // source memory
    let tot = 1;
    for (let j = 0; j < n; j++) { const v = Math.exp(-(kappa / 2 + sk * Z[j])); w[j + 1] = v; tot += v; }
    let s2w = 0;
    for (let j = 0; j < M; j++) s2w += (w[j] / tot) ** 2;
    const ess = 1 / s2w;
    const srcShare = w[0] / tot;

    kEl.textContent = TR.fmt(kappa, 1);
    eEl.textContent = ess < 10 ? ess.toFixed(1) : Math.round(ess).toLocaleString("en");

    // zones & curve
    const kOn = TR.onset(M, 2), kBl = TR.onset(M, Math.max(2.2, M / 2));
    zBlend.setAttribute("x", X(0.1)); zBlend.setAttribute("width", Math.max(0, X(kBl) - X(0.1)));
    zReplay.setAttribute("x", X(kOn)); zReplay.setAttribute("width", Math.max(0, ml + pw - X(kOn)));
    tBlend.setAttribute("x", (X(0.1) + X(kBl)) / 2);
    tTrans.setAttribute("x", (X(kBl) + X(kOn)) / 2);
    tReplay.setAttribute("x", (X(kOn) + ml + pw) / 2);
    tBlend.style.display = X(kBl) - X(0.1) > 70 ? "" : "none";
    tTrans.style.display = X(kOn) - X(kBl) > 80 ? "" : "none";
    onsetLine.setAttribute("x1", X(kOn)); onsetLine.setAttribute("x2", X(kOn));
    let path = "";
    for (let i = 0; i <= 140; i++) {
      const k = Math.pow(10, KMIN + ((KMAX - KMIN) * i) / 140);
      path += (i ? "L" : "M") + X(k).toFixed(1) + " " + Y(TR.essCurve(M, k)).toFixed(1);
    }
    curve.setAttribute("d", path);
    const cx = X(Math.min(Math.max(kappa, 0.1), 20000)), cy = Y(Math.min(ess, M));
    dot.setAttribute("cx", cx); dot.setAttribute("cy", cy);
    dotRing.setAttribute("cx", cx); dotRing.setAttribute("cy", cy);
    const left = cx > ml + pw - 110;
    dotLab.setAttribute("x", left ? cx - 16 : cx + 16);
    dotLab.setAttribute("y", cy - 14 > mt + 30 ? cy - 14 : cy + 26);
    dotLab.setAttribute("text-anchor", left ? "end" : "start");

    // verdict
    let cls, txt;
    if (ess <= 1.3 || srcShare > 0.9) { cls = "replay"; txt = "Replay — one memory takes the vote"; }
    else if (ess >= 0.5 * M) { cls = "blend"; txt = "Blending — nearly everyone votes"; }
    else { cls = "mid"; txt = "In between — a few memories share"; }
    verdict.className = "verdict " + cls;
    verdict.textContent = txt;

    // bars: top BARS weights
    const idx = Array.from({ length: Math.min(M, 400) }, (_, i) => i);
    // for large M, the biggest weights are found by a full scan
    let order = [];
    if (M <= 400) order = idx.sort((a, b) => w[b] - w[a]);
    else {
      const top = [];
      for (let j = 0; j < M; j++) {
        if (top.length < BARS || w[j] > w[top[top.length - 1]]) {
          top.push(j); top.sort((a, b) => w[b] - w[a]);
          if (top.length > BARS) top.pop();
        }
      }
      order = top;
    }
    let shown = 0;
    for (let i = 0; i < BARS; i++) {
      const r = rows[i];
      if (i < order.length) {
        const j = order[i], share = w[j] / tot; shown += share;
        r.lab.textContent = i === 0 ? "top memory" : "#" + (i + 1);
        r.r.setAttribute("width", Math.max(1.5, share * 170));
        r.r.setAttribute("fill", j === 0 ? "var(--orange)" : "var(--blue)");
        r.pct.textContent = share >= 0.1 ? Math.round(share * 100) + "%" : share >= 0.001 ? (share * 100).toFixed(1) + "%" : "<0.1%";
        r.r.style.display = r.lab.style.display = r.pct.style.display = "";
      } else r.r.style.display = r.lab.style.display = r.pct.style.display = "none";
    }
    const rest = rows[BARS];
    const restShare = Math.max(0, 1 - shown);
    if (M > BARS) {
      rest.lab.textContent = "all others";
      rest.r.setAttribute("width", Math.max(1.5, restShare * 170));
      rest.r.setAttribute("fill", "var(--muted)");
      rest.pct.textContent = restShare >= 0.1 ? Math.round(restShare * 100) + "%" : restShare >= 0.001 ? (restShare * 100).toFixed(1) + "%" : "<0.1%";
      rest.r.style.display = rest.lab.style.display = rest.pct.style.display = "";
    } else rest.r.style.display = rest.lab.style.display = rest.pct.style.display = "none";
  }

  // animated "stories"
  let tween = null;
  const play = (target, from, to, dur, setup) => {
    if (tween) cancelAnimationFrame(tween.raf);
    if (setup) setup();
    const t0 = performance.now();
    const step = (t) => {
      const u = Math.min(1, (t - t0) / dur), e = u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
      target.value = from + (to - from) * (TR.reduced ? 1 : e);
      update();
      if (u < 1) tween.raf = requestAnimationFrame(step);
    };
    tween = { raf: requestAnimationFrame(step) };
  };
  const setVal = (el, v) => (el.value = v);
  const posOf = (v, min, max) => Math.round((1000 * Math.log(v / min)) / Math.log(max / min));
  $("kp-play-d").addEventListener("click", () => {
    play(sD, 0, 1000, 6500, () => { setVal(sM, posOf(1000, 10, 10000)); setVal(sS, posOf(2, 0.05, 50)); });
  });
  $("kp-play-M").addEventListener("click", () => {
    play(sM, 0, 1000, 6500, () => { setVal(sD, posOf(28, 2, 512)); setVal(sS, posOf(1, 0.05, 50)); });
  });
  $("kp-play-s").addEventListener("click", () => {
    play(sS, 1000, 0, 6500, () => { setVal(sM, posOf(1000, 10, 10000)); setVal(sD, posOf(16, 2, 512)); });
  });
  [sM, sD, sS].forEach((s) => s.addEventListener("input", () => { if (tween) cancelAnimationFrame(tween.raf); update(); }));

  sM.value = posOf(1000, 10, 10000);
  sD.value = posOf(16, 2, 512);
  sS.value = posOf(2.5, 0.05, 50);
  update();
})();
