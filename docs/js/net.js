/* Figure 10 — trained networks only partly follow the ideal model (paper Finding 4, 1-D toy).
   30 stored states, each with a slightly noisy stored answer. The "ideal model" is the kernel average
   (a weighted vote). The "network" is a one-hidden-layer ReLU network trained live with Adam. A wide network
   fits the stored (noisy) answers closely, which is replay-like copying. A narrow one smooths them out.
   A weighted vote can't leave the range of the stored answers; a network can (for better or worse).
   Nothing is pre-computed: the network really is training in your browser. */
(function () {
  const svg = document.getElementById("net-svg");
  if (!svg) return;
  const $ = (id) => document.getElementById(id);
  const W = 700, H = 340;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const mk = (tag, a, p) => TR.svg(tag, a, p || svg);
  const PURPLE = "var(--purple)";

  // ---- plot frame ----
  const x0 = 56, x1 = 684, y0 = 36, y1 = 296, XMIN = -5, XMAX = 5, YMAX = 4;
  const gx = (x) => x0 + ((x - XMIN) / (XMAX - XMIN)) * (x1 - x0);
  const gy = (y) => y1 - ((Math.max(-YMAX, Math.min(YMAX, y)) + YMAX) / (2 * YMAX)) * (y1 - y0);
  mk("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0, fill: "#fff", stroke: "#999" });
  mk("rect", { x: gx(-3), y: y0, width: gx(3) - gx(-3), height: y1 - y0, fill: "var(--blue)", "fill-opacity": 0.07 });
  [-4, -2, 0, 2, 4].forEach((v) => {
    mk("line", { x1: x0, x2: x1, y1: gy(v), y2: gy(v), stroke: "var(--line)" });
    mk("text", { x: x0 - 6, y: gy(v) + 4.5, "text-anchor": "end", fill: "var(--muted)" }).textContent = v;
    mk("line", { x1: gx(v), x2: gx(v), y1: y0, y2: y1, stroke: "var(--line)" });
    mk("text", { x: gx(v), y: y1 + 19, "text-anchor": "middle", fill: "var(--muted)" }).textContent = v;
  });
  mk("text", { x: (x0 + x1) / 2, y: y1 + 40, "text-anchor": "middle", class: "big" }).textContent = "state (where the system is)";
  mk("text", { transform: `translate(14 ${(y0 + y1) / 2}) rotate(-90)`, "text-anchor": "middle", class: "big" }).textContent = "arrow (which way it moves)";
  mk("text", { x: gx(0), y: y0 + 17, "text-anchor": "middle", fill: "var(--blue)", "font-weight": "bold" }).textContent = "memories live here";
  mk("text", { x: gx(-4), y: y0 + 17, "text-anchor": "middle", fill: "var(--muted)" }).textContent = "no memories";
  mk("text", { x: gx(4), y: y0 + 17, "text-anchor": "middle", fill: "var(--muted)" }).textContent = "no memories";
  const cp = mk("clipPath", { id: "net-clip" }); mk("rect", { x: x0, y: y0, width: x1 - x0, height: y1 - y0 }, cp);
  const g = mk("g", { "clip-path": "url(#net-clip)" });
  const truthP = mk("path", { fill: "none", stroke: "#000", "stroke-width": 1.8, "stroke-dasharray": "2 4", "stroke-linecap": "round" }, g);
  const kernP = mk("path", { fill: "none", stroke: "var(--green)", "stroke-width": 3.4, "stroke-linejoin": "round" }, g);
  const netP = mk("path", { fill: "none", stroke: PURPLE, "stroke-width": 3.4, "stroke-linejoin": "round" }, g);
  const dotG = mk("g", {}, g);

  // ---- data ----
  const M = 30, NOISE = 0.45;
  const truth = (x) => 0.6 * x + 0.5 * Math.sin(2 * x);
  let drawSeed = 0, xs = [], ys = [];
  function drawData() {
    const r = TR.rng(drawSeed * 77 + 11);
    xs = Array.from({ length: M }, () => -3 + 6 * r()).sort((a, b) => a - b);
    ys = xs.map((x) => truth(x) + NOISE * TR.normal(r));
    dotG.textContent = "";
    xs.forEach((x, j) => mk("circle", { cx: gx(x), cy: gy(ys[j]), r: 4.6, fill: "var(--blue)", stroke: "#fff", "stroke-width": 1.2 }, dotG));
  }
  const NG = 220;
  const grid = Array.from({ length: NG }, (_, i) => XMIN + ((XMAX - XMIN) * i) / (NG - 1));
  const path = (f) => grid.map((x, i) => (i ? "L" : "M") + gx(x).toFixed(1) + " " + gy(f[i]).toFixed(1)).join("");
  truthP.setAttribute("d", path(grid.map(truth)));

  // ---- ideal model: kernel average ----
  let kern = new Float64Array(NG), sigma = 0.3;
  function kernelAt(x) {
    let m = Infinity;
    for (let j = 0; j < M; j++) { const d = (x - xs[j]) ** 2; if (d < m) m = d; }
    let s = 0, a = 0;
    for (let j = 0; j < M; j++) { const w = Math.exp(-((x - xs[j]) ** 2 - m) / (2 * sigma * sigma)); s += w; a += w * ys[j]; }
    return a / s;
  }

  // ---- network: 1 hidden ReLU layer, Adam ----
  const WIDTHS = [4, 8, 16, 32, 64, 128, 256];
  let wd = 16, w1, b1, w2, b2, m1, v1, mb1, vb1, m2, v2, mb2, vb2, tAdam, hs, g1, gb1, g2;
  function initNet() {
    const r = TR.rng(1000 + drawSeed * 31 + wd);
    w1 = new Float64Array(wd).map(() => TR.normal(r));
    b1 = new Float64Array(wd).map(() => -3 + 6 * r());
    w2 = new Float64Array(wd).map(() => TR.normal(r) / Math.sqrt(wd));
    b2 = 0;
    m1 = new Float64Array(wd); v1 = new Float64Array(wd); mb1 = new Float64Array(wd); vb1 = new Float64Array(wd);
    m2 = new Float64Array(wd); v2 = new Float64Array(wd); mb2 = 0; vb2 = 0; tAdam = 0;
    hs = new Float64Array(wd); g1 = new Float64Array(wd); gb1 = new Float64Array(wd); g2 = new Float64Array(wd);
    steps = 0;
  }
  const LR = 0.01, B1 = 0.9, B2 = 0.999;
  function adam(p, gr, m, v, i, c1, c2) {
    m[i] = B1 * m[i] + (1 - B1) * gr; v[i] = B2 * v[i] + (1 - B2) * gr * gr;
    p[i] -= (LR * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + 1e-8);
  }
  function step() {
    g1.fill(0); gb1.fill(0); g2.fill(0);
    let gb2 = 0;
    for (let j = 0; j < M; j++) {
      const x = xs[j];
      let out = b2;
      for (let i = 0; i < wd; i++) { const pre = w1[i] * x + b1[i]; const h = pre > 0 ? pre : 0; hs[i] = h; out += h * w2[i]; }
      const e = (2 * (out - ys[j])) / M;
      gb2 += e;
      for (let i = 0; i < wd; i++) {
        g2[i] += e * hs[i];
        if (hs[i] > 0) { const d = e * w2[i]; g1[i] += d * x; gb1[i] += d; }
      }
    }
    tAdam++;
    const c1 = 1 - Math.pow(B1, tAdam), c2 = 1 - Math.pow(B2, tAdam);
    for (let i = 0; i < wd; i++) { adam(w1, g1[i], m1, v1, i, c1, c2); adam(b1, gb1[i], mb1, vb1, i, c1, c2); adam(w2, g2[i], m2, v2, i, c1, c2); }
    mb2 = B1 * mb2 + (1 - B1) * gb2; vb2 = B2 * vb2 + (1 - B2) * gb2 * gb2;
    b2 -= (LR * (mb2 / c1)) / (Math.sqrt(vb2 / c2) + 1e-8);
  }
  function netAt(x) {
    let out = b2;
    for (let i = 0; i < wd; i++) { const pre = w1[i] * x + b1[i]; if (pre > 0) out += pre * w2[i]; }
    return out;
  }

  // ---- stats ----
  const rms = (f, pts, ref) => Math.sqrt(pts.reduce((s, x, i) => s + (f(x) - (ref ? ref[i] : truth(x))) ** 2, 0) / pts.length);
  const inPts = Array.from({ length: 120 }, (_, i) => -3 + (6 * i) / 119);
  const outPts = [...Array.from({ length: 30 }, (_, i) => -5 + (1.8 * i) / 29), ...Array.from({ length: 30 }, (_, i) => 3.2 + (1.8 * i) / 29)];
  function stats() {
    const kf = kernelAt, nf = netAt;
    const row = (f, p) => {
      $("net-" + p + "-gap").textContent = rms(f, xs, ys).toFixed(2);
      $("net-" + p + "-in").textContent = rms(f, inPts).toFixed(2);
      $("net-" + p + "-out").textContent = rms(f, outPts).toFixed(2);
    };
    row(kf, "k"); row(nf, "n");
  }
  function drawNet() {
    netP.setAttribute("d", path(grid.map(netAt)));
    $("net-steps").textContent = steps;
    stats();
  }
  function drawKernel() {
    for (let i = 0; i < NG; i++) kern[i] = kernelAt(grid[i]);
    kernP.setAttribute("d", path(kern));
    stats();
  }

  // ---- control ----
  let steps = 0, training = false, started = false;
  const MAXSTEPS = 4000, PER_FRAME = 20;
  const status = $("net-status"), toggle = $("net-train");
  function setTraining(on) {
    training = on;
    toggle.textContent = on ? "Pause" : steps >= MAXSTEPS ? "Train again" : "Train";
    status.textContent = on ? "training…" : steps >= MAXSTEPS ? "finished" : steps ? "paused" : "not started";
  }
  function restart(run) { initNet(); drawNet(); setTraining(!!run); }
  TR.loop(svg, () => {
    if (!training) return;
    for (let k = 0; k < PER_FRAME; k++) step();
    steps += PER_FRAME;
    drawNet();
    if (steps >= MAXSTEPS) setTraining(false);
  });

  const wS = $("net-w"), wOut = $("net-w-out"), sS = $("net-sigma"), sOut = $("net-sigma-out");
  wS.addEventListener("input", () => { wd = WIDTHS[+wS.value]; wOut.textContent = wd + " hidden units"; started = true; restart(true); });
  sS.addEventListener("input", () => { sigma = 0.05 * Math.pow(2 / 0.05, +sS.value / 1000); sOut.textContent = sigma < 0.12 ? "sharp" : sigma < 0.6 ? "medium" : "blurry"; drawKernel(); });
  toggle.addEventListener("click", () => { started = true; if (steps >= MAXSTEPS) restart(true); else setTraining(!training); });
  $("net-reset").addEventListener("click", () => { started = true; restart(true); });
  $("net-redraw").addEventListener("click", () => { drawSeed++; drawData(); drawKernel(); started = true; restart(true); });

  wS.value = WIDTHS.indexOf(wd); wOut.textContent = wd + " hidden units";
  sS.value = 1000 * Math.log(sigma / 0.05) / Math.log(2 / 0.05); sOut.textContent = "medium";
  drawData(); initNet(); drawKernel(); drawNet(); setTraining(false);
  TR.whenVisible(svg, (vis) => { if (vis && !started) { started = true; setTraining(true); } });
})();
