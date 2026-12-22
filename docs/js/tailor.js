/* Figure 9 — plain vs tailored blur (paper Finding 3, idealised 2-D toy).
   300 memories lie in a long thin band. "Plain" blur is a circle; "tailored" blur is an ellipse stretched along
   the band (the covariance of the memories). At the SAME WIDTH ACROSS THE BAND the tailored one reaches many more memories,
   i.e. it is less concentrated. At the SAME NUMBER OF VOTERS the two give similar errors when the true flow
   changes slowly along the band; when it changes fast they separate. Nothing here is tuned to hide that. */
(function () {
  const svg = document.getElementById("tail-svg");
  if (!svg) return;
  const $ = (id) => document.getElementById(id);
  const W = 720, H = 530;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const mk = (tag, a, p) => TR.svg(tag, a, p || svg);
  const GRAY = "#4a4a4a", PURPLE = "var(--purple)";

  // ---- data ----
  const M = 300, NQ = 60, ANG = 0.6, NOISE = 0.4;
  const C = Math.cos(ANG), Sn = Math.sin(ANG);
  let seed = 1, fr = 0.15;
  let X, U, Si, sqrtDet, ell, QS, QT;
  const along = (p) => C * p[0] + Sn * p[1], perp = (p) => -Sn * p[0] + C * p[1];
  const truth = (p) => [Math.cos(fr * along(p)), Math.sin(fr * along(p)) + 0.3 * perp(p)];

  function build() {
    const rnd = TR.rng(seed * 101 + 5);
    const pt = () => { const a = TR.normal(rnd) * 6, b = TR.normal(rnd); return [C * a - Sn * b, Sn * a + C * b]; };
    X = Array.from({ length: M }, pt);
    QS = Array.from({ length: NQ }, pt);
    U = X.map((p) => { const t = truth(p); return [t[0] + NOISE * TR.normal(rnd), t[1] + NOISE * TR.normal(rnd)]; });
    let mx = 0, my = 0;
    X.forEach((p) => { mx += p[0]; my += p[1]; }); mx /= M; my /= M;
    let a = 0, b = 0, c = 0;
    X.forEach((p) => { const dx = p[0] - mx, dy = p[1] - my; a += dx * dx; b += dx * dy; c += dy * dy; });
    a /= M - 1; b /= M - 1; c /= M - 1;
    const det = a * c - b * b;
    Si = [c / det, -b / det, a / det];             // inverse covariance: [00, 01, 11]
    sqrtDet = Math.sqrt(det);
    const tr = a + c, disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
    const l1 = tr / 2 + disc, l2 = tr / 2 - disc;
    ell = { s1: Math.sqrt(l1), s2: Math.sqrt(l2), ang: (Math.atan2(l1 - a, b) * 180) / Math.PI };
    if (Math.abs(b) < 1e-9) ell.ang = a >= c ? 0 : 90;
    computeCurves();
  }

  // weights at query q with blur s; kind "p" (plain, area-matched) or "t" (tailored)
  const wbuf = [new Float64Array(M), new Float64Array(M)];
  function kern(q, s, kind, wi) {
    const d2 = wbuf[wi];
    let m = Infinity;
    for (let j = 0; j < M; j++) {
      const dx = X[j][0] - q[0], dy = X[j][1] - q[1];
      const v = kind === "t" ? dx * dx * Si[0] + 2 * dx * dy * Si[1] + dy * dy * Si[2] : (dx * dx + dy * dy) / (ell.s2 * ell.s2);
      d2[j] = v; if (v < m) m = v;
    }
    let sum = 0, sq = 0, px = 0, py = 0;
    for (let j = 0; j < M; j++) {
      const a = Math.exp(-(d2[j] - m) / (2 * s * s));
      d2[j] = a; sum += a; sq += a * a; px += a * U[j][0]; py += a * U[j][1];
    }
    return { ess: (sum * sum) / sq, p: [px / sum, py / sum], sum };
  }
  const errAt = (q, r) => { const t = truth(q); return Math.hypot(r.p[0] - t[0], r.p[1] - t[1]); };
  const median = (a) => { const b = a.slice().sort((x, y) => x - y); return b[b.length >> 1]; };

  // typical (median over NQ queries) ESS and error on a log grid of blur sizes
  const NS = 36, LS0 = -2, LS1 = 1.3;
  const sGrid = Array.from({ length: NS }, (_, i) => Math.pow(10, LS0 + ((LS1 - LS0) * i) / (NS - 1)));
  let curves;
  function computeCurves() {
    curves = { p: { ess: [], err: [] }, t: { ess: [], err: [] } };
    ["p", "t"].forEach((kind) => sGrid.forEach((s) => {
      const es = [], er = [];
      for (let k = 0; k < NQ; k++) { const r = kern(QS[k], s, kind, 0); es.push(r.ess); er.push(errAt(QS[k], r)); }
      curves[kind].ess.push(median(es)); curves[kind].err.push(median(er));
    }));
  }
  function interp(xs, ys, x) {                    // xs increasing; linear in log x
    if (x <= xs[0]) return ys[0];
    for (let i = 1; i < xs.length; i++) if (x <= xs[i]) { const t = (Math.log(x) - Math.log(xs[i - 1])) / (Math.log(xs[i]) - Math.log(xs[i - 1]) || 1); return ys[i - 1] + t * (ys[i] - ys[i - 1]); }
    return ys[ys.length - 1];
  }
  function solveS(q, target, kind) {              // blur size giving `target` voters at this query
    let lo = -3, hi = 2;
    for (let i = 0; i < 28; i++) { const mid = (lo + hi) / 2; if (kern(q, Math.pow(10, mid), kind, 0).ess < target) lo = mid; else hi = mid; }
    return Math.pow(10, (lo + hi) / 2);
  }

  build();                                        // data and curves must exist before the panels are drawn

  // ---- layout ----
  const PW = 340, PH = 220, PY = 58, SC = 10, PX = [10, 370];
  const wx = (p, i) => PX[i] + PW / 2 + p[0] * SC, wy = (p) => PY + PH / 2 - p[1] * SC;
  const titles = ["Plain blur: the same in every direction", "Tailored blur: stretched along the memories"];
  const panels = [0, 1].map((i) => {
    mk("text", { x: PX[i], y: 20, class: "big" }).textContent = titles[i];
    const sub = mk("text", { x: PX[i], y: 38, fill: "var(--muted)" });
    const cpid = "tail-clip" + i;
    mk("rect", { x: PX[i], y: PY, width: PW, height: PH, fill: "#fafafa", stroke: "#999" });
    const cp = mk("clipPath", { id: cpid }); mk("rect", { x: PX[i], y: PY, width: PW, height: PH }, cp);
    const g = mk("g", { "clip-path": `url(#${cpid})` });
    const dots = X.map(() => mk("circle", { fill: "var(--blue)" }, g));
    const zone = mk("ellipse", { fill: "var(--orange)", "fill-opacity": 0.1, stroke: "var(--orange)", "stroke-width": 2.2, "stroke-dasharray": "6 5" }, g);
    const handle = mk("g", { tabindex: 0, role: "slider", "aria-label": "Query point: drag me, or use the arrow keys", style: "cursor:grab;touch-action:none" });
    mk("circle", { r: 16, fill: "transparent" }, handle);
    mk("circle", { r: 5.5, fill: "var(--orange)", stroke: "#000", "stroke-width": 1.8 }, handle);
    return { sub, dots, zone, handle };
  });
  // chart
  const cx0 = 84, cx1 = 660, cy0 = 336, cy1 = 462, YM = 0.8;
  const cyy = (e) => cy1 - (Math.min(e, YM) / YM) * (cy1 - cy0);
  mk("text", { x: cx0 - 74, y: 312, class: "big" }).textContent = "Typical error, over 60 queries";
  mk("rect", { x: cx0, y: cy0, width: cx1 - cx0, height: cy1 - cy0, fill: "#fff", stroke: "#999" });
  [0, 0.2, 0.4, 0.6, 0.8].forEach((e) => {
    mk("line", { x1: cx0, x2: cx1, y1: cyy(e), y2: cyy(e), stroke: "var(--line)" });
    mk("text", { x: cx0 - 6, y: cyy(e) + 4.5, "text-anchor": "end", fill: "var(--muted)" }).textContent = e.toFixed(1);
  });
  const tickG = mk("g");
  const xlab = mk("text", { x: (cx0 + cx1) / 2, y: cy1 + 44, "text-anchor": "middle", class: "big" });
  const cg = mk("g"), pathP = mk("path", { fill: "none", stroke: GRAY, "stroke-width": 3.2, "stroke-linejoin": "round" }, cg), pathT = mk("path", { fill: "none", stroke: PURPLE, "stroke-width": 3.2, "stroke-linejoin": "round" }, cg);
  const markP = mk("circle", { r: 6.5, fill: GRAY, stroke: "#fff", "stroke-width": 2 }, cg), markT = mk("circle", { r: 6.5, fill: "#b0497f", stroke: "#fff", "stroke-width": 2 }, cg);

  // ---- state & drawing ----
  let mode = "area", v = 520, q = [3 * C - 0.2 * Sn, 3 * Sn + 0.2 * C];
  let touched = false;
  const slider = $("tail-v"), sOut = $("tail-v-out");
  const xRange = () => (mode === "voters" ? [0, Math.log10(300)] : [LS0, LS1]);
  const xOf = (val) => { const r = xRange(); return cx0 + ((Math.log10(val) - r[0]) / (r[1] - r[0])) * (cx1 - cx0); };
  function drawAxes() {
    tickG.textContent = "";
    const ticks = mode === "voters" ? [1, 3, 10, 30, 100, 300] : [0.01, 0.1, 1, 10];
    ticks.forEach((t) => {
      mk("line", { x1: xOf(t), x2: xOf(t), y1: cy0, y2: cy1, stroke: "var(--line)" }, tickG);
      mk("text", { x: xOf(t), y: cy1 + 19, "text-anchor": "middle", fill: "var(--muted)" }, tickG).textContent = t;
    });
    xlab.textContent = mode === "voters" ? "number of memories effectively voting (concentration)  →" : "blur size (same width across the band for both shapes)  →";
  }
  function curvePath(kind) {
    return curves[kind].err.map((e, i) => {
      const xv = mode === "voters" ? Math.max(1, curves[kind].ess[i]) : sGrid[i];
      return (i ? "L" : "M") + xOf(xv).toFixed(1) + " " + cyy(e).toFixed(1);
    }).join("");
  }
  function currentS() {                            // blur size for each kind at the query
    if (mode === "area") { const s = Math.pow(10, LS0 + ((LS1 - LS0) * 0.9 * v) / 1000 + 0.0); return { p: s, t: s }; }
    const target = 1.5 * Math.pow(100 / 1.5, v / 1000);
    return { p: solveS(q, target, "p"), t: solveS(q, target, "t"), target };
  }
  function draw() {
    drawAxes();
    pathP.setAttribute("d", curvePath("p")); pathT.setAttribute("d", curvePath("t"));
    const S = currentS();
    // per-panel illustration at the query
    [["p", 0], ["t", 1]].forEach(([kind, i]) => {
      const r = kern(q, S[kind], kind, i);
      const w = wbuf[i];
      let mx = 0; for (let j = 0; j < M; j++) if (w[j] > mx) mx = w[j];
      panels[i].dots.forEach((c, j) => {
        const rel = w[j] / mx;
        c.setAttribute("cx", wx(X[j], i)); c.setAttribute("cy", wy(X[j]));
        c.setAttribute("r", (1.7 + 7 * Math.sqrt(rel)).toFixed(2)); c.setAttribute("fill-opacity", (0.22 + 0.78 * rel).toFixed(2));
      });
      const z = panels[i].zone;
      z.setAttribute("cx", wx(q, i)); z.setAttribute("cy", wy(q));
      if (kind === "p") { const rr = 2 * S.p * ell.s2 * SC; z.setAttribute("rx", rr); z.setAttribute("ry", rr); z.removeAttribute("transform"); }
      else { z.setAttribute("rx", 2 * S.t * ell.s1 * SC); z.setAttribute("ry", 2 * S.t * ell.s2 * SC); z.setAttribute("transform", `rotate(${-ell.ang} ${wx(q, i)} ${wy(q)})`); }
      panels[i].handle.setAttribute("transform", `translate(${wx(q, i)} ${wy(q)})`);
      panels[i].sub.textContent = `${r.ess.toFixed(1)} memories voting here · error at this point ${errAt(q, r).toFixed(2)}`;
    });
    // typical values read off the curves
    let ep, et, vp, vt, xP, xT;
    if (mode === "area") {
      const s = S.p;
      vp = interp(sGrid, curves.p.ess, s); vt = interp(sGrid, curves.t.ess, s);
      ep = interp(sGrid, curves.p.err, s); et = interp(sGrid, curves.t.err, s);
      xP = xT = xOf(s);
    } else {
      const tg = S.target;
      vp = vt = tg;
      ep = interp(curves.p.ess.map((e) => Math.max(1, e)), curves.p.err, tg); et = interp(curves.t.ess.map((e) => Math.max(1, e)), curves.t.err, tg);
      xP = xT = xOf(tg);
    }
    markP.setAttribute("cx", xP); markP.setAttribute("cy", cyy(ep)); markT.setAttribute("cx", xT); markT.setAttribute("cy", cyy(et));
    $("tail-vp").textContent = vp.toFixed(vp < 10 ? 1 : 0); $("tail-vt").textContent = vt.toFixed(vt < 10 ? 1 : 0);
    $("tail-ep").textContent = ep.toFixed(2); $("tail-et").textContent = et.toFixed(2);
    const ratio = et / ep;
    const vd = $("tail-verdict");
    if (mode === "area") { vd.className = "verdict mid"; vd.textContent = "Same width across the band, but " + (vt / vp).toFixed(1) + "× as many memories vote under the tailored shape"; }
    else if (Math.abs(ratio - 1) <= 0.1) { vd.className = "verdict blend"; vd.textContent = "Same voters, errors within 10% of each other"; }
    else if (Math.abs(ratio - 1) <= 0.25) { vd.className = "verdict mid"; vd.textContent = "Same voters, errors differ by " + Math.round(Math.abs(ratio - 1) * 100) + "%"; }
    else { vd.className = "verdict replay"; vd.textContent = "Same voters, but errors differ by " + Math.round(Math.abs(ratio - 1) * 100) + "%"; }
    sOut.textContent = mode === "voters" ? S.target.toFixed(S.target < 10 ? 1 : 0) + " voters" : "blur size " + S.p.toFixed(S.p < 1 ? 2 : 1);
    $("tail-slabel").textContent = mode === "voters" ? "Number of voters:" : "Blur size:";
    document.querySelectorAll("#tail-chips .chip").forEach((c) => c.classList.toggle("on", c.dataset.m === mode));
  }

  function setMode(m) {
    if (m === mode) return;
    const S = currentS();
    if (m === "voters") {                           // keep the plain blur's typical voters
      const tg = Math.max(1.5, Math.min(100, interp(sGrid, curves.p.ess, S.p)));
      v = (1000 * Math.log(tg / 1.5)) / Math.log(100 / 1.5);
    } else {
      const tg = S.target;
      const s = interp(curves.p.ess.map((e) => Math.max(1, e)), sGrid, tg);
      v = (1000 * (Math.log10(s) - LS0)) / ((LS1 - LS0) * 0.9);
    }
    v = Math.max(0, Math.min(1000, v));
    mode = m; slider.value = v; draw();
  }
  const clampQ = (p) => [Math.max(-16, Math.min(16, p[0])), Math.max(-10, Math.min(10, p[1]))];
  panels.forEach((pn, i) => {
    TR.draggable(pn.handle, svg, (p) => { touched = true; q = clampQ([(p[0] - PX[i] - PW / 2) / SC, (PY + PH / 2 - p[1]) / SC]); draw(); });
    pn.handle.addEventListener("keydown", (e) => {
      const k = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
      if (!k) return;
      q = clampQ([q[0] + k[0], q[1] + k[1]]); touched = true; draw(); e.preventDefault();
    });
  });
  slider.addEventListener("input", () => { touched = true; v = +slider.value; draw(); });
  document.querySelectorAll("#tail-chips .chip").forEach((c) => c.addEventListener("click", () => { touched = true; setMode(c.dataset.m); }));
  const frS = $("tail-fr"), frOut = $("tail-fr-out");
  let pending = 0;
  const frLabel = () => (frOut.textContent = fr < 0.09 ? "slowly" : fr < 0.25 ? "moderately" : "quickly");
  frS.addEventListener("input", () => {
    touched = true; fr = 0.03 * Math.pow(0.5 / 0.03, +frS.value / 100); frLabel();
    if (!pending) pending = requestAnimationFrame(() => { pending = 0; build(); draw(); });
  });
  $("tail-redraw").addEventListener("click", () => { touched = true; seed++; build(); draw(); });
  frS.value = 100 * Math.log(0.15 / 0.03) / Math.log(0.5 / 0.03);
  frLabel(); slider.value = v; draw();
  let started = false;
  TR.whenVisible(svg, (vis) => {
    if (vis && !started) { started = true; setTimeout(() => { if (!touched) setMode("voters"); }, 3500); }
  });
})();
