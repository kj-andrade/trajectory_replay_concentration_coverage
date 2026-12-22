/* Figure 7 — in high dimensions, memories become almost equally far apart.
   Random points stand in for stored memories. For two such points the squared distance, divided by its
   typical value, has relative spread sqrt(2/d): it shrinks like d^(-1/2). This is why the idealised
   "every other memory is the same distance away" picture (Figure 3) is a good description. */
(function () {
  const svg = document.getElementById("dist-svg");
  if (!svg) return;
  const $ = (id) => document.getElementById(id);
  const W = 700, H = 300;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const mk = (tag, a, p) => TR.svg(tag, a, p || svg);

  // ---- data: 60 random memories in up to 2000 dimensions; snapshots on a log grid of d ----
  const N = 60, DMAX = 2000, STEPS = 60;
  const NP = (N * (N - 1)) / 2;
  const ds = [];
  for (let i = 0; i <= STEPS; i++) ds.push(Math.round(2 * Math.pow(DMAX / 2, i / STEPS)));
  const rnd = TR.rng(7);
  const X = new Float32Array(N * DMAX);
  for (let i = 0; i < X.length; i++) X[i] = TR.normal(rnd);
  const acc = new Float64Array(NP);
  const pi = new Uint16Array(NP), pj = new Uint16Array(NP);
  { let k = 0; for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { pi[k] = i; pj[k] = j; k++; } }
  const snaps = [], spread = [];
  let done = 0;
  ds.forEach((d) => {
    for (let c = done; c < d; c++) for (let k = 0; k < NP; k++) { const t = X[pi[k] * DMAX + c] - X[pj[k] * DMAX + c]; acc[k] += t * t; }
    done = d;
    const s = new Float32Array(NP);
    let m = 0, m2 = 0;
    for (let k = 0; k < NP; k++) { const v = acc[k] / (2 * d); s[k] = v; m += v; m2 += v * v; }
    m /= NP; m2 /= NP;
    snaps.push(s); spread.push(Math.sqrt(Math.max(0, m2 - m * m)));
  });

  // ---- left: histogram ----
  const hx0 = 52, hx1 = 410, hy0 = 52, hy1 = 244;
  const XMAX = 2, NB = 50;
  const bx = (v) => hx0 + (v / XMAX) * (hx1 - hx0);
  mk("text", { x: hx0, y: 22, class: "big" }).textContent = "How far apart are two memories?";
  mk("text", { x: hx0, y: 40, fill: "var(--muted)" }).textContent = "each bar: how many pairs of memories have this separation";
  mk("line", { x1: hx0, x2: hx1, y1: hy1, y2: hy1, stroke: "#666" });
  [0, 0.5, 1, 1.5, 2].forEach((v) => {
    mk("line", { x1: bx(v), x2: bx(v), y1: hy1, y2: hy1 + 4, stroke: "#666" });
    mk("text", { x: bx(v), y: hy1 + 19, "text-anchor": "middle", fill: "var(--muted)" }).textContent = v === 2 ? "2+" : v;
  });
  mk("text", { x: (hx0 + hx1) / 2, y: hy1 + 40, "text-anchor": "middle", class: "big" }).textContent = "separation, relative to the typical one";
  const bars = mk("g");
  const typ = mk("line", { x1: bx(1), x2: bx(1), y1: hy0 - 4, y2: hy1, stroke: "var(--orange-ink)", "stroke-dasharray": "5 4", "stroke-width": 1.6 });
  mk("text", { x: bx(1) + 5, y: hy0 + 6, fill: "var(--orange-ink)", class: "halo" }).textContent = "typical";

  // ---- right: spread vs dimension, log-log ----
  const rx0 = 480, rx1 = 676, ry0 = 52, ry1 = 244;
  const LX = (d) => rx0 + ((Math.log10(d) - Math.log10(2)) / (Math.log10(2000) - Math.log10(2))) * (rx1 - rx0);
  const YMIN = 0.02, YMAX = 1.4;
  const LY = (s) => ry1 - ((Math.log10(Math.max(s, YMIN)) - Math.log10(YMIN)) / (Math.log10(YMAX) - Math.log10(YMIN))) * (ry1 - ry0);
  mk("text", { x: rx0 - 8, y: 22, class: "big" }).textContent = "Spread, as dimension grows";
  mk("text", { x: rx0 - 8, y: 40, fill: "var(--muted)" }).textContent = "both axes log scale";
  mk("rect", { x: rx0, y: ry0, width: rx1 - rx0, height: ry1 - ry0, fill: "none", stroke: "#999" });
  [10, 100, 1000].forEach((d) => {
    mk("line", { x1: LX(d), x2: LX(d), y1: ry0, y2: ry1, stroke: "var(--line)" });
    mk("text", { x: LX(d), y: ry1 + 19, "text-anchor": "middle", fill: "var(--muted)" }).textContent = d >= 1000 ? "1k" : d;
  });
  [0.03, 0.1, 0.3, 1].forEach((s) => {
    mk("line", { x1: rx0, x2: rx1, y1: LY(s), y2: LY(s), stroke: "var(--line)" });
    mk("text", { x: rx0 - 6, y: LY(s) + 4.5, "text-anchor": "end", fill: "var(--muted)" }).textContent = Math.round(s * 100) + "%";
  });
  mk("text", { x: (rx0 + rx1) / 2, y: ry1 + 40, "text-anchor": "middle", class: "big" }).textContent = "dimension d";
  let line = "";
  for (let i = 0; i <= 40; i++) { const d = 2 * Math.pow(1000, i / 40); line += (i ? "L" : "M") + LX(d).toFixed(1) + " " + LY(Math.sqrt(2 / d)).toFixed(1); }
  mk("path", { d: line, fill: "none", stroke: "var(--red)", "stroke-width": 2, "stroke-dasharray": "6 4" });
  mk("text", { x: rx1 - 4, y: LY(Math.sqrt(2 / 90)) - 8, "text-anchor": "end", fill: "var(--red)", class: "halo" }).textContent = "predicted: ∝ 1/√d";
  spread.forEach((s, i) => mk("circle", { cx: LX(ds[i]), cy: LY(s), r: 2.6, fill: "var(--blue)", "fill-opacity": 0.45 }));
  const cur = mk("circle", { r: 6.5, fill: "var(--orange)", stroke: "#000", "stroke-width": 1.6 });

  // ---- interaction ----
  const slider = $("dist-d"), out = $("dist-d-out"), spOut = $("dist-spread"), verdict = $("dist-verdict");
  function draw(i) {
    const s = snaps[i], d = ds[i];
    const counts = new Array(NB).fill(0);
    for (let k = 0; k < NP; k++) counts[Math.min(NB - 1, Math.floor((s[k] / XMAX) * NB))]++;
    const mx = Math.max(...counts);
    bars.textContent = "";
    const bw = (hx1 - hx0) / NB;
    counts.forEach((c, b) => {
      if (!c) return;
      const h = (c / mx) * (hy1 - hy0 - 6);
      mk("rect", { x: hx0 + b * bw + 0.5, y: hy1 - h, width: bw - 1, height: h, fill: "var(--blue)" }, bars);
    });
    cur.setAttribute("cx", LX(d)); cur.setAttribute("cy", LY(spread[i]));
    out.textContent = d;
    spOut.textContent = "±" + (spread[i] * 100).toFixed(spread[i] < 0.1 ? 1 : 0) + "%";
    const sp = spread[i];
    let cls, txt;
    if (sp > 0.45) { cls = "replay"; txt = "Very uneven: some memories are much closer than others"; }
    else if (sp > 0.15) { cls = "mid"; txt = "Distances are bunching together"; }
    else { cls = "blend"; txt = "Nearly every pair is about the same distance apart"; }
    verdict.className = "verdict " + cls; verdict.textContent = txt;
  }
  slider.max = STEPS; slider.value = 22;
  slider.addEventListener("input", () => { stop(); draw(+slider.value); });
  draw(+slider.value);

  let raf = 0;
  function stop() { if (raf) cancelAnimationFrame(raf); raf = 0; }
  const play = $("dist-play");
  play.addEventListener("click", () => {
    stop();
    if (TR.reduced) { slider.value = STEPS; draw(STEPS); return; }
    slider.value = 0; draw(0);
    let t0 = null;                                   // real elapsed time, so a slow frame rate can't stall the sweep
    const tick = (t) => {
      if (t0 === null) t0 = t;
      const i = Math.max(0, Math.min(STEPS, Math.floor(((t - t0) / 1000) * 9)));
      slider.value = i; draw(i);
      raf = i < STEPS ? requestAnimationFrame(tick) : 0;
    };
    raf = requestAnimationFrame(tick);
  });
  document.querySelectorAll("#dist-chips .chip[data-d]").forEach((b) => b.addEventListener("click", () => {
    stop();
    const want = +b.dataset.d;
    let best = 0;
    ds.forEach((d, i) => { if (Math.abs(Math.log(d / want)) < Math.abs(Math.log(ds[best] / want))) best = i; });
    slider.value = best; draw(best);
  }));
})();
