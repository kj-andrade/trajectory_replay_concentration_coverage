/* Figure 5 — different dimensions, one curve. Idealised version of paper Fig. 2(a):
   plotted against sharpness (1/blur) the curves for each dimension d are staggered;
   plotted against kappa = d*V/sigma^2 they collapse onto one. */
(function () {
  const svg = document.getElementById("col-svg");
  if (!svg) return;
  const W = 640, H = 360, ml = 62, mr = 70, mt = 24, mb = 60;
  const pw = W - ml - mr, ph = H - mt - mb;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const mk = (tag, a, p) => TR.svg(tag, a, p || svg);
  const M = 1000, DS = [8, 16, 32, 64, 128, 256];
  const XMIN = -2.4, XMAX = 4.7;
  const X = (lx) => ml + ((lx - XMIN) / (XMAX - XMIN)) * pw;
  const Y = (e) => mt + ph - (Math.log10(Math.max(1, e)) / 3) * ph;

  const gridG = mk("g");
  [1, 10, 100, 1000].forEach((e) => {
    mk("line", { x1: ml, x2: ml + pw, y1: Y(e), y2: Y(e), stroke: "var(--line)" }, gridG);
    mk("text", { x: ml - 10, y: Y(e) + 4.5, "text-anchor": "end", "font-size": 13, fill: "var(--muted)" }, gridG).textContent = e;
  });
  mk("text", { transform: `translate(16 ${mt + ph / 2}) rotate(-90)`, "text-anchor": "middle", "font-size": 14, "font-weight": 600, fill: "var(--ink)" }).textContent = "memories effectively voting";

  const ticksA = mk("g"), ticksB = mk("g");
  [[-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"], [2, "100"]].forEach(([l, t]) => {
    mk("line", { x1: X(l), x2: X(l), y1: mt, y2: mt + ph, stroke: "var(--line)", "stroke-opacity": 0.6 }, ticksA);
    mk("text", { x: X(l), y: mt + ph + 20, "text-anchor": "middle", "font-size": 13, fill: "var(--muted)" }, ticksA).textContent = t;
  });
  [[-1, "0.1"], [0, "1"], [1, "10"], [2, "100"], [3, "1k"], [4, "10k"]].forEach(([l, t]) => {
    mk("line", { x1: X(l), x2: X(l), y1: mt, y2: mt + ph, stroke: "var(--line)", "stroke-opacity": 0.6 }, ticksB);
    mk("text", { x: X(l), y: mt + ph + 20, "text-anchor": "middle", "font-size": 13, fill: "var(--muted)" }, ticksB).textContent = t;
  });
  const xlA = mk("text", { x: ml + pw / 2, y: H - 14, "text-anchor": "middle", "font-size": 14, "font-weight": 600, fill: "var(--ink)" });
  xlA.textContent = "sharpness  (1 ÷ blur σ²)  →";
  xlA.setAttribute("class", "big");
  const xlB = mk("text", { x: ml + pw / 2, y: H - 14, "text-anchor": "middle", "font-size": 14, "font-weight": 600, fill: "var(--ink)" });
  xlB.textContent = "concentration  κ  →";
  xlB.setAttribute("class", "big");

  const blues = ["#a9d3ec", "#7fbbe0", "#4fa0d2", "#2584bd", "#0b68a1", "#064b75"];
  const darkBlues = ["#bfe2f7", "#95cdee", "#6bb7e3", "#4aa2d6", "#3a8fc4", "#2f7db0"];
  const paths = DS.map(() => mk("path", { fill: "none", "stroke-width": 3.4, "stroke-linecap": "round", "stroke-linejoin": "round" }));
  const legendHost = document.getElementById("col-legend");
  const labels = DS.map((d) => {
    const s = document.createElement("span");
    s.className = "lg";
    s.innerHTML = '<i></i>d = ' + d;
    legendHost.appendChild(s);
    return { sw: s.querySelector("i") };
  });

  const curves = DS.map((d) => {
    const pts = [];
    for (let i = 0; i <= 90; i++) {
      const ls2 = -2.2 + (i / 90) * 4.6; // log10 sigma^2
      const kappa = d / Math.pow(10, ls2);
      pts.push({ lsharp: -ls2, ess: TR.essCurve(M, kappa), ld: Math.log10(d) });
    }
    return pts;
  });

  const note = mk("text", { x: ml + pw - 6, y: mt + 22, "text-anchor": "end", "font-size": 14, "font-weight": 700, fill: "var(--ink)" });
  note.setAttribute("class", "halo");

  let t = 0, target = 0, raf = 0;
  function draw() {
    const dark = false; // the page is light-only
    const pal = dark ? darkBlues : blues;
    curves.forEach((pts, i) => {
      let d = "";
      pts.forEach((p, j) => {
        const lx = p.lsharp + t * p.ld;
        d += (j ? "L" : "M") + X(lx).toFixed(1) + " " + Y(p.ess).toFixed(1);
      });
      paths[i].setAttribute("d", d);
      paths[i].setAttribute("stroke", pal[i]);
      labels[i].sw.style.background = pal[i];
    });
    ticksA.style.opacity = 1 - t; xlA.style.opacity = 1 - t;
    ticksB.style.opacity = t; xlB.style.opacity = t;
    note.textContent = t > 0.85 ? "All six dimensions fall on one curve" : t < 0.15 ? "Each dimension has its own curve" : "";
  }
  let lastTs = 0;
  function step(ts) {                              // time-based, so the same speed at any frame rate
    const dtS = Math.min(0.25, lastTs ? (ts - lastTs) / 1000 : 0.016); lastTs = ts;
    const diff = target - t;
    if (Math.abs(diff) < 0.003 || TR.reduced) { t = target; draw(); raf = 0; lastTs = 0; return; }
    const move = diff * (1 - Math.exp(-dtS * 4.2)) + Math.sign(diff) * 0.24 * dtS;
    t = Math.abs(move) >= Math.abs(diff) ? target : t + move;
    draw();
    raf = requestAnimationFrame(step);
  }
  const go = (v) => { target = v; if (!raf) { lastTs = 0; raf = requestAnimationFrame(step); } };
  const chips = document.querySelectorAll("#col-chips .chip");
  chips.forEach((c) => c.addEventListener("click", () => { chips.forEach((x) => x.classList.toggle("on", x === c)); go(+c.dataset.t); userTouched = true; }));
  let userTouched = false, started = false;
  TR.whenVisible(svg, (v) => {
    if (v && !started) {
      started = true;
      setTimeout(() => { if (!userTouched) { chips.forEach((x) => x.classList.toggle("on", x.dataset.t === "1")); go(1); } }, 2200);
    }
  });
  document.addEventListener("tr-theme", draw);
  draw();
})();
