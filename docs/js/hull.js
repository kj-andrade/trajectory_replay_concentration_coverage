/* Figure 4 — "Coverage": the model's answer is always a weighted average of stored answers,
   so it can never leave their convex hull (paper Theorem 4). Distance from the target to the hull is the floor. */
(function () {
  const svg = document.getElementById("hull-svg");
  if (!svg) return;
  const $ = (id) => document.getElementById(id);
  const W = 640, H = 440, UNIT = 60;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const mk = (tag, a, p) => TR.svg(tag, a, p || svg);

  const INITIAL = [[-150, -28], [-98, -92], [-36, -64], [-62, 14], [-112, 52], [-22, 62], [-176, 22]].map((p) => [p[0] * 1.3, p[1] * 1.25]);
  const OX = 292, OY = 236;
  let pts = INITIAL.map((p) => [OX + p[0], OY + p[1]]);
  let target = [OX + 238, OY - 84];

  // axes / grid
  const grid = mk("g");
  for (let x = OX % UNIT; x < W; x += UNIT) mk("line", { x1: x, x2: x, y1: 0, y2: H, stroke: "var(--line)", "stroke-opacity": 0.6 }, grid);
  for (let y = OY % UNIT; y < H; y += UNIT) mk("line", { x1: 0, x2: W, y1: y, y2: y, stroke: "var(--line)", "stroke-opacity": 0.6 }, grid);
  const scaleBar = mk("g", { transform: `translate(${W - UNIT - 22} ${H - 26})` });
  mk("line", { x1: 0, x2: UNIT, y1: 0, y2: 0, stroke: "var(--muted)", "stroke-width": 2.5, "stroke-linecap": "round" }, scaleBar);
  mk("text", { x: UNIT / 2, y: -8, "text-anchor": "middle", "font-size": 12.5, fill: "var(--muted)", "font-weight": 600 }, scaleBar).textContent = "1 unit";

  const hullPoly = mk("polygon", { fill: "var(--blue)", "fill-opacity": 0.13, stroke: "var(--blue)", "stroke-width": 2.6, "stroke-linejoin": "round", "stroke-dasharray": "0" });
  const cloud = mk("g");
  const gap = mk("line", { stroke: "var(--red)", "stroke-width": 5, "stroke-linecap": "round" });
  const gapLab = mk("text", { "font-size": 14, "font-weight": 800, fill: "var(--red)" });
  const trailG = mk("g");
  const dotsG = mk("g");
  const best = mk("circle", { r: 8, fill: "var(--surface)", stroke: "var(--green)", "stroke-width": 3.2 });
  const bestLab = mk("text", { "font-size": 12.5, "font-weight": 700, fill: "var(--green)" });
  bestLab.textContent = "closest reachable";
  const est = mk("circle", { r: 8.5, fill: "var(--green)", stroke: "var(--ink)", "stroke-width": 2 });
  const estLab = mk("text", { "font-size": 12.5, "font-weight": 700, fill: "var(--green)" });
  estLab.textContent = "model’s answer";
  const tgt = mk("g", { tabindex: 0, role: "slider", "aria-label": "Needed velocity: drag me, or use arrow keys", style: "cursor:grab;touch-action:none" });
  mk("circle", { r: 24, fill: "var(--orange)", "fill-opacity": 0.2 }, tgt);
  mk("rect", { x: -11, y: -11, width: 22, height: 22, transform: "rotate(45)", fill: "var(--orange)", stroke: "var(--ink)", "stroke-width": 2.6, rx: 3 }, tgt);
  const tgtLab = mk("text", { "font-size": 13.5, "font-weight": 800, fill: "var(--ink)", "text-anchor": "middle" });
  tgtLab.textContent = "what the model needs";

  [gapLab, bestLab, estLab, tgtLab].forEach((t) => t.setAttribute("class", "halo"));
  const floorEl = $("hull-floor"), nEl = $("hull-n"), msg = $("hull-msg"), verdict = $("hull-verdict");

  let hull = [], cloudDots = [], trail = [];
  const rand = TR.rng(3);

  function rebuild() {
    hull = TR.convexHull(pts);
    hullPoly.setAttribute("points", hull.length >= 3 ? hull.map((p) => p[0] + "," + p[1]).join(" ") : "");
    while (dotsG.firstChild) dotsG.removeChild(dotsG.firstChild);
    pts.forEach((p) => {
      mk("circle", { cx: p[0], cy: p[1], r: 13, fill: "var(--blue)", "fill-opacity": 0.14 }, dotsG);
      mk("circle", { cx: p[0], cy: p[1], r: 6.2, fill: "var(--blue)", stroke: "var(--surface)", "stroke-width": 1.5 }, dotsG);
    });
    // random weightings: they only ever land inside the hull
    while (cloud.firstChild) cloud.removeChild(cloud.firstChild);
    for (let s = 0; s < 220; s++) {
      const w = pts.map(() => Math.pow(rand(), 2.6));
      const t = w.reduce((a, b) => a + b, 0) || 1;
      let x = 0, y = 0;
      w.forEach((wi, i) => { x += (wi / t) * pts[i][0]; y += (wi / t) * pts[i][1]; });
      mk("circle", { cx: x, cy: y, r: 2.1, fill: "var(--blue)", "fill-opacity": 0.4 }, cloud);
    }
    nEl.textContent = pts.length;
    measure();
  }

  function measure() {
    const r = TR.nearestInHull(hull.length ? hull.map((h) => [h[0], h[1]]) : pts, target);
    const d = r.dist / UNIT;
    best.setAttribute("cx", r.pt[0]); best.setAttribute("cy", r.pt[1]);
    gap.setAttribute("x1", r.pt[0]); gap.setAttribute("y1", r.pt[1]);
    gap.setAttribute("x2", target[0]); gap.setAttribute("y2", target[1]);
    gap.style.display = r.inside ? "none" : "";
    gapLab.style.display = r.inside ? "none" : "";
    gapLab.setAttribute("x", (r.pt[0] + target[0]) / 2 + 10);
    gapLab.setAttribute("y", (r.pt[1] + target[1]) / 2 - 10);
    gapLab.textContent = "floor " + d.toFixed(2);
    bestLab.setAttribute("x", r.pt[0] - 12); bestLab.setAttribute("y", r.pt[1] + 30); bestLab.setAttribute("text-anchor", "middle");
    bestLab.style.display = r.inside ? "none" : "";
    tgt.setAttribute("transform", `translate(${target[0]} ${target[1]})`);
    tgtLab.setAttribute("x", target[0]); tgtLab.setAttribute("y", target[1] + (target[1] < 80 ? 44 : -34));
    floorEl.textContent = d.toFixed(2);
    if (r.inside) {
      verdict.className = "verdict blend"; verdict.textContent = "Covered";
      msg.textContent = "The needed answer sits inside the shaded region. With the right weights, the model could hit it exactly, so the floor is zero.";
    } else {
      verdict.className = "verdict replay"; verdict.textContent = "Not covered";
      msg.textContent = "The needed answer is outside the shaded region. Whatever weights the model uses (sharp, blurry, anything), it can't get closer than the red line.";
    }
  }

  // the animated answer: sweep from "copy the closest stored answer" to "average everything"
  let phase = 0;
  function animate(dt) {
    phase += dt;
    const u = (1 - Math.cos(phase * 0.55)) / 2;
    const s = Math.exp(Math.log(5) + u * (Math.log(520) - Math.log(5)));
    let dmin = Infinity;
    const d2 = pts.map((p) => { const v = (p[0] - target[0]) ** 2 + (p[1] - target[1]) ** 2; if (v < dmin) dmin = v; return v; });
    const w = d2.map((v) => Math.exp(-(v - dmin) / (2 * s * s)));
    const t = w.reduce((a, b) => a + b, 0);
    let x = 0, y = 0;
    w.forEach((wi, i) => { x += (wi / t) * pts[i][0]; y += (wi / t) * pts[i][1]; });
    est.setAttribute("cx", x); est.setAttribute("cy", y);
    estLab.setAttribute("x", x + 14); estLab.setAttribute("y", y - 12);
    trail.push([x, y]); if (trail.length > 70) trail.shift();
    while (trailG.firstChild) trailG.removeChild(trailG.firstChild);
    for (let i = 1; i < trail.length; i += 1) {
      mk("line", { x1: trail[i - 1][0], y1: trail[i - 1][1], x2: trail[i][0], y2: trail[i][1], stroke: "var(--green)", "stroke-width": 1 + (i / trail.length) * 3, "stroke-opacity": (i / trail.length) * 0.7, "stroke-linecap": "round" }, trailG);
    }
  }
  if (TR.reduced) { phase = 2; animate(0); } else TR.loop(svg, animate);

  // interaction
  const toLocal = (e) => {
    const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse()); return [p.x, p.y];
  };
  const clampT = (p) => [Math.max(24, Math.min(W - 24, p[0])), Math.max(34, Math.min(H - 24, p[1]))];
  let drag = false;
  tgt.addEventListener("pointerdown", (e) => { drag = true; tgt.setPointerCapture(e.pointerId); tgt.style.cursor = "grabbing"; e.preventDefault(); });
  tgt.addEventListener("pointermove", (e) => { if (!drag) return; target = clampT(toLocal(e)); measure(); });
  const end = () => { drag = false; tgt.style.cursor = "grab"; };
  tgt.addEventListener("pointerup", end); tgt.addEventListener("pointercancel", end);
  tgt.addEventListener("keydown", (e) => {
    const s = e.shiftKey ? 16 : 6;
    const mv = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, -s], ArrowDown: [0, s] }[e.key];
    if (mv) { target = clampT([target[0] + mv[0], target[1] + mv[1]]); measure(); e.preventDefault(); }
  });
  // click empty space to store a new answer there
  svg.addEventListener("click", (e) => {
    if (e.target.closest && e.target.closest("g[role=slider]")) return;
    if (pts.length >= 16) return;
    const p = toLocal(e);
    if (p[0] < 10 || p[0] > W - 10 || p[1] < 10 || p[1] > H - 10) return;
    pts.push(p); rebuild(); sync();
  });
  svg.style.cursor = "crosshair";
  const addBtn = $("hull-add");
  const sync = () => {
    const full = pts.length >= 16;
    addBtn.disabled = full;
    addBtn.textContent = full ? "Bank full: press Reset to start over" : "Store an answer near the target";
  };
  $("hull-add").addEventListener("click", () => {
    if (pts.length >= 16) return;
    const a = rand() * 6.2832, r = 10 + rand() * 26;
    pts.push([target[0] + Math.cos(a) * r, target[1] + Math.sin(a) * r]); rebuild(); sync();
  });
  $("hull-reset").addEventListener("click", () => {
    pts = INITIAL.map((p) => [OX + p[0], OY + p[1]]); target = [OX + 238, OY - 84]; trail = []; rebuild(); sync();
  });
  rebuild(); sync();
})();
