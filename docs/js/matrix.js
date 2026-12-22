/* The 2x2 summary: four tiny diagrams in the same visual language as Figure 4. */
(function () {
  const host = document.getElementById("matrix");
  if (!host) return;
  const P = [[40, 100], [80, 42], [140, 30], [182, 80], [150, 124], [86, 124]];
  const hull = TR.convexHull(P).map((h) => [h[0], h[1]]);
  const inside = [118, 78], outside = [208, 26];

  const cells = {
    "cell-rc": { t: "Copies one memory", d: "Right only if one stored move happens to match what's needed.", target: inside, ans: "nearest", gap: false },
    "cell-ru": { t: "Copies the wrong thing", d: "The nearest memory is the best on offer, and it still misses.", target: outside, ans: "nearest", gap: true },
    "cell-bc": { t: "The sweet spot ✓", d: "A balanced mix of nearby memories can land right on the target.", target: inside, ans: "target", gap: false },
    "cell-bu": { t: "Smooth, but still wrong", d: "Blending can't close the gap: the answer lies outside everything stored.", target: outside, ans: "centre", gap: true },
  };

  Object.entries(cells).forEach(([id, c]) => {
    const el = document.getElementById(id);
    const svg = TR.svg("svg", { viewBox: "0 0 220 150", role: "img", "aria-label": c.t });
    TR.svg("polygon", { points: hull.map((p) => p.join(",")).join(" "), fill: "var(--blue)", "fill-opacity": 0.14, stroke: "var(--blue)", "stroke-width": 2.2, "stroke-linejoin": "round" }, svg);
    P.forEach((p) => TR.svg("circle", { cx: p[0], cy: p[1], r: 4.6, fill: "var(--blue)" }, svg));
    const near = P.reduce((b, p) => (Math.hypot(p[0] - c.target[0], p[1] - c.target[1]) < Math.hypot(b[0] - c.target[0], b[1] - c.target[1]) ? p : b));
    const centre = [P.reduce((a, p) => a + p[0], 0) / P.length, P.reduce((a, p) => a + p[1], 0) / P.length];
    const ans = c.ans === "nearest" ? near : c.ans === "centre" ? [centre[0] + 6, centre[1] - 4] : [c.target[0] + 2, c.target[1] + 2];
    if (c.gap) {
      const r = TR.nearestInHull(hull, c.target);
      TR.svg("line", { x1: r.pt[0], y1: r.pt[1], x2: c.target[0], y2: c.target[1], stroke: "var(--red)", "stroke-width": 4, "stroke-linecap": "round" }, svg);
    }
    // blend: show the web of weights; replay: one thick line
    if (c.ans === "nearest") TR.svg("line", { x1: c.target[0], y1: c.target[1], x2: ans[0], y2: ans[1], stroke: "var(--green)", "stroke-width": 2.5, "stroke-dasharray": "4 4" }, svg);
    TR.svg("circle", { cx: ans[0], cy: ans[1], r: 7.5, fill: "var(--green)", stroke: "var(--ink)", "stroke-width": 1.8 }, svg);
    TR.svg("rect", { x: c.target[0] - 7, y: c.target[1] - 7, width: 14, height: 14, rx: 2, transform: `rotate(45 ${c.target[0]} ${c.target[1]})`, fill: "var(--orange)", stroke: "var(--ink)", "stroke-width": 2 }, svg);
    el.appendChild(svg);
    const h = document.createElement("h3"); h.textContent = c.t; el.appendChild(h);
    const p = document.createElement("p"); p.textContent = c.d; el.appendChild(p);
  });

  // small key under the matrix
  const key = document.createElement("div");
  key.className = "legend center";
  key.innerHTML = '<span><i class="dot" style="background:var(--blue)"></i>stored answers + their hull</span> <span><i class="dot" style="background:var(--orange);border-radius:0;transform:rotate(45deg)"></i>answer needed</span> <span><i class="dot" style="background:var(--green)"></i>model’s answer</span> <span><i class="dot" style="background:var(--red);border-radius:0;height:.25em;vertical-align:middle"></i>error floor</span>';
  (document.getElementById("matrix-key") || host).appendChild(key);
})();
