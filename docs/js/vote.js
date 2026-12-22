/* Figure 2 — "A weighted vote among memories".
   Weights follow the paper's Eq. (1):  alpha_j  proportional to  exp(-|x - mu_j|^2 / (2 sigma^2)). */
(function () {
  const svg = document.getElementById("vote-svg");
  if (!svg) return;
  const $ = (id) => document.getElementById(id);
  const slider = $("vote-sigma"), out = $("vote-sigma-out"), verdict = $("vote-verdict");
  const essEl = $("vote-ess"), errBar = $("vote-err-bar"), errEl = $("vote-err"), autoBtn = $("vote-auto");

  const CX = 320, CY = 222, W = 640, H = 444;
  const S_MIN = 9, S_MAX = 340;

  // ---- the world: a gently inward-spiralling flow; memories are noisy samples of it
  const trueField = (x, y) => {
    const dx = x - CX, dy = y - CY;
    return [-0.34 * dy - 0.1 * dx, 0.34 * dx - 0.1 * dy];
  };
  const rand = TR.rng(5);
  const mem = [];
  const N = 16;
  while (mem.length < N) {
    let best = null, bd = -1;
    for (let c = 0; c < 40; c++) {
      const r = 38 + 150 * Math.sqrt(rand()), a = rand() * 6.2832;
      const p = [CX + r * Math.cos(a), CY + r * Math.sin(a) * 0.93];
      const d = mem.length ? Math.min(...mem.map((m) => Math.hypot(m.x - p[0], m.y - p[1]))) : 1e9;
      if (d > bd) { bd = d; best = p; }
    }
    const f = trueField(best[0], best[1]);
    mem.push({ x: best[0], y: best[1], u: [f[0] + TR.normal(rand) * 1.5, f[1] + TR.normal(rand) * 1.5] });
  }

  let q = [CX + 118, CY - 78];

  // ---- static SVG layers
  const mk = (tag, attrs, parent) => TR.svg(tag, attrs, parent || svg);
  const defs = mk("defs");
  const mkArrowHead = (id, color) => {
    const m = mk("marker", { id, viewBox: "0 0 10 10", refX: 7, refY: 5, markerWidth: 5.2, markerHeight: 5.2, orient: "auto-start-reverse", markerUnits: "strokeWidth" }, defs);
    mk("path", { d: "M0 0 L10 5 L0 10 z", fill: color }, m);
  };
  mkArrowHead("vh-blue", "var(--blue)");
  mkArrowHead("vh-green", "var(--green)");
  mkArrowHead("vh-truth", "var(--ink)");

  const ringsG = mk("g");
  [60, 120, 180].forEach((r) => mk("ellipse", { cx: CX, cy: CY, rx: r, ry: r * 0.93, fill: "none", stroke: "var(--line)", "stroke-width": 1.2, "stroke-dasharray": "2 6" }, ringsG));
  const zone = mk("circle", { fill: "var(--orange)", "fill-opacity": 0.1, stroke: "var(--orange)", "stroke-width": 2, "stroke-dasharray": "7 6" });
  const linesG = mk("g");
  const halos = mem.map(() => mk("circle", { fill: "var(--blue)", "fill-opacity": 0.2 }));
  const arrows = mem.map((m) => mk("line", { stroke: "var(--blue)", "stroke-width": 2.2, "stroke-linecap": "round", "marker-end": "url(#vh-blue)" }));
  const dots = mem.map((m) => mk("circle", { r: 4.6, fill: "var(--blue)" }));
  mem.forEach((m, i) => {
    dots[i].setAttribute("cx", m.x); dots[i].setAttribute("cy", m.y);
    arrows[i].setAttribute("x1", m.x); arrows[i].setAttribute("y1", m.y);
    arrows[i].setAttribute("x2", m.x + m.u[0]); arrows[i].setAttribute("y2", m.y + m.u[1]);
  });
  const truth = mk("line", { stroke: "var(--ink)", "stroke-width": 2.4, "stroke-dasharray": "5 5", "stroke-linecap": "round", "marker-end": "url(#vh-truth)", opacity: 0.8 });
  const answer = mk("line", { stroke: "var(--green)", "stroke-width": 6, "stroke-linecap": "round", "marker-end": "url(#vh-green)" });
  const handle = mk("g", { tabindex: 0, role: "slider", "aria-label": "Query point: drag me, or use the arrow keys", style: "cursor:grab;touch-action:none" });
  mk("circle", { r: 22, fill: "var(--orange)", "fill-opacity": 0.2 }, handle);
  mk("circle", { r: 11.5, fill: "var(--orange)", stroke: "var(--ink)", "stroke-width": 2.4 }, handle);
  const tTruth = mk("text", { "font-size": 13, "font-weight": 700, fill: "var(--ink)" });
  tTruth.textContent = "truth";
  const tAns = mk("text", { "font-size": 13, "font-weight": 700, fill: "var(--green)" });
  tAns.textContent = "model’s answer";
  [tTruth, tAns].forEach((t) => t.setAttribute("class", "halo"));
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  // ---- update
  function update() {
    const sigma = TR.logMap(+slider.value, S_MIN, S_MAX);
    out.textContent = sigma < 30 ? "sharp" : sigma < 110 ? "medium" : "blurry";
    // weights
    const d2s = mem.map((m) => (m.x - q[0]) ** 2 + (m.y - q[1]) ** 2);
    const dmin = Math.min(...d2s); // subtract the closest distance: a stable softmax
    const w = d2s.map((d2) => Math.exp(-(d2 - dmin) / (2 * sigma * sigma)));
    const tot = w.reduce((a, b) => a + b, 0);
    const alpha = w.map((x) => x / tot);

    let vx = 0, vy = 0, ess = 0;
    alpha.forEach((a, i) => { vx += a * mem[i].u[0]; vy += a * mem[i].u[1]; ess += a * a; });
    ess = 1 / ess;

    zone.setAttribute("cx", q[0]); zone.setAttribute("cy", q[1]); zone.setAttribute("r", Math.min(sigma, 200));
    while (linesG.firstChild) linesG.removeChild(linesG.firstChild);
    alpha.forEach((a, i) => {
      halos[i].setAttribute("cx", mem[i].x); halos[i].setAttribute("cy", mem[i].y);
      halos[i].setAttribute("r", 5 + Math.sqrt(a) * 22);
      halos[i].setAttribute("fill-opacity", 0.1 + Math.min(0.55, a * 2.2));
      if (a > 0.012) {
        mk("line", { x1: q[0], y1: q[1], x2: mem[i].x, y2: mem[i].y, stroke: "var(--blue)", "stroke-opacity": 0.35 + Math.min(0.6, a), "stroke-width": 1 + a * 15, "stroke-linecap": "round" }, linesG);
      }
      arrows[i].setAttribute("stroke-width", 1.8 + a * 3.5);
      arrows[i].setAttribute("opacity", 0.35 + Math.min(0.65, a * 4));
    });

    const f = trueField(q[0], q[1]);
    const sc = 1.0;
    handle.setAttribute("transform", `translate(${q[0]} ${q[1]})`);
    const setLine = (el, v, c) => {
      el.setAttribute("x1", q[0]); el.setAttribute("y1", q[1]);
      el.setAttribute("x2", q[0] + v[0] * sc); el.setAttribute("y2", q[1] + v[1] * sc);
    };
    setLine(truth, f);
    const aLen = Math.hypot(vx, vy);
    setLine(answer, [vx, vy]);
    answer.style.opacity = aLen < 1.5 ? 0.35 : 1;
    // labels near arrow tips (offset so they don't overlap)
    const place = (t, v, dy) => {
      const L = Math.hypot(v[0], v[1]) || 1;
      t.setAttribute("x", q[0] + v[0] + (v[0] / L) * 10 - (v[0] < 0 ? 0 : 0));
      t.setAttribute("y", q[1] + v[1] + (v[1] / L) * 10 + dy);
      t.setAttribute("text-anchor", v[0] < 0 ? "end" : "start");
    };
    place(tTruth, f, 20);
    if (aLen > 6) { tAns.style.display = ""; place(tAns, [vx, vy], -8); } else { tAns.style.display = ""; tAns.setAttribute("x", q[0] + 18); tAns.setAttribute("y", q[1] + 34); tAns.setAttribute("text-anchor", "start"); }

    // readouts
    const fm = Math.hypot(f[0], f[1]);
    const err = Math.hypot(vx - f[0], vy - f[1]) / (fm || 1);
    essEl.textContent = ess.toFixed(1) + " of " + N;
    errEl.textContent = Math.round(Math.min(err, 9.99) * 100) + "%";
    errBar.style.width = Math.min(100, err * 100) + "%";
    let cls, txt;
    if (ess < 1.7) { cls = "replay"; txt = "Replay — copying one memory"; }
    else if (ess > 0.62 * N) { cls = "mush"; txt = "Over-blurred — nearly everyone votes"; }
    else if (ess < 3.2) { cls = "mid"; txt = "A few close memories vote"; }
    else { cls = "blend"; txt = "Blend — many memories vote"; }
    verdict.className = "verdict " + cls;
    verdict.textContent = txt;
  }

  // ---- interaction
  let phase = 0;
  let auto = !TR.reduced, userTook = false;
  const setAuto = (on) => {
    if (on && !auto) { const v = +slider.value; phase = Math.acos(Math.max(-1, Math.min(1, 1 - v / 500))) / 0.42; }  // resume from where the slider is
    auto = on;
    autoBtn.textContent = on ? "Pause auto-play" : "Auto-play";
    autoBtn.classList.toggle("on", on);
  };
  const stopAuto = () => { if (auto) setAuto(false); };
  slider.addEventListener("input", () => { stopAuto(); update(); document.querySelectorAll("#vote-chips .chip[data-v]").forEach((c) => c.classList.remove("on")); });
  autoBtn.addEventListener("click", () => setAuto(!auto));
  document.querySelectorAll("#vote-chips .chip[data-v]").forEach((c) =>
    c.addEventListener("click", () => {
      stopAuto();
      slider.value = c.dataset.v;
      document.querySelectorAll("#vote-chips .chip[data-v]").forEach((x) => x.classList.toggle("on", x === c));
      update();
    })
  );

  const toLocal = (e) => {
    const pt = svg.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    return [p.x, p.y];
  };
  const clampQ = (p) => {
    const dx = p[0] - CX, dy = p[1] - CY, r = Math.hypot(dx, dy), R = 205;
    return r > R ? [CX + (dx / r) * R, CY + (dy / r) * R] : p;
  };
  let dragging = false;
  handle.addEventListener("pointerdown", (e) => { dragging = true; handle.setPointerCapture(e.pointerId); handle.style.cursor = "grabbing"; stopAuto(); e.preventDefault(); });
  handle.addEventListener("pointermove", (e) => { if (!dragging) return; q = clampQ(toLocal(e)); update(); });
  const endDrag = () => { dragging = false; handle.style.cursor = "grab"; };
  handle.addEventListener("pointerup", endDrag);
  handle.addEventListener("pointercancel", endDrag);
  handle.addEventListener("keydown", (e) => {
    const s = e.shiftKey ? 16 : 6;
    const mv = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, -s], ArrowDown: [0, s] }[e.key];
    if (mv) { q = clampQ([q[0] + mv[0], q[1] + mv[1]]); stopAuto(); update(); e.preventDefault(); }
  });

  TR.loop(svg, (dt) => {
    if (!auto) return;
    phase += dt;
    // sweep sharp -> blurry -> sharp
    const v = 500 - 500 * Math.cos(phase * 0.42);
    slider.value = Math.round(v);
    update();
  });
  slider.value = 500;
  setAuto(auto);
  update();
})();
