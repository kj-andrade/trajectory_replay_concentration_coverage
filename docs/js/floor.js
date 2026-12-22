/* Figure 8 — distance from the memory bank sets the best possible error (paper Finding 2).
   Simplified, noiseless version: 1500 stored states on the real Lorenz-63 attractor, each storing its exact
   velocity. For a query state x the model must output the true velocity f(x). Any weighted vote lies in the
   convex hull of the stored velocities, so the distance from f(x) to that hull is a floor under the error.
   The hull distance is computed by pairwise Frank-Wolfe on the hull's extreme points. */
(function () {
  const svg = document.getElementById("floor-svg");
  if (!svg) return;
  const $ = (id) => document.getElementById(id);
  const W = 720, H = 440;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const mk = (tag, a, p) => TR.svg(tag, a, p || svg);

  // ---- the memory bank ----
  const M = 1500;
  const S = TR.lorenzTrajectory(M, 12, 0.01, [1, 1, 1]);
  const U = S.map((s) => TR.lorenzField(s[0], s[1], s[2]));
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  // extreme points of the velocity cloud, found with random directions
  const V = (() => {
    const r = TR.rng(3), seen = new Set(), out = [];
    for (let k = 0; k < 4000; k++) {
      const d = [TR.normal(r), TR.normal(r), TR.normal(r)];
      let bi = 0, bv = -Infinity;
      for (let i = 0; i < M; i++) { const v = dot(U[i], d); if (v > bv) { bv = v; bi = i; } }
      if (!seen.has(bi)) { seen.add(bi); out.push(U[bi]); }
    }
    return out;
  })();

  function hullDist(t) {
    const n = V.length, w = new Float64Array(n);
    let bi = 0, bd = Infinity;
    for (let i = 0; i < n; i++) { const e = [V[i][0] - t[0], V[i][1] - t[1], V[i][2] - t[2]]; const d = dot(e, e); if (d < bd) { bd = d; bi = i; } }
    w[bi] = 1;
    let x = V[bi].slice();
    for (let it = 0; it < 500; it++) {
      const g = [x[0] - t[0], x[1] - t[1], x[2] - t[2]];
      let j = 0, jv = Infinity, a = -1, av = -Infinity;
      for (let i = 0; i < n; i++) {
        const v = dot(V[i], g);
        if (v < jv) { jv = v; j = i; }
        if (w[i] > 1e-12 && v > av) { av = v; a = i; }
      }
      const gx = dot(x, g);
      let fw = gx - jv >= av - gx;
      if (!fw && w[a] > 1 - 1e-12) fw = true;
      const d = fw ? [V[j][0] - x[0], V[j][1] - x[1], V[j][2] - x[2]] : [x[0] - V[a][0], x[1] - V[a][1], x[2] - V[a][2]];
      const gmax = fw ? 1 : w[a] / (1 - w[a]);
      const gap = -dot(g, d), dd = dot(d, d);
      if (gap < 1e-9 || dd < 1e-18) break;
      const gam = Math.min(gmax, gap / dd);
      if (fw) { for (let i = 0; i < n; i++) w[i] *= 1 - gam; w[j] += gam; }
      else { for (let i = 0; i < n; i++) w[i] *= 1 + gam; w[a] -= gam; }
      x = [0, 0, 0];
      for (let i = 0; i < n; i++) if (w[i] > 0) { x[0] += w[i] * V[i][0]; x[1] += w[i] * V[i][1]; x[2] += w[i] * V[i][2]; }
    }
    return Math.hypot(x[0] - t[0], x[1] - t[1], x[2] - t[2]);
  }

  // ---- left panel: side view (x against z) of the bank, with the draggable query ----
  const SC = 4.6, PX0 = 18, PZ0 = 412;            // pixels per Lorenz unit; pixel of x=-30, of z=0 (y flipped)
  const px = (x) => PX0 + (x + 30) * SC, pz = (z) => PZ0 - z * SC;
  const ZMAX = 78;
  mk("text", { x: PX0, y: 20, class: "big" }).textContent = "Where the model is asked";
  mk("text", { x: PX0, y: 37, fill: "var(--muted)" }).textContent = "side view of the Lorenz attractor";
  const cp = mk("clipPath", { id: "floor-clip" });
  mk("rect", { x: PX0, y: pz(ZMAX), width: 60 * SC, height: ZMAX * SC }, cp);
  mk("rect", { x: PX0, y: pz(ZMAX), width: 60 * SC, height: ZMAX * SC, fill: "#fafafa", stroke: "#999" });
  const bankG = mk("g");
  S.forEach((s) => mk("circle", { cx: px(s[0]), cy: pz(s[2]), r: 1.5, fill: "var(--blue)", "fill-opacity": 0.4 }, bankG));
  const clipG = mk("g", { "clip-path": "url(#floor-clip)" });
  const zone = mk("circle", { fill: "var(--orange)", "fill-opacity": 0.12, stroke: "var(--orange)", "stroke-width": 2, "stroke-dasharray": "6 5" }, clipG);
  const near = mk("line", { stroke: "#000", "stroke-width": 1.4, "stroke-dasharray": "3 3" }, clipG);
  const nearDot = mk("circle", { r: 4.2, fill: "var(--blue)", stroke: "#000", "stroke-width": 1.4 }, clipG);
  const handle = mk("g", { tabindex: 0, role: "slider", "aria-label": "Query state: drag me, or use the arrow keys", style: "cursor:grab;touch-action:none" });
  mk("circle", { r: 18, fill: "transparent" }, handle);
  const hc = mk("circle", { r: 8.5, fill: "var(--orange)", stroke: "#000", "stroke-width": 2 }, handle);
  const hl = mk("text", { y: -14, "text-anchor": "middle", class: "halo", "font-weight": "bold" }, handle);
  hl.textContent = "query";

  // ---- right panel: error against blur ----
  const cx0 = 428, cx1 = 700, cy0 = 70, cy1 = 340, YM = 500;
  const SMIN = 0.3, SMAX = 100;
  const LXs = (s) => cx0 + ((Math.log10(s) - Math.log10(SMIN)) / (Math.log10(SMAX) - Math.log10(SMIN))) * (cx1 - cx0);
  const LY = (e) => cy1 - (Math.min(e, YM) / YM) * (cy1 - cy0);
  mk("text", { x: cx0 - 40, y: 20, class: "big" }).textContent = "Error, as the model's blur changes";
  mk("text", { x: cx0 - 40, y: 37, fill: "var(--muted)" }).textContent = "error = length of (model's arrow − true arrow)";
  mk("rect", { x: cx0, y: cy0, width: cx1 - cx0, height: cy1 - cy0, fill: "#fff", stroke: "#999" });
  [100, 200, 300, 400, 500].forEach((e) => {
    mk("line", { x1: cx0, x2: cx1, y1: LY(e), y2: LY(e), stroke: "var(--line)" });
    mk("text", { x: cx0 - 6, y: LY(e) + 4.5, "text-anchor": "end", fill: "var(--muted)" }).textContent = e;
  });
  mk("text", { x: cx0 - 6, y: LY(0) + 4.5, "text-anchor": "end", fill: "var(--muted)" }).textContent = 0;
  [1, 10, 100].forEach((s) => {
    mk("line", { x1: LXs(s), x2: LXs(s), y1: cy0, y2: cy1, stroke: "var(--line)" });
    mk("text", { x: LXs(s), y: cy1 + 19, "text-anchor": "middle", fill: "var(--muted)" }).textContent = s;
  });
  mk("text", { x: (cx0 + cx1) / 2, y: cy1 + 40, "text-anchor": "middle", class: "big" }).textContent = "blur (sharper ← → blurrier)";
  const cp2 = mk("clipPath", { id: "floor-clip2" });
  mk("rect", { x: cx0, y: cy0, width: cx1 - cx0, height: cy1 - cy0 }, cp2);
  const cg = mk("g", { "clip-path": "url(#floor-clip2)" });
  const floorBox = mk("rect", { x: cx0, fill: "var(--red)", "fill-opacity": 0.14 }, cg);
  const floorLine = mk("line", { x1: cx0, x2: cx1, stroke: "var(--red)", "stroke-width": 3, "stroke-dasharray": "8 5" }, cg);
  const curve = mk("path", { fill: "none", stroke: "var(--green)", "stroke-width": 3.4, "stroke-linejoin": "round" }, cg);
  const mark = mk("circle", { r: 7, fill: "var(--green)", stroke: "#000", "stroke-width": 1.6 }, cg);
  const floorLab = mk("text", { x: cx1 - 6, "text-anchor": "end", fill: "var(--red)", class: "halo big" });
  const noteLab = mk("text", { x: cx0 + 8, "text-anchor": "start", fill: "var(--red)", class: "halo" });

  // ---- state ----
  const SIG = 36;
  const sigmas = Array.from({ length: SIG }, (_, i) => SMIN * Math.pow(SMAX / SMIN, i / (SIG - 1)));
  let q = [10, 60];                                // [x, z]; the query is (x, x, z)
  let sigIdx = 520;                                // slider 0..1000 -> log blur
  const slider = $("floor-sigma"), sOut = $("floor-sigma-out");

  function update() {
    const qs = [q[0], q[0], q[1]];
    const f = TR.lorenzField(qs[0], qs[1], qs[2]);
    // distances to every memory, nearest memory
    const d2 = new Float64Array(M);
    let nb = 0, nd = Infinity;
    for (let i = 0; i < M; i++) {
      const a = S[i][0] - qs[0], b = S[i][1] - qs[1], c = S[i][2] - qs[2];
      d2[i] = a * a + b * b + c * c;
      if (d2[i] < nd) { nd = d2[i]; nb = i; }
    }
    // error vs blur
    let path = "";
    const errs = sigmas.map((s) => {
      let sum = 0, ax = 0, ay = 0, az = 0;
      for (let i = 0; i < M; i++) {
        const w = Math.exp(-(d2[i] - nd) / (2 * s * s));
        sum += w; ax += w * U[i][0]; ay += w * U[i][1]; az += w * U[i][2];
      }
      return Math.hypot(ax / sum - f[0], ay / sum - f[1], az / sum - f[2]);
    });
    errs.forEach((e, i) => (path += (i ? "L" : "M") + LXs(sigmas[i]).toFixed(1) + " " + LY(e).toFixed(1)));
    curve.setAttribute("d", path);
    const fl = hullDist(f);
    const flY = LY(fl);
    floorBox.setAttribute("y", flY); floorBox.setAttribute("width", cx1 - cx0); floorBox.setAttribute("height", Math.max(0, cy1 - flY));
    floorLine.setAttribute("y1", flY); floorLine.setAttribute("y2", flY);
    floorLab.setAttribute("y", Math.max(cy0 + 16, flY - 7)); floorLab.textContent = fl < 1 ? "floor ≈ 0" : "floor " + Math.round(fl);
    noteLab.setAttribute("y", Math.min(cy1 - 8, flY + 18));
    noteLab.textContent = fl > 25 ? "no blur can get in this zone" : "";
    // blur marker
    const sig = SMIN * Math.pow(SMAX / SMIN, sigIdx / 1000);
    let s2 = 0, ex = 0, ey = 0, ez = 0;
    for (let i = 0; i < M; i++) { const w = Math.exp(-(d2[i] - nd) / (2 * sig * sig)); s2 += w; ex += w * U[i][0]; ey += w * U[i][1]; ez += w * U[i][2]; }
    const err = Math.hypot(ex / s2 - f[0], ey / s2 - f[1], ez / s2 - f[2]);
    mark.setAttribute("cx", LXs(sig)); mark.setAttribute("cy", LY(err));
    sOut.textContent = sig < 1 ? "sharp" : sig < 6 ? "medium" : sig < 25 ? "blurry" : "very blurry";
    // left panel
    handle.setAttribute("transform", `translate(${px(q[0])} ${pz(q[1])})`);
    zone.setAttribute("cx", px(q[0])); zone.setAttribute("cy", pz(q[1])); zone.setAttribute("r", Math.min(220, sig * SC));
    near.setAttribute("x1", px(q[0])); near.setAttribute("y1", pz(q[1])); near.setAttribute("x2", px(S[nb][0])); near.setAttribute("y2", pz(S[nb][2]));
    nearDot.setAttribute("cx", px(S[nb][0])); nearDot.setAttribute("cy", pz(S[nb][2]));
    // readouts
    $("floor-dist").textContent = Math.sqrt(nd).toFixed(1);
    $("floor-floor").textContent = fl < 1 ? "≈ 0" : Math.round(fl);
    $("floor-err").textContent = Math.round(err);
    const v = $("floor-verdict");
    if (fl < 1) { v.className = "verdict blend"; v.textContent = "Covered: some vote could land on the right arrow"; }
    else if (fl < 40) { v.className = "verdict mid"; v.textContent = "Just outside: a small floor"; }
    else { v.className = "verdict replay"; v.textContent = "Not covered: error can't drop below the floor"; }
  }

  const clamp = (p) => [Math.max(-28, Math.min(28, p[0])), Math.max(0, Math.min(ZMAX - 2, p[1]))];
  TR.draggable(handle, svg, (p) => { q = clamp([(p[0] - PX0) / SC - 30, (PZ0 - p[1]) / SC]); update(); });
  handle.addEventListener("keydown", (e) => {
    const k = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
    if (!k) return;
    q = clamp([q[0] + k[0] * 1.5, q[1] + k[1] * 2]); update(); e.preventDefault();
  });
  slider.addEventListener("input", () => { sigIdx = +slider.value; update(); });
  slider.value = sigIdx;
  const spots = { on: [8, 27], near: [10, 47], far: [10, 62], vfar: [10, 74] };
  document.querySelectorAll("#floor-chips .chip[data-spot]").forEach((b) => b.addEventListener("click", () => { q = spots[b.dataset.spot].slice(); update(); }));
  update();
})();
