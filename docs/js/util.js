/* Shared helpers. Classic script (no modules) so the page also works when opened from disk. */
(function () {
  const TR = (window.TR = window.TR || {});

  TR.reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  TR.css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  /** Palette snapshot, refreshed when the theme changes. */
  TR.colors = {};
  TR.refreshColors = () => {
    ["bg", "bg-soft", "surface", "ink", "muted", "line", "blue", "orange", "orange-ink", "green", "red"].forEach(
      (k) => (TR.colors[k] = TR.css("--" + k))
    );
  };
  TR.refreshColors();
  new MutationObserver(() => {
    TR.refreshColors();
    document.dispatchEvent(new Event("tr-theme"));
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    TR.refreshColors();
    document.dispatchEvent(new Event("tr-theme"));
  });

  /** Seeded RNG (mulberry32) so every visitor sees the same figure. */
  TR.rng = (seed) => {
    let a = seed >>> 0;
    return () => {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  };
  TR.normal = (rand) => {
    const u = Math.max(rand(), 1e-12), v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };

  const NS = "http://www.w3.org/2000/svg";
  TR.svg = (tag, attrs, parent) => {
    const el = document.createElementNS(NS, tag);
    if (attrs) for (const k in attrs) el.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(el);
    return el;
  };

  /** Run cb(isVisible) whenever the element enters / leaves the viewport. */
  TR.whenVisible = (el, cb) => {
    if (!("IntersectionObserver" in window)) return cb(true);
    new IntersectionObserver((es) => cb(es[0].isIntersecting), { threshold: 0.12 }).observe(el);
  };

  /** Animation loop that only runs while the element is on screen. */
  TR.loop = (el, frame) => {
    let vis = false, raf = 0, last = 0;
    const tick = (t) => {
      if (!vis) { raf = 0; return; }
      const dt = Math.min(0.05, (t - last) / 1000 || 0.016);
      last = t;
      frame(dt, t / 1000);
      raf = requestAnimationFrame(tick);
    };
    TR.whenVisible(el, (v) => {
      vis = v;
      if (v && !raf) { last = performance.now(); raf = requestAnimationFrame(tick); }
    });
  };

  /** Crisp canvas that tracks its CSS size. Returns {ctx, w, h} getters. */
  TR.canvas = (canvas, onResize) => {
    const state = { w: 0, h: 0, dpr: 1, ctx: canvas.getContext("2d") };
    const fit = () => {
      const r = canvas.getBoundingClientRect();
      state.dpr = Math.min(2, window.devicePixelRatio || 1);
      state.w = r.width; state.h = r.height;
      canvas.width = Math.round(r.width * state.dpr);
      canvas.height = Math.round(r.height * state.dpr);
      state.ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
      if (onResize) onResize(state);
    };
    new ResizeObserver(fit).observe(canvas);
    fit();
    return state;
  };

  /** Lorenz-63 integrated with RK4. */
  TR.lorenzStep = (s, dt) => {
    const f = (x, y, z) => [10 * (y - x), x * (28 - z) - y, x * y - (8 / 3) * z];
    const k1 = f(s[0], s[1], s[2]);
    const k2 = f(s[0] + 0.5 * dt * k1[0], s[1] + 0.5 * dt * k1[1], s[2] + 0.5 * dt * k1[2]);
    const k3 = f(s[0] + 0.5 * dt * k2[0], s[1] + 0.5 * dt * k2[1], s[2] + 0.5 * dt * k2[2]);
    const k4 = f(s[0] + dt * k3[0], s[1] + dt * k3[1], s[2] + dt * k3[2]);
    return [
      s[0] + (dt / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
      s[1] + (dt / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
      s[2] + (dt / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
    ];
  };
  TR.lorenzField = (x, y, z) => [10 * (y - x), x * (28 - z) - y, x * y - (8 / 3) * z];

  /** Lorenz trajectory sampled every `every` RK4 steps (after a burn-in). */
  TR.lorenzTrajectory = (n, every, dt, start) => {
    let s = start || [1, 1, 1];
    for (let i = 0; i < 2000; i++) s = TR.lorenzStep(s, dt);
    const out = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < every; j++) s = TR.lorenzStep(s, dt);
      out.push(s);
    }
    return out;
  };

  /** Convex hull (Andrew's monotone chain). Points are [x, y]. Returns CCW hull. */
  TR.convexHull = (pts) => {
    const p = pts.map((q, i) => [q[0], q[1], i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (p.length < 3) return p;
    const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    const lo = [];
    for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
    const up = [];
    for (let i = p.length - 1; i >= 0; i--) { const q = p[i]; while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
    lo.pop(); up.pop();
    return lo.concat(up);
  };

  /** Closest point of a convex polygon (or point cloud of 1-2 pts) to p. Returns {pt, dist, inside}. */
  TR.nearestInHull = (hull, p) => {
    const n = hull.length;
    if (n === 0) return { pt: p, dist: 0, inside: true };
    if (n === 1) return { pt: hull[0], dist: Math.hypot(p[0] - hull[0][0], p[1] - hull[0][1]), inside: false };
    let inside = n >= 3;
    if (inside) {
      for (let i = 0; i < n; i++) {
        const a = hull[i], b = hull[(i + 1) % n];
        if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0) { inside = false; break; }
      }
    }
    if (inside) return { pt: p, dist: 0, inside: true };
    let best = null, bd = Infinity;
    for (let i = 0; i < n; i++) {
      const a = hull[i], b = hull[(i + 1) % n];
      const ex = b[0] - a[0], ey = b[1] - a[1];
      const L = ex * ex + ey * ey || 1;
      const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / L));
      const q = [a[0] + t * ex, a[1] + t * ey];
      const d = Math.hypot(p[0] - q[0], p[1] - q[1]);
      if (d < bd) { bd = d; best = q; }
    }
    return { pt: best, dist: bd, inside: false };
  };

  /** Median ESS from the pre-computed idealised table: M competitors all at concentration kappa. */
  TR.essCurve = (M, kappa) => {
    const T = window.TR_ESS;
    const lm = Math.log(M), lk = Math.log10(Math.max(kappa, 1e-6));
    const Ms = T.M.map(Math.log);
    let i = 0;
    while (i < Ms.length - 2 && lm > Ms[i + 1]) i++;
    const tm = Math.max(0, Math.min(1, (lm - Ms[i]) / (Ms[i + 1] - Ms[i])));
    const ks = T.logK;
    const at = (row) => {
      if (lk <= ks[0]) return row[0];
      if (lk >= ks[ks.length - 1]) return row[ks.length - 1];
      let j = 0;
      while (ks[j + 1] < lk) j++;
      const t = (lk - ks[j]) / (ks[j + 1] - ks[j]);
      return Math.exp(Math.log(row[j]) * (1 - t) + Math.log(row[j + 1]) * t);
    };
    return Math.exp(Math.log(at(T.ess[i])) * (1 - tm) + Math.log(at(T.ess[i + 1])) * tm);
  };

  /** kappa at which median ESS falls to `level` (default 2), by bisection on the curve. */
  TR.onset = (M, level) => {
    level = level || 2;
    let lo = 0.1, hi = 20000;
    for (let i = 0; i < 50; i++) {
      const mid = Math.sqrt(lo * hi);
      if (TR.essCurve(M, mid) > level) lo = mid; else hi = mid;
    }
    return Math.sqrt(lo * hi);
  };

  /** Pointer event -> coordinates in an <svg>'s viewBox. */
  TR.svgPoint = (svg, e) => {
    const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    return [p.x, p.y];
  };

  /** Make an SVG element draggable. onMove gets viewBox coords; onStart is optional. */
  TR.draggable = (el, svg, onMove, onStart) => {
    let drag = false;
    el.addEventListener("pointerdown", (e) => { drag = true; el.setPointerCapture(e.pointerId); el.style.cursor = "grabbing"; if (onStart) onStart(); e.preventDefault(); });
    el.addEventListener("pointermove", (e) => { if (drag) onMove(TR.svgPoint(svg, e)); });
    const end = () => { drag = false; el.style.cursor = "grab"; };
    el.addEventListener("pointerup", end); el.addEventListener("pointercancel", end);
  };

  /** log-scale slider helpers: slider value 0..1000 <-> [min,max] */
  TR.logMap = (v, min, max) => min * Math.pow(max / min, v / 1000);
  TR.fmt = (x, d) => (x >= 100 ? x.toFixed(0) : x >= 10 ? x.toFixed(1) : x.toFixed(d == null ? 2 : d));
})();
