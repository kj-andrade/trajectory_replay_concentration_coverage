/* Hero: a point travels along the Lorenz "butterfly". Blue dots are the stored memory bank.
   At each moment the orange point "asks" nearby memories; line thickness = how much weight each gets. */
(function () {
  const canvas = document.getElementById("hero-canvas");
  if (!canvas) return;
  const C = TR.colors;

  // memory bank: a long, separate trajectory
  const bank = TR.lorenzTrajectory(3200, 4, 0.0075, [3, -2, 20]).map((s) => [s[0], s[2]]);
  const X0 = -22, X1 = 22, Z0 = 0, Z1 = 52;

  let state = TR.lorenzTrajectory(1, 1, 0.01, [-5, 6, 24])[0];
  const trail = [];
  const TRAIL = 150;

  const view = TR.canvas(canvas);
  const px = (x) => ((x - X0) / (X1 - X0)) * view.w;
  const py = (z) => view.h - 0.04 * view.h - ((z - Z0) / (Z1 - Z0)) * (view.h * 0.92);

  const SIGMA = 1.6; // blur in attractor units (decorative)

  function frame(dt) {
    const ctx = view.ctx;
    ctx.clearRect(0, 0, view.w, view.h);

    // advance the orange point
    const steps = TR.reduced ? 0 : 3;
    for (let i = 0; i < steps; i++) state = TR.lorenzStep(state, 0.0085);
    const q = [state[0], state[2]];
    trail.push(q);
    if (trail.length > TRAIL) trail.shift();

    // memory bank
    ctx.fillStyle = C.blue;
    ctx.globalAlpha = 0.34;
    for (const b of bank) {
      ctx.beginPath();
      ctx.arc(px(b[0]), py(b[1]), 1.9, 0, 6.2832);
      ctx.fill();
    }

    // weights on bank points
    const w = [];
    let tot = 0;
    for (let i = 0; i < bank.length; i++) {
      const dx = bank[i][0] - q[0], dz = (bank[i][1] - q[1]) * 0.55;
      const d2 = dx * dx + dz * dz;
      if (d2 < 60) {
        const wi = Math.exp(-d2 / (2 * SIGMA * SIGMA));
        if (wi > 1e-3) { w.push([i, wi]); tot += wi; }
      }
    }
    const qx = px(q[0]), qy = py(q[1]);
    ctx.lineCap = "round";
    for (const [i, wi] of w) {
      const a = wi / tot;
      if (a < 0.006) continue;
      ctx.globalAlpha = Math.min(0.95, 0.18 + a * 6);
      ctx.strokeStyle = C.blue;
      ctx.lineWidth = 0.6 + a * 26;
      ctx.beginPath();
      ctx.moveTo(qx, qy);
      ctx.lineTo(px(bank[i][0]), py(bank[i][1]));
      ctx.stroke();
      ctx.globalAlpha = 0.95;
      ctx.fillStyle = C.blue;
      ctx.beginPath();
      ctx.arc(px(bank[i][0]), py(bank[i][1]), 2.2 + a * 22, 0, 6.2832);
      ctx.fill();
    }

    // trail
    ctx.lineJoin = "round";
    for (let i = 1; i < trail.length; i++) {
      ctx.globalAlpha = (i / trail.length) * 0.85;
      ctx.strokeStyle = C.orange;
      ctx.lineWidth = 1 + (i / trail.length) * 2.6;
      ctx.beginPath();
      ctx.moveTo(px(trail[i - 1][0]), py(trail[i - 1][1]));
      ctx.lineTo(px(trail[i][0]), py(trail[i][1]));
      ctx.stroke();
    }
    // the query
    ctx.globalAlpha = 1;
    ctx.fillStyle = C.orange;
    ctx.strokeStyle = C.ink;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(qx, qy, 8, 0, 6.2832);
    ctx.fill();
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  if (TR.reduced) { for (let i = 0; i < 260; i++) { state = TR.lorenzStep(state, 0.0085 * 3); trail.push([state[0], state[2]]); if (trail.length > TRAIL) trail.shift(); } frame(0); }
  TR.loop(canvas, frame);
  document.addEventListener("tr-theme", () => { if (TR.reduced) frame(0); });
})();
