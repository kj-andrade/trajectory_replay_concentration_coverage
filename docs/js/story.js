/* Figure 1 — "The memory bank". Stored moves appear one by one, then a brand-new state asks: which way next? */
(function () {
  const canvas = document.getElementById("story-canvas");
  if (!canvas) return;
  const C = TR.colors;
  const X0 = -22, X1 = 22, Z0 = 0, Z1 = 52;

  // stored transitions: (state -> where it went next)
  const traj = TR.lorenzTrajectory(2400, 5, 0.006, [2, 3, 18]);
  const rand = TR.rng(11);
  const moves = [];
  for (let i = 0; i < traj.length - 1; i += 19) {
    const a = traj[i], b = traj[i + 1];
    moves.push({ p: [a[0], a[2]], d: [b[0] - a[0], b[2] - a[2]] });
  }
  const N = Math.min(moves.length, 130);
  // the query: a fresh state from a different trajectory, on a clear stretch of the left wing
  const qState = (() => {
    let s = [-8, -9, 30];
    for (let i = 0; i < 6000; i++) {
      s = TR.lorenzStep(s, 0.01);
      if (i > 300 && s[0] < -11 && s[2] > 28 && s[2] < 36) break;
    }
    return s;
  })();
  const q = [qState[0], qState[2]];

  const view = TR.canvas(canvas);
  const px = (x) => 20 + ((x - X0) / (X1 - X0)) * (view.w - 40);
  const py = (z) => view.h - 40 - ((z - Z0) / (Z1 - Z0)) * (view.h - 90);

  const T1 = 7.5, T2 = 10.5, T3 = 13.5, LOOP = 17;
  let clock = 0;

  function arrow(ctx, x, y, dx, dy, w, head) {
    const L = Math.hypot(dx, dy);
    if (L < 0.5) return;
    const ux = dx / L, uy = dy / L;
    ctx.lineWidth = w;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + dx, y + dy);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x + dx, y + dy);
    ctx.lineTo(x + dx - ux * head + uy * head * 0.55, y + dy - uy * head - ux * head * 0.55);
    ctx.lineTo(x + dx - ux * head - uy * head * 0.55, y + dy - uy * head + ux * head * 0.55);
    ctx.closePath();
    ctx.fill();
  }

  const scale = () => (view.w < 520 ? 1.2 : 1.6);

  function draw(t) {
    const ctx = view.ctx;
    ctx.clearRect(0, 0, view.w, view.h);
    const n = Math.floor(Math.min(1, t / T1) ** 1.2 * N);
    const sc = scale();

    // neighbours of the query
    const qx = px(q[0]), qy = py(q[1]);
    const near = [];
    for (let i = 0; i < n; i++) {
      const m = moves[i];
      const d = Math.hypot(px(m.p[0]) - qx, py(m.p[1]) - qy);
      near.push([i, d]);
    }
    near.sort((a, b) => a[1] - b[1]);
    const show = t > T2 ? near.slice(0, 5).map((a) => a[0]) : [];
    const SIG = view.w * 0.06;
    let wsum = 0, ax = 0, ay = 0;
    const wts = show.map((i) => {
      const m = moves[i];
      const d = Math.hypot(px(m.p[0]) - qx, py(m.p[1]) - qy);
      const w = Math.exp(-(d * d) / (2 * SIG * SIG));
      wsum += w; ax += w * m.d[0]; ay += w * m.d[1];
      return w;
    });

    ctx.strokeStyle = C.blue; ctx.fillStyle = C.blue; ctx.lineCap = "round";
    for (let i = 0; i < n; i++) {
      const m = moves[i];
      const fresh = i > n - 7 && t < T1;
      const k = show.indexOf(i);
      const hi = k >= 0;
      ctx.globalAlpha = hi ? 1 : fresh ? 1 : t > T2 ? 0.28 : 0.62;
      const x = px(m.p[0]), y = py(m.p[1]);
      // dot at the stored state, arrow = where it went next
      ctx.beginPath(); ctx.arc(x, y, hi ? 4.6 : 3, 0, 6.2832); ctx.fill();
      arrow(ctx, x, y, m.d[0] * sc * 7, -m.d[1] * sc * 7, hi ? 3.4 : 2, hi ? 10 : 7);
    }
    ctx.globalAlpha = 1;

    // connection lines + vote
    if (t > T2) {
      const f = Math.min(1, (t - T2) / 0.8);
      show.forEach((i, k) => {
        const m = moves[i];
        ctx.globalAlpha = 0.45 * f;
        ctx.strokeStyle = C.blue;
        ctx.setLineDash([4, 5]);
        ctx.lineWidth = 1 + (wts[k] / (wsum || 1)) * 6;
        ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(px(m.p[0]), py(m.p[1])); ctx.stroke();
        ctx.setLineDash([]);
      });
      ctx.globalAlpha = 1;
    }
    if (t > T3 - 0.4 && wsum > 0) {
      const f = Math.min(1, (t - (T3 - 0.4)) / 0.6);
      ctx.fillStyle = C.green; ctx.strokeStyle = C.green; ctx.globalAlpha = f;
      arrow(ctx, qx, qy, (ax / wsum) * sc * 7, (-ay / wsum) * sc * 7, 6.5, 17);
      ctx.globalAlpha = 1;
    }

    // query
    if (t > T1 - 0.2) {
      const f = Math.min(1, (t - (T1 - 0.2)) / 0.5);
      const pulse = 1 + 0.18 * Math.sin(t * 5);
      ctx.globalAlpha = f * 0.35;
      ctx.fillStyle = C.orange;
      ctx.beginPath(); ctx.arc(qx, qy, 18 * pulse, 0, 6.2832); ctx.fill();
      ctx.globalAlpha = f;
      ctx.beginPath(); ctx.fillStyle = C.orange; ctx.arc(qx, qy, 9, 0, 6.2832); ctx.fill();
      ctx.lineWidth = 2.2; ctx.strokeStyle = C.ink; ctx.stroke();
      ctx.globalAlpha = 1;
    }

    // labels
    ctx.font = "700 15px " + "Arial, Helvetica, sans-serif";
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = C.ink;
    ctx.textAlign = "left";
    ctx.fillText("Memory bank: " + n + " stored moves", 22, 30);
    ctx.font = "500 13px " + "Arial, Helvetica, sans-serif";
    ctx.fillStyle = C.muted;
    ctx.fillText("each blue arrow = “from this state, the system moved this way”", 22, 50);

    ctx.font = "700 15px " + "Arial, Helvetica, sans-serif";
    if (t > T1 && t <= T2) {
      ctx.fillStyle = C.orange === "" ? C.ink : C.ink;
      const lab = "A new state appears. Which way should it move next?";
      ctx.textAlign = "center";
      ctx.fillText(lab, view.w / 2, view.h - 14);
    } else if (t > T2 && t <= T3) {
      ctx.fillStyle = C.ink; ctx.textAlign = "center";
      ctx.fillText("Ask the nearest memories…", view.w / 2, view.h - 14);
    } else if (t > T3) {
      ctx.fillStyle = C.green; ctx.textAlign = "center";
      ctx.fillText("…and take a weighted average of where they went.", view.w / 2, view.h - 14);
    }
    ctx.textAlign = "left";
  }

  TR.storyDebug = (t) => { clock = t; draw(t); };
  if (TR.reduced) { draw(T3 + 1); document.addEventListener("tr-theme", () => draw(T3 + 1)); view.ctx; return; }
  TR.loop(canvas, (dt) => { clock = (clock + dt) % LOOP; draw(clock); });
})();
