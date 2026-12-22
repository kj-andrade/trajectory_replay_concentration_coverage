(function () {
  // keep in-figure text readable on small screens: scale it up as the figure shrinks
  if ("ResizeObserver" in window) {
    const ro = new ResizeObserver((es) => es.forEach((e) => {
      const svg = e.target, vb = svg.viewBox.baseVal;
      if (!vb || !vb.width) return;
      const k = Math.min(1.9, Math.max(1, vb.width / e.contentRect.width * 0.82));
      svg.style.setProperty("--k", k.toFixed(2));
    }));
    document.querySelectorAll(".fig svg").forEach((s) => ro.observe(s));
  }

  // copy buttons
  const legacyCopy = (text) => {
    const ta = document.createElement("textarea");
    ta.value = text; ta.setAttribute("readonly", ""); ta.style.cssText = "position:fixed;top:0;left:0;opacity:0";
    document.body.appendChild(ta); ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
    document.body.removeChild(ta);
    return ok;
  };
  document.querySelectorAll(".copy").forEach((b) =>
    b.addEventListener("click", () => {
      const t = document.getElementById(b.dataset.target).innerText;
      const done = (ok) => { b.textContent = ok ? "Copied" : "Select and copy by hand"; setTimeout(() => (b.textContent = "Copy"), 2200); };
      const viaApi = navigator.clipboard && window.isSecureContext ? navigator.clipboard.writeText(t).then(() => true, () => legacyCopy(t)) : Promise.resolve(legacyCopy(t));
      viaApi.then(done);
    })
  );
})();
