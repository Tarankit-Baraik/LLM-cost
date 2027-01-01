// Charts as SVG, with a canvas layer for thousands of points. Each takes options and returns an element that redraws with its width.
const HUES = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)", "var(--c6)", "var(--c7)", "var(--c8)"], GREY = "var(--mute)";
/** A name keeps its colour on every chart. Beyond eight names the rest are grey. */
const paint = names => Object.fromEntries(names.map((n, i) => [n, HUES[i] || GREY]));
const real = c => c.startsWith("var(") ? getComputedStyle(document.documentElement).getPropertyValue(c.slice(4, -1)).trim() : c;
const clip = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;
const mix = (color, share) => `color-mix(in oklab, ${color} ${Math.round(100 * Math.max(0, Math.min(1, share)))}%, transparent)`;

// ---- redraw on resize and on theme change ----
const alive = new Set();
const sizes = new ResizeObserver(list => { for (const { target, contentRect } of list) if (Math.round(contentRect.width) !== target.was) { target.was = Math.round(contentRect.width); if (target.was) target.redraw(); } });
function chart(label, draw) {
  const el = h("div", { class: "chart", role: "img", "aria-label": label });
  el.redraw = () => { if (el.clientWidth) draw(el, el.clientWidth); };
  sizes.observe(el); alive.add(new WeakRef(el));
  return el;
}
function redrawAll() { for (const r of alive) { const el = r.deref(); el?.isConnected ? el.redraw() : alive.delete(r); } }

// ---- tooltip ----
const tip = h("div", { class: "tip", role: "status", hidden: true });
function showTip(x, y, html) {
  tip.innerHTML = html; tip.hidden = false;
  const w = tip.offsetWidth, t = tip.offsetHeight;
  tip.style.transform = `translate(${Math.max(8, Math.min(innerWidth - w - 8, x + 14))}px,${y - t - 14 < 8 ? y + 18 : y - t - 14}px)`;
}
/** A lifted finger also counts as leaving, so a tapped tip stays until the next tap or scroll. */
const hideTip = e => { if (e?.pointerType !== "touch") tip.hidden = true; };
const say = (title, ...lines) => `<b>${esc(title)}</b>${lines.filter(Boolean).map(l => `<span>${esc(l)}</span>`).join("")}`;

// ---- scales ----
function ticks(lo, hi, n) {
  const raw = (hi - lo) / n || 1, p = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].reduce((a, b) => Math.abs(Math.log(b * p / raw)) < Math.abs(Math.log(a * p / raw)) ? b : a) * p, out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(Math.abs(v) < step / 1e6 ? 0 : +v.toPrecision(12));
  return out;
}
function scale(a, from, to, values) {
  let lo = a.min ?? Math.min(...values), hi = a.max ?? Math.max(...values);
  if (a.log) {
    const f = Math.log(lo), g = Math.log(hi) - f || 1, s = v => from + (Math.log(v) - f) / g * (to - from);
    let t = []; for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++) for (const m of [1, 2, 5]) t.push(+(m * 10 ** p).toPrecision(6));
    t = t.filter(v => v >= lo * 0.999 && v <= hi * 1.001);
    const room = Math.abs(to - from) / (a.room || 46);
    if (t.length > room) t = t.filter(v => +v.toExponential().split("e")[0] === 1);
    while (t.length > room) t = t.filter((_, i) => i % 2 === 0);
    return Object.assign(s, { ticks: t, lo, hi });
  }
  if (lo === hi) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * 0.04; if (a.min == null) lo -= pad; if (a.max == null) hi += pad;
  const t = ticks(lo, hi, Math.max(2, Math.abs(to - from) / (a.room || 80)));
  // Decimals that the distance between ticks needs, so that two ticks never show the same number.
  return Object.assign(v => from + (v - lo) / (hi - lo) * (to - from), { ticks: t, digits: t.length > 1 ? Math.max(0, -Math.floor(Math.log10(t[1] - t[0]) + 1e-9)) : 0, lo, hi });
}
const span_ = (pts, i) => { let lo = Infinity, hi = -Infinity; for (const p of pts) for (const v of Array.isArray(p[i]) ? p[i] : [p[i]]) if (v != null && !Number.isNaN(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } return [lo, hi]; };
const text = (x, y, s, more = "") => `<text x="${x.toFixed(1)}" y="${y.toFixed(1)}" ${more}>${esc(s)}</text>`;

/** The name of the x axis, on as many lines as the width needs. */
function foot(label, W, R) {
  const room = Math.max(12, Math.floor((W - R) / 6.3)), lines = [""];
  for (const w of (label || "").split(" ")) lines.at(-1).length + w.length > room ? lines.push(w) : lines.push((lines.pop() + " " + w).trim());
  return { more: 15 * (lines.length - 1), draw: y => lines.map((l, i) => text(W - R, y + 15 * i, l, 'text-anchor="end" class="axis"')).join("") };
}

/**
 * Lines, areas, dots, columns on two axes.
 * marks: {type: line|dots|cols|band, pts: [[x, y, tip]], color, name, dash, area, step, r, alpha, paint: i => color, label}
 * refs: {x|y, name}; cross: one tooltip for all lines at the same x.
 */
function xy(label, o) {
  let under;
  const el = chart(label, (el, W) => {
    const small = W < 560, R = o.right ?? 14, axis = foot(o.x.label, W, R), B = 46 + axis.more, H = (o.y.names && small ? o.y.names.length * 46 + 76 : o.h || Math.min(460, Math.max(280, W * 0.5))) + axis.more, yfmt = o.y.fmt || compact, xfmt = o.x.fmt || compact;
    const marks = o.marks.filter(m => m.pts.length), ys = marks.flatMap(m => span_(m.pts, 1)).concat((o.refs || []).filter(r => r.y != null).map(r => r.y));
    const pre = scale(o.y, H, 0, ys), names = o.y.names, L = names ? (small ? 4 : Math.min(W * 0.36, 14 + 7 * Math.max(...names.map(n => n[1].length)))) : o.y.hide ? 8 : 14 + 7.2 * Math.max(...pre.ticks.map(t => yfmt(t, pre.digits).length)), T = 30;
    const x = scale(o.x, L, W - R, marks.flatMap(m => span_(m.pts, 0))), y = scale(o.y, H - B, T, ys);
    let s = names ? names.map(([v, n]) => small ? text(0, y(v + 0.5) + 4, clip(n, Math.floor(W / 7)), 'class="key"') : text(0, y(v) + 4, clip(n, Math.floor((L - 10) / 6.6)), 'class="key"')).join("") : o.y.hide ? "" : y.ticks.map(t => `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(t)}" y2="${y(t)}"/>` + text(L - 8, y(t) + 4, yfmt(t, y.digits), 'text-anchor="end"')).join("");
    if (o.x.names) s += o.x.names.map(([v, n], i) => i % Math.ceil(o.x.names.length / ((W - L) / (o.x.room || 70))) ? "" : text(x(v), H - B + 20, n, 'text-anchor="middle"')).join("");
    else s += x.ticks.map(t => text(x(t), H - B + 20, xfmt(t, x.digits), 'text-anchor="middle"')).join("");
    s += axis.draw(H - B + 40) + text(0, 14, o.y.label || "", 'class="axis"');
    const defs = [], canvas = marks.filter(m => m.type === "dots" && m.pts.length > 900);
    marks.forEach((m, i) => {
      const at = m.pts.filter(p => p[1] != null && !Number.isNaN(p[1]));
      if (m.type === "line") {
        const path = at.map((p, j) => (j ? (m.step ? `H${x(p[0]).toFixed(1)}V` : "L" + x(p[0]).toFixed(1) + " ") : "M" + x(p[0]).toFixed(1) + " ") + y(p[1]).toFixed(1)).join("");
        if (m.area) {
          const id = `g${++ids}`, base = y(Math.max(y.lo, m.area === true ? y.lo : m.area));
          defs.push(`<linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${m.color}" stop-opacity=".42"/><stop offset="1" stop-color="${m.color}" stop-opacity="0"/></linearGradient>`);
          s += `<path d="${path}V${base}H${x(at[0][0])}Z" fill="url(#${id})"/>`;
        }
        s += `<path d="${path}" fill="none" stroke="${m.color}" stroke-width="${m.width || 2}" stroke-linejoin="round" stroke-linecap="round" ${m.dash ? 'stroke-dasharray="6 5"' : ""}/>`;
        if (m.dots) s += at.map(p => `<circle cx="${x(p[0])}" cy="${y(p[1])}" r="4.5" fill="${m.color}" class="ring"/>`).join("");
        if (m.label) { const p = at.at(-1); s += text(x(p[0]) + 8, y(p[1]) + 4, m.label, 'class="key"'); }
      } else if (m.type === "cols") {
        const gap = x(at[1]?.[0] ?? 1) - x(at[0][0]), w = m.w ? Math.min(m.w, 0.7 * gap) : gap;
        s += at.map(p => { const top = y(p[1]), h0 = y(y.lo) - top; return h0 > 0.2 ? `<rect x="${(x(p[0]) - (m.w ? w / 2 : 0) + 0.75).toFixed(1)}" y="${top.toFixed(1)}" width="${Math.max(1, w - 1.5).toFixed(1)}" height="${h0.toFixed(1)}" rx="${Math.min(3, w / 3).toFixed(1)}" fill="${m.color}" opacity="${m.alpha || 1}"/>` : ""; }).join("");
      } else if (m.type === "band") s += `<path d="${at.map((p, j) => (j ? "L" : "M") + x(p[0]) + " " + y(p[1][0])).join("")}${[...at].reverse().map(p => "L" + x(p[0]) + " " + y(p[1][1])).join("")}Z" fill="${m.color}" opacity=".16"/>`;
      else if (!canvas.includes(m)) s += at.map((p, j) => `<circle cx="${x(p[0]).toFixed(1)}" cy="${y(p[1]).toFixed(1)}" r="${typeof m.r === "function" ? m.r(p) : m.r || 5}" fill="${m.paint ? m.paint(j) : m.color}" opacity="${m.alpha || 1}" class="ring"/>`).join("");
      for (const [j, name, dx = 0, dy = -12, anchor = "middle"] of small ? (m.tags || []).filter(t => t[5]) : m.tags || []) { const p = m.pts[j]; if (!p) continue; const flip = anchor === "start" && x(p[0]) + dx + 7 * name.length > W; s += text(x(p[0]) + (flip ? -dx : dx), y(p[1]) + dy, name, `class="key" text-anchor="${flip ? "end" : anchor}"`); }
    });
    for (const r of o.refs || []) s += r.x != null ? `<line class="ref" x1="${x(r.x)}" x2="${x(r.x)}" y1="${T}" y2="${H - B}"/>` + text(x(r.x) + 6, T + 10, r.name || "") : `<line class="ref" x1="${L}" x2="${W - R}" y1="${y(r.y)}" y2="${y(r.y)}"/>` + text(W - R, y(r.y) - 6, r.name || "", 'text-anchor="end"');
    el.innerHTML = `<svg width="${W}" height="${H}" aria-hidden="true"><defs>${defs.join("")}</defs>${s}<g class="hover"></g></svg>`;
    if (canvas.length) {
      under = h("canvas", { "aria-hidden": "true" }); el.prepend(under);
      const dpr = Math.min(2, devicePixelRatio), c = under.getContext("2d");
      under.width = W * dpr; under.height = H * dpr; under.style.width = W + "px"; under.style.height = H + "px"; c.scale(dpr, dpr);
      for (const m of canvas) {
        const r = m.r || 2.2, tint = {};
        c.globalAlpha = m.alpha || 0.45;
        m.pts.forEach((p, j) => { if (Number.isNaN(p[1]) || Number.isNaN(p[0])) return; const k = m.paint ? m.paint(j) : m.color; c.fillStyle = tint[k] ??= real(k); c.fillRect(x(p[0]) - r, y(p[1]) - r, 2 * r, 2 * r); });
      }
    }
    const g = el.querySelector(".hover"), lines = marks.filter(m => m.type === "line" && m.name && !m.mute), spots = marks.filter(m => m.type !== "line" && m.type !== "band").flatMap(m => m.pts.map((p, j) => [x(p[0]) + (m.type === "cols" && !m.w ? (x(m.pts[1]?.[0] ?? 1) - x(m.pts[0][0])) / 2 : 0), y(p[1]), m, p, j]));
    const leave = e => { if (e?.pointerType !== "touch") g.innerHTML = ""; hideTip(e); };
    el.onpointerleave = leave;
    el.onpointermove = el.onpointerdown = e => {
      const box = el.getBoundingClientRect(), mx = e.clientX - box.left, my = e.clientY - box.top;
      if (o.cross && lines.length) {
        let best, near = Infinity;
        for (const p of lines[0].pts) { const d = Math.abs(x(p[0]) - mx); if (d < near) { near = d; best = p[0]; } }
        const hit = lines.map(m => [m, m.pts.reduce((a, b) => Math.abs(b[0] - best) < Math.abs(a[0] - best) ? b : a)]);
        g.innerHTML = `<line class="cross" x1="${x(best)}" x2="${x(best)}" y1="${T}" y2="${H - B}"/>` + hit.map(([m, p]) => `<circle cx="${x(p[0])}" cy="${y(p[1])}" r="5" fill="${m.color}" class="ring"/>`).join("");
        return showTip(e.clientX, e.clientY, say((o.x.title || xfmt)(best, x.digits), ...hit.slice(0, 8).map(([m, p]) => `${m.name}: ${p[2] ?? yfmt(p[1], y.digits + 1)}`)));
      }
      let best, near = 30 ** 2;
      for (const p of spots) { const col = p[2].type === "cols", d = (p[0] - mx) ** 2 + (col ? 0 : (p[1] - my) ** 2); if (d < near) { near = d; best = p; } }
      if (!best) return leave();
      g.innerHTML = best[2].type === "cols" ? "" : `<circle cx="${best[0]}" cy="${best[1]}" r="${(typeof best[2].r === "function" ? best[2].r(best[3]) : best[2].r || 5) + 4}" class="halo"/>`;
      const t = best[3][2]; showTip(e.clientX, e.clientY, typeof t === "function" ? t(best[4]) : t ?? say(xfmt(best[3][0], x.digits + 1), yfmt(best[3][1], y.digits + 1)));
    };
  });
  return el;
}

/** One row per name: a bar from 0 (or `from`), or a dot with an interval. rows: {name, v, lo, hi, from, color, tip, text} or {name, parts: [...]}. stack puts all parts on one line. */
function lanes(label, o) {
  return chart(label, (el, W) => {
    const wide = W >= 620, L = wide ? Math.min(W * 0.36, 14 + 7 * Math.max(...o.rows.map(r => r.name.length))) : 0, R = o.values === false ? 14 : o.ends || 62;
    const many = Math.max(...o.rows.map(r => r.parts?.length || 1)), thick = o.stack ? 18 : many > 1 ? (o.kind === "dot" ? 11 : 15) : o.kind === "dot" ? 16 : 14, pad = wide ? 12 : 30, row = (o.stack ? 1 : many) * thick + (many > 1 ? 6 : 0) + pad, T = 8 + (o.head || o.refs ? 22 : 0), axis = foot(o.x?.label, W, R), end = T + o.rows.length * row + 2, H = o.x?.hide ? end + 6 : end + 44 + axis.more;
    const all = o.rows.flatMap(r => (r.parts || [r]).flatMap(p => [p.v, p.lo, p.hi, p.from].filter(v => v != null))), zero = o.zero ?? 0;
    const x = scale({ room: wide ? 100 : 70, ...o.x, min: o.x?.min ?? Math.min(zero, ...all), max: o.x?.max ?? Math.max(zero, ...all) * (Math.max(...all) > 0 && o.kind === "dot" ? 1.05 : 1) }, L + 4, W - R), fmt = o.x?.fmt || compact;
    let s = o.x?.hide ? "" : x.ticks.map(t => `<line class="${t === zero && o.kind === "dot" ? "base" : "grid"}" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${end}"/>` + text(x(t), end + 18, fmt(t, x.digits), 'text-anchor="middle"')).join("") + axis.draw(end + 38);
    if (o.head) s += text(x(zero) - 10, 14, o.head[0], 'text-anchor="end" class="axis"') + text(x(zero) + 10, 14, o.head[1], 'class="axis"');
    for (const r of o.refs || []) s += `<line class="ref" x1="${x(r.x)}" x2="${x(r.x)}" y1="${T}" y2="${end}"/>` + text(x(r.x), 14, r.name, 'text-anchor="middle"');
    const tips = [];
    o.rows.forEach((r, i) => {
      const y0 = T + i * row, parts = r.parts || [r], top = y0 + (wide ? pad / 2 : pad - 8);
      s += wide ? text(0, top + ((o.stack ? 1 : parts.length) * thick) / 2 + 4, clip(r.name, Math.floor((L - 10) / 6.6)), 'class="key"') : text(0, y0 + 14, clip(r.name, Math.floor(W / 7)), 'class="key"');
      parts.forEach((p, j) => {
        const y = top + (o.stack ? 0 : j * thick), mid = y + thick / 2, k = p.color || HUES[0];
        if (p.v == null) return;
        if (o.kind === "dot") s += `<line x1="${x(p.lo)}" x2="${x(p.hi)}" y1="${mid}" y2="${mid}" stroke="${k}" stroke-width="2" stroke-linecap="round"/><circle cx="${x(p.v)}" cy="${mid}" r="5" fill="${k}" class="ring"/>`;
        else { const a = x(p.from ?? zero), b = x(p.v), w = Math.max(1.5, Math.abs(b - a)); s += `<rect x="${Math.min(a, b)}" y="${y + 1}" width="${w}" height="${thick - 2}" rx="${Math.min(4, w / 2)}" fill="${k}"/>`; }
        if (o.stack) { tips.push([y - pad / 2, y + thick + pad / 2, p.tip, x(p.from ?? zero), x(p.v)]); return; }
        if (o.values !== false) s += text(x(o.kind === "dot" ? p.hi : Math.max(p.v, p.from ?? zero)) + 8, mid + 4, p.text ?? fmt(p.v), 'class="val"');
        tips.push([y - (j ? 0 : pad), y + thick + (j < parts.length - 1 ? 0 : pad), p.tip || say(r.name, p.lo != null ? span([p.v, p.lo, p.hi], 2) : (o.x?.fmt || auto)(p.v))]);
      });
    });
    el.innerHTML = `<svg width="${W}" height="${H}" aria-hidden="true">${s}</svg>`;
    el.onpointerleave = hideTip;
    el.onpointermove = el.onpointerdown = e => { const r = el.getBoundingClientRect(), y = e.clientY - r.top, mx = e.clientX - r.left, hit = tips.find(t => y >= t[0] && y < t[1] && (t[3] == null || (mx >= t[3] && mx < t[4]))); hit ? showTip(e.clientX, e.clientY, hit[2]) : hideTip(); };
  });
}

/** A grid of values. Single hue for size; two hues around a neutral middle when `zero` is set. */
function heat(label, o) {
  const grid = h("div", { class: "heat-scroll", tabindex: 0, role: "region", "aria-label": label });
  const flat = o.values.flat().filter(v => v != null), lo = o.min ?? Math.min(...flat), hi = o.max ?? Math.max(...flat), far = Math.max(Math.abs(lo), Math.abs(hi)) || 1, fmt = o.fmt || compact;
  const back = v => v == null ? "transparent" : o.zero ? mix(v < 0 ? "var(--c1)" : "var(--c2)", 0.72 * Math.abs(v) / far) : mix(o.color || "var(--c1)", 0.06 + 0.66 * (v - lo) / (hi - lo || 1));
  grid.innerHTML = `<table class="heat${o.tight ? " tight" : ""}"><thead><tr><td></td>${o.cols.map(c => `<th scope="col"><span>${esc(c)}</span></th>`).join("")}</tr></thead><tbody>${o.rows.map((r, i) =>
    `<tr><th scope="row">${esc(r)}</th>${o.values[i].map((v, j) => `<td style="background:${back(v)}" data-i="${i}" data-j="${j}">${o.tight ? "" : v == null ? "–" : esc(fmt(v))}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  grid.addEventListener("pointermove", e => { const c = e.target.closest("td[data-i]"); c ? showTip(e.clientX, e.clientY, say(o.rows[c.dataset.i], `${o.cols[c.dataset.j]}: ${o.values[c.dataset.i][c.dataset.j] == null ? "–" : fmt(o.values[c.dataset.i][c.dataset.j])}`)) : hideTip(); });
  grid.addEventListener("pointerleave", hideTip);
  grid.addEventListener("scroll", () => grid.classList.toggle("moved", grid.scrollLeft > 0), { passive: true });
  return grid;
}

/** Flows between columns of named boxes. columns: [[{id, name, v}]], flows: [{from, to, v}] */
function flow(label, o) {
  return chart(label, (el, W) => {
    const H = o.h || 360, small = W < 620, bar = small ? 10 : 14, gap = 14, all = o.columns[0].reduce((a, b) => a + b.v, 0), room = H - 30 - gap * (Math.max(...o.columns.map(c => c.length)) - 1), at = {}, tips = [];
    o.columns.forEach((c, i) => { let y = 20; const X = i * (W - bar - (small ? 96 : 190)) / (o.columns.length - 1); c.forEach((b, j) => { const t = Math.max(2, b.v / all * room); at[b.id] = { x: X, y, t, in: y, out: y, color: b.color || HUES[j], ...b }; y += t + gap; }); });
    let s = "", defs = "";
    for (const f of o.flows) {
      const a = at[f.from], b = at[f.to], t = f.v / all * room, x0 = a.x + bar, x1 = b.x, m = (x0 + x1) / 2, id = `f${++ids}`;
      defs += `<linearGradient id="${id}" gradientUnits="userSpaceOnUse" x1="${x0}" x2="${x1}"><stop stop-color="${a.color}"/><stop offset="1" stop-color="${b.color}"/></linearGradient>`;
      s += `<path data-t="${tips.push(say(`${a.name} to ${b.name}`, `${num(f.v)} ${o.unit}`)) - 1}" d="M${x0} ${a.out}C${m} ${a.out} ${m} ${b.in} ${x1} ${b.in}V${b.in + t}C${m} ${b.in + t} ${m} ${a.out + t} ${x0} ${a.out + t}Z" fill="url(#${id})" class="stream"/>`;
      a.out += t; b.in += t;
    }
    for (const b of Object.values(at)) s += `<rect x="${b.x}" y="${b.y}" width="${bar}" height="${b.t}" rx="3" fill="${b.color}"/>` + text(b.x + bar + 8, b.y + Math.min(b.t / 2 + 4, b.t + 8), b.name, 'class="key"') + (b.t > 26 ? text(b.x + bar + 8, b.y + b.t / 2 + 20, num(b.v)) : "");
    el.innerHTML = `<svg width="${W}" height="${H}" aria-hidden="true"><defs>${defs}</defs>${s}</svg>`;
    el.onpointerleave = hideTip;
    el.onpointermove = el.onpointerdown = e => { const p = e.target.closest?.("[data-t]"); p ? showTip(e.clientX, e.clientY, tips[p.dataset.t]) : hideTip(); };
  });
}

/** Box or violin per group. groups: [{name, values (sorted), color}] */
function spreads(label, o) {
  return chart(label, (el, W) => {
    const wide = W >= 620, L = wide ? 130 : 0, row = wide ? 46 : 62, H = o.groups.length * row + 52, x = scale(o.x, L + 6, W - 14, o.groups.flatMap(g => [g.values[0], g.values.at(-1)]));
    let s = x.ticks.map(t => `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="0" y2="${H - 44}"/>` + text(x(t), H - 26, (o.x.fmt || compact)(t), 'text-anchor="middle"')).join("") + text(W - 14, H - 6, o.x.label, 'text-anchor="end" class="axis"');
    const tips = o.groups.map((g, i) => {
      const q = p => quantile(g.values, p), [a, m, b] = [q(0.25), q(0.5), q(0.75)], mid = i * row + row / 2 + (wide ? 0 : 8), low = g.values.find(v => v >= a - 1.5 * (b - a)), high = g.values.findLast(v => v <= b + 1.5 * (b - a));
      s += wide ? text(0, mid + 4, clip(g.name, 18), 'class="key"') : text(0, i * row + 14, g.name, 'class="key"');
      if (o.violin) { const k = density(g.values, 80), top = Math.max(...k[1]); s += `<path d="${k[0].map((v, j) => (j ? "L" : "M") + x(v).toFixed(1) + " " + (mid - 17 * k[1][j] / top).toFixed(1)).join("")}${[...k[0].keys()].reverse().map(j => "L" + x(k[0][j]).toFixed(1) + " " + (mid + 17 * k[1][j] / top).toFixed(1)).join("")}Z" fill="${g.color}" opacity=".35"/>`; }
      else s += `<line x1="${x(low)}" x2="${x(high)}" y1="${mid}" y2="${mid}" stroke="${g.color}" stroke-width="2"/>` + g.values.filter(v => v < low || v > high).filter((_, j, l) => j % Math.ceil(l.length / 150) === 0).map(v => `<circle cx="${x(v).toFixed(1)}" cy="${mid}" r="2" fill="${g.color}" opacity=".4"/>`).join("");
      const t = o.violin ? 5 : 11;
      s += `<rect x="${x(a)}" y="${mid - t}" width="${Math.max(2, x(b) - x(a))}" height="${2 * t}" rx="4" fill="${g.color}"/><line x1="${x(m)}" x2="${x(m)}" y1="${mid - t}" y2="${mid + t}" stroke="var(--bg)" stroke-width="2.5"/>`;
      return say(g.name, `Median ${auto(+m.toPrecision(4))}`, `Middle half ${auto(+a.toPrecision(4))} to ${auto(+b.toPrecision(4))}`, `${num(g.values.length)} votes`);
    });
    el.innerHTML = `<svg width="${W}" height="${H}" aria-hidden="true">${s}</svg>`;
    el.onpointerleave = hideTip;
    el.onpointermove = el.onpointerdown = e => { const i = Math.floor((e.clientY - el.getBoundingClientRect().top) / row); tips[i] ? showTip(e.clientX, e.clientY, tips[i]) : hideTip(); };
  });
}

// ---- statistics used by the interactive charts ----
const quantile = (sorted, p) => { const i = (sorted.length - 1) * p, k = Math.floor(i); return sorted[k] + (i - k) * ((sorted[k + 1] ?? sorted[k]) - sorted[k]); };
const sorted = a => Float32Array.from(a).sort();
const mean = a => { let t = 0; for (const v of a) t += v; return t / a.length; };
const deviation = a => { const m = mean(a); let t = 0; for (const v of a) t += (v - m) ** 2; return Math.sqrt(t / (a.length - 1)); };
function bins(values, n, lo, hi) { const out = new Array(n).fill(0), w = (hi - lo) / n || 1; for (const v of values) if (v >= lo && v <= hi) out[Math.min(n - 1, Math.floor((v - lo) / w))]++; return out.map((c, i) => [lo + i * w, c]); }
/** Gaussian kernel density with Scott's bandwidth, on a fine histogram so it stays fast. */
function density(values, points = 160) {
  const s = deviation(values) * values.length ** -0.2 || 1e-6, lo = values[0] - 2 * s, hi = values.at(-1) + 2 * s, fine = bins(values, 600, lo, hi), w = (hi - lo) / 600, xs = [], ys = [];
  for (let i = 0; i <= points; i++) { const at = lo + (hi - lo) * i / points; let t = 0; for (const [v, c] of fine) if (c) { const z = (at - v - w / 2) / s; if (z * z < 30) t += c * Math.exp(-z * z / 2); } xs.push(at); ys.push(t / (values.length * s * 2.5066)); }
  return [xs, ys];
}
/** Quantile of the standard normal distribution (Acklam's formula, error below 1e-8 for this use). */
function probit(p) {
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239], b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572],
    c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783], d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  if (p > 0.5) return -probit(1 - p);
  if (p < 0.02425) { const q = Math.sqrt(-2 * Math.log(p)); return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
  const q = p - 0.5, r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}
