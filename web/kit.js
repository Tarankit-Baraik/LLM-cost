// Small building blocks: elements, numbers, controls, tables, data loading.
const esc = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "html") e.innerHTML = v;
    else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat(Infinity).filter(x => x != null && x !== false));
  return e;
}
const links = s => s.replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
const md = s => links(esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>"));

// ---- numbers ----
const num = (x, d = 0) => x == null || Number.isNaN(x) ? "–" : x.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }).replace("-", "−");
const plus = (x, d = 1) => (x > 0 ? "+" : "") + num(x, d);
const pct = (x, d = 0) => num(x, d) + "%";
const usd = x => x == null ? "–" : "$" + (x >= 100 ? num(x) : x >= 1 ? num(x, 2) : x.toLocaleString("en-US", { maximumSignificantDigits: 2 }));
const usdTick = x => "$" + compact(x);
const span = (c, d = 1) => `${num(c[0], d)} [${num(c[1], d)}, ${num(c[2], d)}]`;
const compact = x => Math.abs(x) >= 1e4 ? x.toLocaleString("en-US", { notation: "compact" }) : x.toLocaleString("en-US", { maximumSignificantDigits: 3 }).replace("-", "−");
const auto = x => x == null ? "–" : typeof x === "boolean" ? (x ? "yes" : "no") : typeof x !== "number" ? String(x) : Number.isInteger(x) ? num(x) : x.toLocaleString("en-US", { maximumSignificantDigits: 4 }).replace("-", "−");

// ---- data ----
let BASE = "app/static/data/", VERSION = "";
const store = {};
function load(name) {
  // Streamlit sends no cache rule. The version in the address makes a stored copy safe to use.
  const get = cache => fetch(`${BASE}${name}.gz?v=${VERSION}`, { cache }), page = r => r.headers.get("content-type")?.includes("html");
  return store[name] ??= get("force-cache").then(async r => {
    // A server that does not serve static files answers with its own page. Never keep such a copy.
    if (!r.ok || page(r)) r = await get("reload");
    if (!r.ok || page(r)) throw new Error(`${name}: ${r.ok ? "the server sent a page instead of data. Restart it, so that it reads .streamlit/config.toml" : `status ${r.status}`}`);
    const raw = await r.arrayBuffer(), magic = new Uint8Array(raw, 0, 2);
    // Some proxies unpack the file on the way, so look at the bytes, not at the name.
    const body = magic[0] === 31 && magic[1] === 139 ? new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"))) : new Response(raw);
    return name.endsWith(".json") ? body.json() : body.arrayBuffer();
  }).catch(e => { delete store[name]; throw e; });
}
/** Columns of a packed table: numbers as Float32Array, groups as {codes, levels}. */
function unpack(head, buffer) {
  const out = { rows: head.rows, groups: {}, numbers: {} };
  let at = 0;
  for (const c of head.columns) {
    if (c.levels) { out.groups[c.name] = { levels: c.levels, codes: new Uint8Array(buffer, at, head.rows) }; at += head.rows; continue; }
    const raw = new Uint16Array(buffer, at, head.rows), step = (c.max - c.min) / 65534;
    out.numbers[c.name] = Float32Array.from(raw, v => v === 65535 ? NaN : c.min + v * step);
    at += 2 * head.rows;
  }
  return out;
}

// ---- controls ----
let ids = 0;
const choice = o => Array.isArray(o) ? o : [o, o];
function seg(label, options, value, on) {
  const name = `s${++ids}`;
  return h("fieldset", { class: "seg" }, h("legend", {}, label), h("div", { class: "seg-row" }, options.map(choice).map(([v, text]) =>
    h("label", {}, h("input", { type: "radio", name, value: v, checked: v === value, onchange: () => on(v) }), h("span", {}, text)))));
}
function pick(label, options, value, on) {
  const list = options.map(choice), box = h("select", { onchange: e => on(list[e.target.selectedIndex][0]) }, list.map(([v, text]) => h("option", { selected: v === value }, text)));
  return h("label", { class: "field" }, h("span", {}, label), box);
}
function slide(label, min, max, step, value, show, on) {
  const out = h("output", {}, show(value));
  return h("label", { class: "field slide" }, h("span", {}, label, " ", out), h("input", { type: "range", min, max, step, value, oninput: e => { out.textContent = show(+e.target.value); on(+e.target.value); } }));
}
function many(label, options, chosen, on, limit = Infinity) {
  const set = new Set(chosen), list = options.map(choice), head = h("summary", {});
  const name = () => head.textContent = `${label}: ${set.size === list.length ? "all" : set.size + " of " + list.length}`;
  const boxes = list.map(([v, text]) => h("label", {}, h("input", { type: "checkbox", checked: set.has(v), onchange: e => {
    if (e.target.checked && set.size >= limit) { e.target.checked = false; return; }
    e.target.checked ? set.add(v) : set.delete(v); name(); on(list.map(o => o[0]).filter(o => set.has(o)));
  } }), text));
  name();
  return h("details", { class: "many" }, head, h("div", {}, limit < Infinity && h("small", {}, `Up to ${limit}`), boxes));
}
const controls = (...kids) => h("div", { class: "controls" }, kids);

// ---- layout ----
const block = (title, lead, ...kids) => h("section", { class: "block" }, h("h2", {}, title), lead && h("p", { class: "lead", html: lead }), kids);
const note = html => h("p", { class: "note", html });
/** A closed section. Its content is built on first opening, so long tables cost nothing until someone wants them. */
function more(title, ...make) {
  const box = h("div", { class: "more-body" });
  const d = h("details", { class: "more" }, h("summary", {}, title), box);
  d.addEventListener("toggle", () => { if (d.open && !box.childNodes.length) box.append(...make.map(f => typeof f === "function" ? f() : f).flat()); });
  return d;
}
/** Scrolls there, at once for people who asked for less motion. */
/** Eases the mouse wheel: the page follows the wheel over a moment instead of in steps. */
function smooth(root) {
  const EASE = 90, calm = matchMedia("(prefers-reduced-motion: reduce)");  // ms; larger is softer and slower
  let goal = 0, at = 0, last = 0, raf = 0;
  const inner = (e, page) => { for (let n = e.target; n && n !== page; n = n.parentElement) if (n.scrollHeight > n.clientHeight + 1 && /auto|scroll/.test(getComputedStyle(n).overflowY)) return true; };
  for (const k of ["keydown", "pointerdown"]) addEventListener(k, () => { cancelAnimationFrame(raf); raf = 0; }, true);
  root.addEventListener("wheel", e => {
    const page = root.closest('[data-testid="stMain"]'), dy = e.deltaY;  // Firefox gives pixels only if deltaY is read before deltaMode
    if (!page || calm.matches || e.ctrlKey || e.shiftKey || !e.cancelable || Math.abs(e.deltaX) > Math.abs(dy) || inner(e, page)) return;
    e.preventDefault();
    if (!raf) { goal = at = page.scrollTop; last = performance.now(); }
    goal = Math.max(0, Math.min(page.scrollHeight - page.clientHeight, goal + dy * (e.deltaMode === 2 ? page.clientHeight : 1)));
    const step = now => {
      if (Math.abs(page.scrollTop - at) > 2) { raf = 0; return; }  // something else moved the page, such as a new page opening: let it
      at += (goal - at) * (1 - Math.exp(-Math.max(0, now - last) / EASE)); last = now;
      const done = Math.abs(goal - at) < .5; if (done) at = goal;
      page.scrollTop = at;
      raf = done ? 0 : requestAnimationFrame(step);
    };
    raf ||= requestAnimationFrame(step);
  }, { passive: false });
}
const glide = e => e.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
const figure = (title, body, caption) => h("figure", { class: "figure" }, title && h("figcaption", {}, title), body, caption && note(caption));
const stats = (...items) => h("dl", { class: "stats" }, items.map(([value, label]) => h("div", {}, h("dd", {}, value), h("dt", {}, label))));
const legend = items => h("ul", { class: "legend" }, items.map(([name, color, kind]) => h("li", {}, h("i", { class: kind || "dot", style: `--c:${color}` }), name)));

// ---- tables ----
/** cols: [key or function, heading, format]. Click a heading to sort. Long tables get a search box and open in full on request. */
function table(rows, cols, { name = "table", first = 12 } = {}) {
  const get = (r, c) => typeof c[0] === "function" ? c[0](r) : r[c[0]], text = (r, c) => (c[2] || auto)(get(r, c), r);
  let sort = null, down = true, all = false, query = "";
  const body = h("tbody"), foot = h("div", { class: "table-foot" });
  const heads = cols.map((c, i) => h("th", { scope: "col" }, h("button", { type: "button", onclick: () => { down = sort === i ? !down : typeof get(rows[0], c) === "number" || Array.isArray(get(rows[0], c)); sort = i; draw(); } }, c[1])));
  const key = v => Array.isArray(v) ? v[0] : v;
  function draw() {
    let list = query ? rows.filter(r => cols.some(c => text(r, c).toLowerCase().includes(query))) : rows;
    if (sort != null) list = [...list].sort((a, b) => { const x = key(get(a, cols[sort])), y = key(get(b, cols[sort])); return (x == null) - (y == null) || (x > y ? 1 : x < y ? -1 : 0) * (down ? -1 : 1); });
    heads.forEach((th, i) => i === sort ? th.setAttribute("aria-sort", down ? "descending" : "ascending") : th.removeAttribute("aria-sort"));
    const shown = all || query ? list : list.slice(0, first);
    body.innerHTML = shown.map(r => `<tr>${cols.map(c => `<td${typeof key(get(r, c)) === "number" ? ' class="n"' : ""}>${esc(text(r, c))}</td>`).join("")}</tr>`).join("") || `<tr><td colspan="${cols.length}">No row matches.</td></tr>`;
    foot.replaceChildren(...[!all && !query && rows.length > first && h("button", { type: "button", class: "quiet", onclick: () => { all = true; draw(); } }, `Show all ${num(rows.length)} rows`),
      h("button", { type: "button", class: "quiet", onclick: () => csv(list) }, "Download CSV")].filter(Boolean));
  }
  function csv(list) {
    const cell = v => `"${String(v ?? "").replace(/"/g, '""')}"`, ranged = cols.map(c => rows.some(r => typeof get(r, c)?.[0] === "number"));  // an interval takes three columns
    const head = cols.flatMap((c, i) => ranged[i] ? [c[1], `${c[1]}, low`, `${c[1]}, high`] : [c[1]]), line = r => cols.flatMap((c, i) => ranged[i] ? [0, 1, 2].map(k => get(r, c)?.[k]) : [get(r, c)]);
    const url = URL.createObjectURL(new Blob([[head, ...list.map(line)].map(r => r.map(cell).join(",")).join("\n")], { type: "text/csv" }));
    h("a", { href: url, download: `${name}.csv` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  draw();
  return h("div", { class: "table" }, rows.length > first && h("input", { type: "search", placeholder: "Search this table", "aria-label": "Search this table", oninput: e => { query = e.target.value.trim().toLowerCase(); draw(); } }),
    h("div", { class: "table-scroll", tabindex: 0, role: "region", "aria-label": name }, h("table", {}, h("thead", {}, h("tr", {}, heads)), body)), foot);
}
const ci = d => v => v == null ? "–" : span(v, d);
const fix = d => v => num(v, d);
