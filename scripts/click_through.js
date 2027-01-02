// Uses every control on every page of the running site and reports what broke.
// Start the site, then: node scripts/click_through.js [address] [width] [page ...]   (needs Playwright)
const PAGES = ["home", "try", "routing", "routing/types", "routing/ageing", "today", "predictions", "predictions/errors", "predictions/explain", "data", "data/explore", "data/quality", "data/method"];

/** Runs inside the page, so the same steps work in any browser. */
async function clickThrough(pages) {
  const wait = ms => new Promise(r => setTimeout(r, ms)), problems = new Set(), count = { clicks: 0, choices: 0, slides: 0, charts: 0, tips: 0, files: 0 }, main = document.querySelector(".site article"), page_ = main.closest('[data-testid="stMain"]'), tip = document.querySelector(".site .tip"), all = s => [...main.querySelectorAll(s)];
  addEventListener("error", e => e.message.startsWith("ResizeObserver loop") || problems.add(`error: ${e.message}`));  // that one only means "drawn in the next frame"
  addEventListener("unhandledrejection", e => problems.add(`promise: ${e.reason}`));
  const settle = async () => { await wait(15); for (let i = 0; i < 900 && (main.querySelector(".wait:not(.few), [aria-busy]") || i < 40 && all(".chart").some(c => c.checkVisibility() && !c.firstChild)); i++) await wait(50); await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); };
  const look = where => {
    const bad = main.innerText.match(/.{0,40}(undefined|NaN|\[object|Infinity|\bnull\b).{0,20}/); if (bad) problems.add(`${where}: text "${bad[0]}"`);
    if (page_.scrollWidth > page_.clientWidth || all(":scope > section > *").some(e => e.getBoundingClientRect().right > innerWidth + 1)) problems.add(`${where}: page is wider than the screen`);
    for (const e of all(".error")) problems.add(`${where}: ${e.innerText.slice(0, 120)}`);
    for (const c of all(".chart")) if (c.checkVisibility() && !c.querySelector("svg, canvas")) problems.add(`${where}: empty chart "${c.ariaLabel}"`);
    for (const a of all("svg [d], svg [x], svg [cx], svg [width]")) if (/NaN|undefined/.test(a.getAttribute("d") || "" + a.getAttribute("x") + a.getAttribute("cx") + a.getAttribute("width"))) { problems.add(`${where}: broken shape in "${a.closest(".chart")?.ariaLabel}"`); break; }
  };
  const set = async (e, value, type, where) => { Object.getOwnPropertyDescriptor(Object.getPrototypeOf(e), "value").set.call(e, value); e.dispatchEvent(new Event(type, { bubbles: true })); await settle(); look(where); };
  const name = e => (e.closest("label, fieldset")?.innerText || e.innerText || "").split("\n")[0].slice(0, 40);
  const make = URL.createObjectURL; URL.createObjectURL = b => { count.files++; if (b.size < 20) problems.add("empty CSV file"); return make.call(URL, new Blob([])); };
  const click = HTMLAnchorElement.prototype.click; HTMLAnchorElement.prototype.click = function () { if (!this.download) click.call(this); };
  for (const page of pages) {
    location.hash = `#/${page}`; const there = () => main.className === `page-${page.split("/")[0]}` && (!main.querySelector(".tabs") || main.querySelector(`.tabs [aria-current][href="#/${page}"]`));
    for (let i = 0; i < 400 && !there(); i++) await wait(50);
    await settle(); look(page);
    const open = async where => { for (let round = 0; round < 3; round++) { for (const d of all("details:not([open]):not(.many) > summary")) { d.click(); count.clicks++; } await settle(); } look(`${where}, all open`); };
    // On the prediction pages the first switch changes the question, and with it every other control.
    const question = page.startsWith("predictions") ? [0, 1] : [null];
    for (const q of question) {
    const first = q == null ? [] : [...main.querySelector(".first .seg").querySelectorAll("input")];
    if (q != null) { first[q].click(); await settle(); }
    await open(page);
    for (const e of all("input[type=radio]")) { if (!e.isConnected || first.includes(e)) continue; e.click(); count.clicks++; await settle(); await open(`${page}, ${name(e)}`); }
    for (const e of all("select")) for (let i = 0; i < e.options.length && e.isConnected; i++) { e.selectedIndex = i; e.dispatchEvent(new Event("change", { bubbles: true })); count.choices++; await settle(); look(`${page}, ${name(e)}: ${e.options[i].text}`); }
    for (const e of all("input[type=range]")) for (const v of [e.min, (+e.min + +e.max) / 2, e.max]) { if (!e.isConnected) continue; await set(e, v, "input", `${page}, ${name(e)}: ${v}`); count.slides++; }
    for (const m of all(".many")) { m.querySelector("summary").click(); const boxes = [...m.querySelectorAll("input")], on = boxes.filter(b => b.checked); for (const b of on) { b.click(); count.clicks++; await settle(); look(`${page}, ${name(b)} off`); } for (const b of on) { b.click(); await settle(); } look(`${page}, ${m.innerText.split("\n")[0]}`); m.querySelector("summary").click(); }
    for (const t of all(".table")) {
      const rows = () => t.querySelectorAll("tbody tr").length, before = rows(), more = [...t.querySelectorAll(".quiet")].find(b => b.textContent.startsWith("Show all"));
      for (const b of t.querySelectorAll("th button")) { b.click(); b.click(); count.clicks += 2; }
      if (more) { more.click(); if (rows() <= before) problems.add(`${page}: Show all did nothing`); const box = t.querySelector("input"); box.value = "zzzz"; box.dispatchEvent(new Event("input")); if (rows() !== 1) problems.add(`${page}: search does not filter`); box.value = ""; box.dispatchEvent(new Event("input")); }
      [...t.querySelectorAll(".quiet")].at(-1).click(); look(`${page}, table`);
    }
    for (const c of all(".chart, .heat-scroll")) {
      if (!c.checkVisibility() || c.closest(".matrix")) continue;
      count.charts++; c.scrollIntoView({ block: "center" }); const r = c.getBoundingClientRect(), dot = c.querySelector("circle")?.getBoundingClientRect(); let shown = false;
      for (const [px, py] of [...[0.25, 0.5, 0.75].flatMap(x => [0.25, 0.4, 0.55, 0.7].map(y => [r.left + r.width * x, r.top + r.height * y])), ...(dot ? [[dot.left + 3, dot.top + 3]] : [])]) { const at = { clientX: px, clientY: py, bubbles: true, pointerType: "mouse" }; (document.elementFromPoint(at.clientX, at.clientY)?.closest(".chart, .heat-scroll") === c ? document.elementFromPoint(at.clientX, at.clientY) : c).dispatchEvent(new PointerEvent("pointermove", at)); if (!tip.hidden) { shown = true; if (/undefined|NaN|null/.test(tip.innerText)) problems.add(`${page}: tip "${tip.innerText}"`); } }
      if (shown) count.tips++; else problems.add(`${page}: no tip on "${c.ariaLabel}"`);
      c.dispatchEvent(new PointerEvent("pointerleave"));
    }
    }
    if (page === "try") { all("select").forEach((e, i) => { e.selectedIndex = i; e.dispatchEvent(new Event("change", { bubbles: true })); }); for (const prompt of ["Solve x^2 = 2 and explain.", "Напиши стихотворение о море"]) { const box = main.querySelector("textarea"); Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(box, prompt); box.dispatchEvent(new Event("input")); main.querySelector("form button[type=submit]").click(); await wait(100); await settle(); look(`try, ${prompt}`); if (!main.querySelector(".result .pick")) problems.add(`try: no answer for ${prompt}`); } }
    const was = document.documentElement.dataset.theme; document.querySelector(".theme").click(); await wait(700); await settle(); look(`${page}, other theme`);
    if (document.documentElement.dataset.theme === was) problems.add("theme button did nothing"); document.querySelector(".theme").click(); await wait(700);
  }
  URL.createObjectURL = make; HTMLAnchorElement.prototype.click = click;
  return { problems: [...problems], count };
}

if (require.main === module) (async () => {
  const { chromium } = require("playwright"), [address = "http://localhost:8501", width = "1440", ...pages] = process.argv.slice(2);
  const browser = await chromium.launch(), tab = await browser.newPage({ viewport: { width: +width, height: 900 } }), log = [];
  tab.on("console", m => m.type() === "error" && log.push(m.text().slice(0, 300)));
  // A server that is restarting answers the first data request with its own page. The site must ask again.
  await tab.route(/core\.json\.gz/, r => r.fulfill({ contentType: "text/html", body: "<!-- page -->" }), { times: 1 });
  await tab.goto(address); await tab.waitForSelector(".site article > *", { timeout: 60000 });
  const { problems, count } = await tab.evaluate(clickThrough, pages.length ? pages : PAGES);
  await browser.close();
  console.log(JSON.stringify(count)); [...problems, ...log].forEach(p => console.log("FAILED", p));
  process.exit(problems.length || log.length ? 1 : 0);
})();
module.exports = { clickThrough, PAGES };
