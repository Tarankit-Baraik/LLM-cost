// Starts the site inside Streamlit: navigation, theme, and the line to Python for live predictions.
const PAGES = [
  ["home", "Home", [["", "Home", home]]],
  ["try", "Try it", [["", "Try it", tryIt]]],
  ["routing", "Routing", [["", "Cost and quality", routingPays], ["types", "By prompt type", routingTypes], ["ageing", "Policy ageing", routingAgeing]]],
  ["today", "Models today", [["", "Models today", today]]],
  ["predictions", "Predictions", [["", "Compare models", compare], ["errors", "Errors", errors], ["explain", "Explain", explain]]],
  ["data", "Data", [["", "Voter preferences", voters], ["explore", "Explore", explore], ["quality", "Quality", quality], ["method", "Methodology", method]]]];
const SUN = '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8"/></svg>';
const MOON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.5A8.5 8.5 0 0 1 9.5 4 8.5 8.5 0 1 0 20 14.5Z"/></svg>';
const remember = { get: () => { try { return localStorage.getItem("theme"); } catch { return null; } }, set: v => { try { localStorage.setItem("theme", v); } catch { /* private window: the choice lasts until the page closes */ } } };

function start(root, start_) {
  const html = document.documentElement, main = h("article", { id: "content", tabindex: -1 });
  const menu = h("button", { type: "button", class: "menu", "aria-expanded": "false", "aria-controls": "pages", onclick: () => open(menu.getAttribute("aria-expanded") !== "true") }, "Menu");
  const list = h("ul", { id: "pages" }, PAGES.map(([id, name]) => h("li", {}, h("a", { href: `#/${id}`, "data-page": id }, name))));
  const open = on => { menu.setAttribute("aria-expanded", on); nav.classList.toggle("open", on); };
  const nav = h("nav", { class: "nav glass", "aria-label": "Pages" }, menu, list), brand = h("a", { href: "#/home", class: "brand", "aria-label": "LLM-cost, home" });
  brand.innerHTML = `${LOGO}<span>LLM-cost</span>`;
  const button = h("button", { type: "button", class: "theme glass", onclick: () => {
    const swap = () => theme(html.dataset.theme === "dark" ? "light" : "dark");
    // The browser fades between two pictures of the page, so charts and the opening picture change together with the colours.
    document.startViewTransition && !matchMedia("(prefers-reduced-motion: reduce)").matches ? document.startViewTransition(swap) : swap();
  } });
  function theme(name) {
    html.dataset.theme = name; remember.set(name);
    button.innerHTML = name === "dark" ? SUN : MOON; button.setAttribute("aria-label", `Switch to the ${name === "dark" ? "light" : "dark"} theme`);
    root.querySelector(".wave")?.paint?.(name); redrawAll();
  }
  let turn = 0;
  async function show() {
    const [page, tab = ""] = location.hash.replace(/^#\/?/, "").split("/"), entry = PAGES.find(p => p[0] === page) || PAGES.find(p => p[0] === start_[0]) || PAGES[0], view = entry[2].find(t => t[0] === (page ? tab : start_[1])) || entry[2][0], mine = ++turn;
    open(false); hideTip();
    list.querySelectorAll("a").forEach(a => a.dataset.page === entry[0] ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
    const tabs = entry[2].length > 1 && h("nav", { class: "tabs", "aria-label": entry[1] }, entry[2].map(t => h("a", { href: `#/${entry[0]}${t[0] && "/" + t[0]}`, "aria-current": t === view && "page" }, t[1])));
    const wait = setTimeout(() => mine === turn && main.replaceChildren(h("p", { class: "wait page" }, "Loading")), 250);
    let kids; try { kids = await view[2](); } catch (e) { kids = [h("section", { class: "block first" }, failed(e, show))]; console.error(e); }
    clearTimeout(wait);
    if (mine !== turn) return;
    main.className = `page-${entry[0]}`; main.replaceChildren(...[tabs, ...kids].filter(Boolean));
    document.title = entry[0] === "home" ? "LLM-cost: model selection and routing audit" : `${view[1]} | LLM-cost`;
    root.querySelector(".wave")?.paint?.(html.dataset.theme);
    if (tabs) tabs.scrollLeft = tabs.querySelector("[aria-current]").offsetLeft - 24;
    main.closest('[data-testid="stMain"]')?.scrollTo(0, 0);
    if (moved) main.focus({ preventScroll: true });
    moved = true;
  }
  let moved = false;
  smooth(root);
  // Space, Page Down, Home and End scroll the element with focus, and a page that just opened has none.
  if (document.activeElement === document.body) root.closest('[data-testid="stMain"]')?.focus({ preventScroll: true });
  addEventListener("hashchange", show);
  addEventListener("keydown", e => { if (e.key === "Escape") { open(false); hideTip(); } });
  addEventListener("pointerdown", e => { if (!nav.contains(e.target)) open(false); if (!e.target.closest?.(".chart, .heat-scroll")) hideTip(); });
  addEventListener("scroll", e => { hideTip(); if (e.target.dataset?.testid === "stMain") brand.classList.toggle("small", e.target.scrollTop > 60); }, { passive: true, capture: true });
  // Streamlit's hosting shows its own badge in the corner of the outer page, so the button sits above it there.
  if (window.parent !== window) root.classList.add("hosted");
  root.replaceChildren(h("a", { href: "#content", class: "skip", onclick: e => { e.preventDefault(); main.focus(); } }, "Skip to the content"), h("div", { class: "sky", "aria-hidden": "true" }), brand, nav, main, button, tip);
  theme(remember.get() === "light" ? "light" : "dark");
  // The small files of the other pages come early, so those pages open at once.
  show().then(() => navigator.connection?.saveData || setTimeout(() => ["routing", "shelf", "today", "compare", "data"].forEach(n => load(`${n}.json`).catch(() => {})), 2500));
}

export default function ({ data, parentElement, setTriggerValue }) {
  ask = q => setTriggerValue("ask", q);
  const root = parentElement.querySelector(".site");
  if (!root.started) { root.started = true; VERSION = data.version; BASE = data.base; start(root, data.start); }
  if (data.answer) inbox[data.answer.id]?.(data.answer);
}
