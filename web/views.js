// The pages that answer the question: home, try it, routing, models today.
const ROUTERS = { "cost-only": ["Cost-only rule", HUES[2]], length: ["Cost and prompt length", HUES[5]], segment: ["Prompt-type table", HUES[1]], embedding: ["Learned router", HUES[0]] };
const HIDDEN = [["main", "Best estimate"], ["visible", "None billed"], ["high", "Five times visible"]];
const KINDS = { code: "Code", math: "Math", creative: "Creative", other: "Everything else" };
const TYPE = { code: HUES[2], math: HUES[5], creative: HUES[4], other: HUES[6] };
const month = d => new Date(d + "T12:00Z").toLocaleDateString("en-US", { month: "long", year: "numeric" });
const day = d => new Date(d + "T12:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
const win = lost => 50 - lost;
const go = (path, text, cls = "go") => h("a", { href: `#/${path}`, class: cls }, text);
/** Replaces the content of a box whenever a control changes. */
function live(make) { const box = h("div", { class: "live" }); box.draw = () => { box.replaceChildren(...[make()].flat().filter(Boolean)); return box; }; return box.draw(); }

// ---------------------------------------------------------------- home
async function home() {
  const core = await load("core.json"), f = core.facts, pref = core.compare.preference, cost = core.compare.cost;
  const best = pref.models.find(m => m.model === pref.winner), base = pref.models.find(m => m.model === pref.reference), long = cost.models.find(m => m.model === cost.winner);
  const byPrice = [...core.singles].sort((a, b) => a.usd_out - b.usd_out), low = f.worst_points;
  const threads = byPrice.map((m, i) => ({ ...m, price: i / (byPrice.length - 1), y: 1 - 2 * m.arena.loss[0] / low }));
  const card = h("p", { class: "thread glass", hidden: true });
  const art = wave(threads, (i, e) => { card.hidden = i < 0; if (i >= 0) { const m = threads[i]; card.innerHTML = `<b>${esc(m.model)}</b><span>Wins ${num(win(m.arena.loss[0]))}% against the best model</span><span>${usd(m.usd_out)} per 1M output tokens</span>`; const r = art.getBoundingClientRect(), x = e.clientX - r.left, w = card.offsetWidth, tall = card.offsetHeight; card.style.left = `${Math.max(12, x + 20 + w > r.width ? x - w - 20 : x + 20)}px`; card.style.top = `${art.offsetTop + Math.max(12, Math.min(art.clientHeight - tall - 12, e.clientY - r.top - tall / 2))}px`; } });
  const tags = h("div", { class: "ends", "aria-hidden": "true" }), tag = (m, name) => { const i = threads.findIndex(t => t.model === m), e = h("span", {}, name); e.place = () => e.style.top = `${art.top(i)}px`; return e; };
  if (art.top) { tags.append(tag("gemini-2.5-pro", "Gemini 2.5 Pro"), tag("claude-opus-4-20250514", "Claude Opus 4"), tag("gemma-3-27b-it", "Gemma 3 27B")); new ResizeObserver(() => [...tags.children].forEach(e => e.place())).observe(art); }
  const hero = h("header", { class: "hero" }, art, tags, card, h("div", { class: "hero-text" },
    h("h1", {}, "Every LLM comes at a cost."),
    h("h2", {}, "Choose the right default LLM for routing."),
    h("p", {}, `An audit of LLM routing on ${num(core.info.votes)} human votes and 3.2 million real conversations. A better default model raised quality by ${num(f.default_points[0])} points at ${pct(f.default_cheaper_pct)} lower cost. The best safe router saved ${pct(f.safe.saved_pct[0])}.`),
    h("div", { class: "actions" }, go("try", "Try your own prompt", "button glow"), h("button", { type: "button", class: "button plain", onclick: () => glide(document.getElementById("answers")) }, "View key findings"))),
    h("div", { class: "key-line" }, h("p", {}, h("span", { class: "ramp", "aria-hidden": "true" }), "Colour: price, low to high. Height: win rate."),
      h("p", { class: "hint" }, `Each thread represents one of ${threads.length} tested models. ${matchMedia("(hover: hover)").matches ? "Hover over" : "Tap"} a thread to identify it.`)));

  const answer = (figure_, claim, detail, chart_, path, link) => h("details", { class: "answer", open: path === "routing" && figure_.endsWith("points") }, h("summary", {}, h("strong", {}, figure_), h("span", {}, claim)), h("div", { class: "answer-body" }, h("div", {}, h("p", { html: detail }), go(path, link)), chart_ || null));
  const mini = (label, rows, o = {}) => figure(label, lanes(label, { rows, x: { hide: true }, ends: 70, ...o }));
  const q = (title, ok, text) => ({ title, ok, text });
  const tests = [
    q("New models predict votes better than the earlier ones", pref.beats_baseline, `Log loss falls by ${span(best.gain_over_baseline, 4)}`),
    q("New models predict answer length better", cost.beats_baseline, `They explain ${pct(100 * long.r2_log)} of the variation in length`),
    q("Published ratings predict real votes on 2026 models", f.ratings_hold, `Log loss falls by ${span(f.ratings_gain, 3)} against a coin flip`),
    q("The new models route better than a simple table", f.gate.passed, `Utility changes by ${span(f.gate.utility_gain_points, 2)} points`),
    q("The first learned router beats a simple table", core.v1.gate.passed, `Utility changes by ${span(core.v1.gate.utility_gain_points, 2)} points`),
    q("RouteLLM's released router beats a coin flip", core.routellm.settings.find(s => s.weak_share === 0.5).vs_random_same_share[1] > 0, `${span(core.routellm.settings.find(s => s.weak_share === 0.5).vs_random_same_share, 2)} points at an even split`),
    q("A 5-point quality limit holds on 2026 votes", f.limit_main.holds, `The pick lost ${span(f.limit_main.lost)} points, where a minus is a gain`)];
  const dot = on => `<i class="mark${on ? " on" : ""}"></i><span class="sr">${on ? "yes" : "no"}</span>`;

  return [hero,
    h("section", { class: "block", id: "answers" }, h("h2", {}, "Key findings"), h("p", { class: "lead" }, "Nine results. Select one to view the evidence."),
      h("div", { class: "answers" },
        answer(`${num(f.default_points[0])} points`, `higher quality from a better default model, at ${pct(f.default_cheaper_pct)} lower cost`, `Gemini 2.5 Pro beat Claude Opus 4 by ${span(f.default_points)} points of win rate, at ${pct(f.default_cheaper_pct)} lower cost. Single models differ by up to ${num(f.worst_points)} points.`,
          mini("Win rate against the best model", [["gemini-2.5-pro", "Gemini 2.5 Pro", HUES[0]], ["o3-2025-04-16", "o3", GREY], ["gemma-3-27b-it", "Gemma 3 27B", GREY], ["claude-opus-4-20250514", "Claude Opus 4", HUES[1]]].map(([m, name, color]) => { const v = win(core.singles.find(x => x.model === m).arena.loss[0]); return { name, v, color, text: pct(v) }; })), "routing", "Compare all 34 models"),
        answer(pct(f.safe.saved_pct[0]), "saved by the best safe router, on arena traffic only", `This setting loses ${span(f.safe.loss)} points and considers prompt cost only. On real chat traffic, ${f.wildchat_safe.main || "none"} of the ${f.routers} router settings kept its loss within 2 points.`,
          mini("Settings that keep the loss within two points on real chat traffic", HIDDEN.map(([k, n]) => ({ name: `Hidden tokens: ${n.toLowerCase()}`, v: f.wildchat_safe[k], text: `${f.wildchat_safe[k]} of ${f.routers}` })), { ends: 60 }), "routing", "Compare all routers"),
        answer(`${num(f.frozen_12, 1)} points`, "behind the best model after a year without updates", `A router starts ${num(f.start, 1)} points behind the best model on sale and is ${num(f.frozen_12, 1)} behind after 12 months. With monthly re-tuning, it stays at ${num(f.tuned_12, 1)}.`,
          mini("Points behind after twelve months", [{ name: "Never updated", v: f.frozen_12, color: HUES[1], text: num(f.frozen_12, 1) }, { name: "Re-tuned monthly", v: f.tuned_12, text: num(f.tuned_12, 1) }]), "routing/ageing", "View policy ageing"),
        answer(pct(f.price_drop_pct), `lower price for the best quality of ${month(f.price_from)}`, `At that time, matching the best-rated model cost ${usd(f.price_first)} per 1,000 answers. By ${month(f.price_to)}, the cheapest model with an equal or better rating cost ${usd(f.price_last)}. Visible tokens only.`,
          mini("Dollars per thousand answers at equal rated quality", [{ name: month(f.price_from), v: f.price_first, color: HUES[1], text: usd(f.price_first) }, { name: month(f.price_to), v: f.price_last, text: usd(f.price_last) }]), "today", "View current models"),
        answer(`${num(f.slope[0], 1)} times`, "larger quality gaps on real votes than ratings suggest", `On newer votes, gaps between 2026 models were ${span(f.slope)} times as large as their published ratings. A cheaper model can lose more quality than its rating suggests.`,
          mini("Gap between models", [{ name: "Gap by rating", v: 1, text: "1" }, { name: "Gap on real votes", v: f.slope[0], color: HUES[1], text: num(f.slope[0], 1) }]), "today", "Review the ratings"),
        answer(`${f.beats_mix.main} of ${f.routers}`, "router settings clearly outperforms a random mix of models", `With our best estimate, ${f.beats_mix.main} of ${f.routers} settings clearly outperforms a random mix. With no hidden tokens, ${f.beats_mix.visible} do. At five times the visible tokens, ${f.beats_mix.high} do. Verify the ratio on your own invoices.`,
          mini("Router settings that beat a random mix", HIDDEN.map(([k, n]) => ({ name: n, v: f.beats_mix[k], text: `${f.beats_mix[k]} of ${f.routers}` }))), "routing", "Change the assumption"),
        answer(num(best.roc_auc, 3), "ROC-AUC when predicting votes, where 0.5 is a coin flip", `Individual preference is difficult to predict. This is the best model on ${num(pref.test_rows)} later votes. The best simple baseline reaches ${num(base.roc_auc, 3)}. Answer length is more predictable: ${pct(100 * long.r2_log)} of its variation is explained.`,
          mini("ROC-AUC, from 0.5 up", [{ name: base.name, v: base.roc_auc, color: GREY, text: num(base.roc_auc, 3) }, { name: best.name, v: best.roc_auc, text: num(best.roc_auc, 3) }], { zero: 0.5 }), "predictions", "Compare the prediction models"),
        answer(pct(f.longest_wins[0]), "win rate for answers over five times longer than their rival", `An answer more than five times longer than its rival wins ${span(f.longest_wins)}% of the time. Over all votes, the longer answer wins ${pct(f.longer_wins[0], 1)}. Votes measure preference, not correctness.`,
          mini("How often the longer answer wins, from 50% up", [{ name: "All votes", v: f.longer_wins[0], text: pct(f.longer_wins[0]) }, { name: "Over five times longer", v: f.longest_wins[0], text: pct(f.longest_wins[0]) }], { zero: 50 }), "data", "View voter preferences"),
        answer(pct(f.top_tenth_tokens), "of all output tokens come from the longest tenth of answers", `The longest 10% of answers hold ${pct(f.top_tenth_tokens)} of all output tokens. The median answer has ${num(f.median_tokens)} tokens, the mean ${num(f.mean_tokens)}.`,
          mini("Share of output tokens", [{ name: "Longest 10% of answers", v: f.top_tenth_tokens, color: HUES[1], text: pct(f.top_tenth_tokens) }, { name: "The other 90%", v: 100 - f.top_tenth_tokens, text: pct(100 - f.top_tenth_tokens) }]), "data", "View token use"))),
    block("Test results", "The pass criteria were set before each result was seen. “Not shown” means the data cannot distinguish the effect from zero.",
      h("div", { class: "glass score", html: `<table><thead><tr><th scope="col">Claim</th><th scope="col">Passed</th><th scope="col">Not shown</th></tr></thead><tbody>${tests.map(t => `<tr><th scope="row">${esc(t.title)}<small>${esc(t.text)}</small></th><td>${dot(t.ok)}</td><td>${dot(!t.ok)}</td></tr>`).join("")}</tbody></table>` })),
    h("section", { class: "block close" }, h("h2", {}, "Evaluate your own prompt"), h("p", { class: "lead" }, "Receive a recommended model, the chance that each answer wins, and the cost of both."), go("try", "Try your own prompt", "button glow")),
    h("p", { class: "note" }, `Results written on ${core.info.generated} from code version ${core.info.code}. Votes run from ${day(core.info.votes_from)} to ${day(core.info.votes_to)}. All results are stored, except on the Try it page, which computes them live. Data: LMArena, WildChat and LiteLLM, with <a href="#/data/quality">their licenses</a>.`)];
}

// ---------------------------------------------------------------- try it
const inbox = {};  // id -> what to do with the answer from Python
let ask = () => {};
async function tryIt() {
  const t = (await load("core.json")).try, state = { model_a: "gemini-2.5-pro", model_b: "gemini-2.5-flash", turns: 1, pool: "2025", limit: t.main_limit, ratio: t.hidden_ratio };
  const out = h("div", { class: "result", "aria-live": "polite" }), count = h("small", {}), send = h("button", { type: "submit", class: "button" }, "Predict");
  const words = h("textarea", { id: "prompt", rows: 5, maxlength: t.max_prompt_chars, required: true, oninput: () => size() });
  words.value = "Write a Python function that merges two sorted lists.";
  const size = () => count.textContent = `${num(words.value.length)} of ${num(t.max_prompt_chars)} characters. Your prompt is not stored or logged.`; size();
  const number = (label, key, min, max, step) => h("label", { class: "field" }, h("span", {}, label), h("input", { type: "number", min, max, step, value: state[key], required: true, oninvalid: e => { const box = e.target.closest("details"); if (box) box.open = true; }, oninput: e => { state[key] = +e.target.value; } }));
  const ratio = h("div", { hidden: true }, number("Billed tokens per visible token", "ratio", 1, t.max_hidden_ratio, 0.5), note("Reasoning models bill tokens that are not shown. Set this ratio from your own invoices."));
  function submit(e) {
    e?.preventDefault();
    const id = Date.now(), sent = { ...state }, slow = setTimeout(() => { wait.textContent = "In progress. The first request after an idle period loads the models, which can take 30 seconds."; }, 6000), wait = h("p", { class: "wait" }, "Predicting");
    const lost = setTimeout(() => inbox[id]?.({ error: "No response was received. Check your connection, then select Predict again." }), 90000);
    send.disabled = true; out.replaceChildren(wait);
    inbox[id] = a => { clearTimeout(slow); clearTimeout(lost); delete inbox[id]; send.disabled = false; out.replaceChildren(...(a.error ? [h("p", { class: "error", role: "alert" }, a.error)] : result(a, sent))); if (e) glide(out); };
    ask({ id, prompt: words.value, ...sent });
  }
  const form = h("form", { class: "glass ask", onsubmit: submit }, h("label", { for: "prompt" }, "Your prompt"), words, count,
    h("div", { class: "controls" }, pick("Model A", t.models, state.model_a, v => { state.model_a = v; }), pick("Model B", t.models, state.model_b, v => { state.model_b = v; }),
      seg("Recommend from", [["2025", "2025 models, vote-tested"], ["2026", "Current models, ratings-based"]], "2025", v => { state.pool = v; ratio.hidden = ratio.querySelector("input").disabled = v !== "2026"; }),
      slide("Maximum quality loss", 0, t.limits.length - 1, 1, t.limits.indexOf(t.main_limit), i => `${t.limits[i]} points`, i => { state.limit = t.limits[i]; })),
    ratio, h("details", { class: "more" }, h("summary", {}, "Multi-turn conversations"), number("Number of turns", "turns", 1, t.max_turns, 1)), send);
  setTimeout(submit);
  return [h("section", { class: "block first" }, h("h1", {}, "Try your own prompt"), h("p", { class: "lead" }, "Receive a recommended model, the chance that each answer wins, and the cost of both. Computed live."), form, out)];
}
function result({ predict: p, recommend: r }, s) {
  const a = p.answers, x = p.explanation, level = pct(100 * p.interval_level), share = 100 * p.probability_a;
  let at = 0;
  const steps = x.contributions.map(c => { const from = at; at += c.log_odds; return { name: c.label + (c.value == null ? "" : ` = ${num(c.value, 2)}`), from, v: at, color: c.log_odds > 0 ? HUES[0] : HUES[1], text: plus(c.log_odds, 2), tip: say(c.label, `Changes the log odds by ${plus(c.log_odds, 3)}`) }; });
  steps.push({ name: "Prediction", v: at, color: GREY, text: plus(at, 2) });
  return [
    h("div", { class: "pick glass" }, h("p", {}, r.model === r.best_single_model ? "Recommended: keep the best model" : "Recommended model"), h("strong", {}, r.model), h("p", {}, r.model === r.best_single_model ? "No cheaper model meets your quality limit for this prompt." : `Saves ${pct(r.saving_pct)} against ${r.best_single_model}.`), note(esc(`${r.basis} Quality estimate: ${r.method}.`)),
      more(`All ${r.candidates.length} candidates`, () => table(r.candidates, [["model", "Model"], ["quality_points_against_best", "Quality against best, points", fix(1)], ["expected_tokens", "Expected tokens", fix(0)], ["usd_per_1k_answers", "USD per 1,000 answers", usd]], { name: "candidates" }))),
    h("h2", {}, "Predicted preference"),
    h("div", { class: "duel" }, h("div", { class: "duel-names" }, h("span", {}, h("b", {}, pct(share)), " ", s.model_a), h("span", {}, s.model_b, " ", h("b", {}, pct(100 - share)))),
      h("div", { class: "duel-bar", role: "img", "aria-label": `${s.model_a} wins ${pct(share)}` }, h("i", { style: `width:${share}%` }), h("em", { style: `left:${100 * p.interval[0]}%;right:${100 - 100 * p.interval[1]}%` }))),
    note(`The outlined range is the ${level} interval, ${pct(100 * p.interval[0], 1)} to ${pct(100 * p.interval[1], 1)}. It reflects model uncertainty, not individual preference. Ties count as half a win. Detected prompt: ${KINDS[p.prompt_type].toLowerCase()}, ${p.english ? "English" : "another language"}, about ${num(p.input_tokens)} input tokens. Model: ${esc(p.model)}.`),
    h("h2", {}, "Expected length and cost"),
    lanes("Expected tokens with interval", { kind: "dot", rows: a.map((m, i) => ({ name: m.model, v: m.expected_tokens, lo: m.tokens_low, hi: m.tokens_high, color: HUES[i], text: num(m.expected_tokens) })), x: { label: `Visible output tokens, with ${level} interval` } }),
    stats(...a.map(m => [usd(m.usd_per_1k_answers), `${m.model}, per 1,000 answers`])),
    more("Prediction drivers", () => [note(`Exact contributions from ${esc(x.model)}, which alone predicts ${pct(100 * x.probability_a, 1)}. Inputs about models are ${esc(s.model_a)} minus ${esc(s.model_b)}. Blue favours ${esc(s.model_a)}, orange favours ${esc(s.model_b)}.`), lanes("Contributions to the log odds", { rows: steps, x: { label: `Log odds that ${s.model_a} wins` } })]),
    more("The numbers", () => table(a, [["model", "Model"], ["expected_tokens", "Expected tokens", fix(0)], ["tokens_low", "Low", fix(0)], ["tokens_high", "High", fix(0)], ["usd_per_1k_answers", "USD per 1,000 answers", usd]], { name: "answers" }))];
}

// ---------------------------------------------------------------- routing
const POLICY = [["policy", "Policy"], ["limit", "Limit, points", v => v == null ? "–" : String(v)], ["loss", "Quality lost, points", ci(2)], ["saved_pct", "Saved, %", ci(1)], ["usd_per_1k", "USD per 1,000", ci(1)], ["vs_random_mix", "Against a random mix", ci(2)], ["votes", "Votes"], [r => Object.entries(r.models).filter(m => m[1] >= 0.005).map(([m, s]) => `${m} ${pct(100 * s)}`).join(", "), "Models used"]];
async function routingPays() {
  const d = await load("routing.json"), core = await load("core.json"), f = core.facts, s = { mix: "arena", hidden: "main", limit: d.router.main_limit, volume: 6 };
  const redraw = () => { front.draw(); forest.draw(); saving.draw(); };
  const now = () => d.audit[s.hidden], policies = () => now()[s.mix].filter(p => p.limit && ROUTERS[p.policy]);
  const front = live(() => {
    const one = now().singles.map(m => [m[s.mix].usd_per_1k[0], win(m[s.mix].loss[0]), say(m.model, `Wins ${num(win(m[s.mix].loss[0]), 1)}% against the best`, `${usd(m[s.mix].usd_per_1k[0])} per 1,000 prompts`), m.model]);
    const hull = now().hull.map(n => one.find(p => p[3] === n)).sort((a, b) => a[0] - b[0]), path = [];
    for (let i = 1; i < hull.length; i++) for (let j = 0; j <= 20; j++) path.push([hull[i - 1][0] + (hull[i][0] - hull[i - 1][0]) * j / 20, hull[i - 1][1] + (hull[i][1] - hull[i - 1][1]) * j / 20]);
    const ix = n => one.findIndex(p => p[3] === n);
    return [legend([...Object.values(ROUTERS), ["One model for everything", GREY], ["Random mix of single models", GREY, "dash"]]),
      xy("Cost against win rate for single models and routers", { h: 460, x: { log: true, label: "Cost per 1,000 prompts, log scale", fmt: usdTick }, y: { label: "Win rate against the best model", fmt: pct }, marks: [
        { type: "line", pts: path, color: GREY, dash: true }, { type: "dots", pts: one, color: GREY, alpha: 0.75, tags: [[ix("gemini-2.5-pro"), "Gemini 2.5 Pro", -12, -12, "end", 1], [ix("claude-opus-4-20250514"), "Claude Opus 4", 12, 4, "start", 1], [ix("gemma-3-27b-it"), "Gemma 3 27B", -4, 24, "start", 1], [ix("o3-2025-04-16"), "o3", 0, 20, "middle"], [ix("gemini-2.5-flash"), "Gemini 2.5 Flash", 0, 22, "middle"]] },
        ...Object.entries(ROUTERS).flatMap(([k, [name, color]]) => { const p = policies().filter(r => r.policy === k).map(r => [r.usd_per_1k[0], win(r.loss[0]), say(`${name}, limit ${r.limit} points`, `Saves ${span(r.saved_pct)}%`, `Loses ${span(r.loss)} points`)]); return [{ type: "line", pts: p, color }, { type: "dots", pts: p, color }]; })] })];
  });
  const forest = live(() => {
    const limits = [...new Set(policies().map(p => p.limit))];
    return [legend(Object.values(ROUTERS)), lanes("Router against a random mix of the same cost", { kind: "dot", head: ["Random mix better", "Router better"], values: false, x: { label: "Difference in points, with 95% interval", fmt: plus },
      rows: limits.map(l => ({ name: `Up to ${l} ${l === 1 ? "point" : "points"} lost`, parts: Object.entries(ROUTERS).map(([k, [name, color]]) => { const p = policies().find(r => r.policy === k && r.limit === l), v = p.vs_random_mix; return { v: v[0], lo: v[1], hi: v[2], color, tip: say(`${name}, limit ${l}`, `${span(v, 2)} points`) }; }) })) })];
  });
  const volume = i => [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9][i];
  const saving = live(() => {
    const k = volume(s.volume - 1) / 1000, opus = now().singles.find(m => m.model === "claude-opus-4-20250514")[s.mix], safe = policies().filter(p => p.loss[2] <= 2 && p.saved_pct[0] > 0).sort((a, b) => b.saved_pct[0] - a.saved_pct[0])[0], best = now()[s.mix][0];
    return lanes("Monthly cost by strategy", { ends: 90, x: { hide: true, fmt: v => usd(v) }, rows: [["Claude Opus 4 for everything", opus, HUES[1]], ["Gemini 2.5 Pro for everything", best, HUES[0]], safe ? [`Best safe router (${ROUTERS[safe.policy][0].toLowerCase()})`, safe, HUES[2]] : null].filter(Boolean).map(([name, p, color]) => ({ name, v: k * p.usd_per_1k[0], color, text: "$" + compact(Math.round(k * p.usd_per_1k[0])), tip: say(name, `$${num(k * p.usd_per_1k[0])} a month`, `Loses ${span(p.loss)} points`) })) });
  });
  const scen = live(() => {
    const rows = d.router.scenarios[s.hidden], names = [...new Set(rows.map(r => r.policy))], c = paint([names[1], names[0], ...names.slice(2)]);  // the simple table keeps its colour from the charts above
    return [legend(names.map(n => [n, c[n]])), xy("New routers: money saved against quality lost", { h: 420, x: { label: `Money saved against always using ${d.router.reference}`, fmt: pct }, y: { label: "Quality lost, points. Lower is better" }, marks: names.flatMap(n => { const p = rows.filter(r => r.policy === n).map(r => [r.saved_pct[0], r.loss[0], say(`${n}, limit ${r.limit}`, `Saves ${span(r.saved_pct)}%`, `Loses ${span(r.loss)} points`)]); return [{ type: "line", pts: p, color: c[n] }, { type: "dots", pts: p, color: c[n] }]; }) })];
  });
  const at = live(() => table(d.router.scenarios[s.hidden].filter(r => r.limit === s.limit), [["policy", "Router"], ["loss", "Quality lost, points", ci(2)], ["saved_pct", "Saved, %", ci(1)], ["usd_per_1k", "USD per 1,000", ci(1)], ["utility_gain_points", "Utility against the v1 table", ci(2)], ["votes", "Votes"]], { name: "routers" }));
  const g = d.router.gate;
  return [
    h("section", { class: "block first" }, h("h1", {}, "Routing: cost and quality"), h("p", { class: "lead" }, "Routing delivers a small benefit. Grey dots are single models. A router adds value only above the dashed line, which represents a random mix of models at the same cost."),
      controls(seg("Traffic", [["arena", "Arena voters"], ["wildchat", "Real chats (WildChat)"]], s.mix, v => { s.mix = v; redraw(); }), seg("Hidden reasoning tokens", HIDDEN, s.hidden, v => { s.hidden = v; redraw(); scen.draw(); at.draw(); })),
      figure(null, front, "Providers bill reasoning tokens without showing them. The ratio is measured for three models and assumed to be three times the visible tokens for other reasoning models."),
      more("Every policy in numbers", () => live(() => table(now()[s.mix], POLICY, { name: "policies" }))),
      more("All 34 single models", () => table(now().singles, [["model", "Model"], ["provider", "Provider"], ["usd_out", "USD per 1M output", usd], [r => r[s.mix].loss, "Quality lost, points", ci(1)], [r => r[s.mix].saved_pct, "Saved, %", ci(0)], [r => r[s.mix].usd_per_1k, "USD per 1,000", ci(1)], [r => r[s.mix].votes, "Votes"]], { name: "models" }))),
    block("Routing against a random mix", `Routers rarely outperform chance. With our best estimate of hidden tokens, ${f.beats_mix.main} of ${f.routers} settings clearly does on arena traffic. ${f.beats_mix.visible} do with none billed, and ${f.beats_mix.high} at five times.`, figure(null, forest, "An interval that crosses zero means the router cannot be distinguished from a random choice at the same cost. The two switches above also apply to this chart.")),
    block("Estimated monthly cost", "Set your monthly volume. Prices are from 1 September 2025 and include hidden tokens.", controls(slide("Prompts a month", 1, 7, 1, s.volume, i => num(volume(i - 1)), v => { s.volume = v; saving.draw(); })), saving, note("“Safe” means the loss stays within 2 points at 95% confidence. If no router is shown, no setting met this limit.")),
    block("Routing with the newer models", `${g.passed ? "Improvement confirmed" : "No proven improvement"}. Under the criterion set in advance, net utility against the simple prompt-type table changes by ${span(g.utility_gain_points, 2)} points. Live recommendations use the ${esc(core.live_router)}.`, figure(null, scen),
      more("Comparison at one limit", () => [controls(seg("Maximum quality loss, points", d.router.limits.map(l => [l, `${l}`]), s.limit, v => { s.limit = v; at.draw(); })), at]),
      more("The first version on later votes", () => [note(`Trained on ${num(core.v1.train_votes)} votes and tested on ${num(core.v1.test_votes)} later ones. Its learned router changed utility by ${span(core.v1.gate.utility_gain_points, 2)} points against the table, so it did not pass. It predicted votes slightly better: log loss fell by ${span(core.v1.log_loss_gain_embedding_vs_segment, 4)}.`),
        lanes("Log loss by input", { rows: Object.entries(core.v1.log_loss).map(([k, v]) => ({ name: ROUTERS[k][0], v, text: num(v, 4) })), zero: 0.664, x: { hide: true } }), note("Lower is better. Bars start at 0.664."), live(() => table(d.later[s.hidden], POLICY, { name: "later-votes" }))]),
      more("RouteLLM's released router", () => [note(`It chooses between ${esc(core.routellm.strong)} and ${esc(core.routellm.weak)}. At no split did it demonstrably outperform a random choice between the same two. It ran with 8-bit weights and the first 256 tokens of each prompt.`), table(core.routellm.settings, [["weak_share", "Sent to the cheap model", v => pct(100 * v)], ["loss", "Quality lost, points", ci(2)], ["saved_pct", "Saved, %", ci(1)], ["vs_random_same_share", "Against a coin flip, points", ci(2)], ["votes", "Votes"]], { name: "routellm" })]))];
}
async function routingTypes() {
  const d = await load("routing.json"), c = d.cheap, title = t => { const [k, l] = t.split("/"); return `${KINDS[k]}, ${l === "en" ? "English" : "other"}`; }, list = [...c.models].sort((a, b) => mean(a.lost) - mean(b.lost)), s = { all: false };
  const near = c.types.map((t, j) => [t, list.filter(m => m.lost[j] > 0 && m.usd_out < 10).sort((a, b) => a.lost[j] - b.lost[j])[0], j]);
  const grid = live(() => heat("Points lost against the best model, by prompt type", { rows: (s.all ? list : list.slice(0, 12)).map(m => `${m.model}  ${usd(m.usd_out)}`), cols: c.types.map(title), values: (s.all ? list : list.slice(0, 12)).map(m => m.lost), min: 0, max: 34, fmt: v => num(v, 0), color: HUES[1] }));
  const kinds = Object.entries(d.types).filter(([k]) => KINDS[k]);
  return [h("section", { class: "block first" }, h("h1", {}, "Cheaper models by prompt type"), h("p", { class: "lead" }, `Each cell shows the points lost against ${esc(c.reference)}. Lighter rows indicate closer substitutes. Prices are per 1M output tokens.`),
      controls(seg("Show", [[false, "Best 12"], [true, `All ${list.length}`]], false, v => { s.all = v === true || v === "true"; grid.draw(); })), figure(null, grid, "Estimates from the table behind the live recommendations. They have no interval, and rare types are weighted toward the average of the model.")),
    block("Closest cheaper model by prompt type", "Only models with a lower output price than the best one.", lanes("Closest cheaper model by prompt type", { rows: near.map(([t, m, j]) => ({ name: title(t), v: m.lost[j], text: `${num(m.lost[j], 1)}`, tip: say(title(t), m.model, `${num(m.lost[j], 1)} points behind`, `${usd(m.usd_out)} per 1M output tokens`) })), x: { label: "Points behind the best model" } }),
      table(near.map(([t, m, j]) => ({ type: title(t), model: m.model, lost: m.lost[j], usd: m.usd_out })), [["type", "Prompt type"], ["model", "Closest cheaper model"], ["lost", "Points behind", fix(1)], ["usd", "USD per 1M output", usd]], { name: "closest" })),
    block("Accuracy of prompt-type detection", `The detector agrees with the published tags on ${pct(100 * d.types.accuracy)} of votes. Its code, math and creative writing labels are usually correct, but it misses many cases.`,
      lanes("Precision and recall by prompt type", { rows: kinds.map(([k, v]) => ({ name: KINDS[k], parts: [{ v: 100 * v.precision, text: pct(100 * v.precision), tip: say(KINDS[k], `Correct when assigned: ${pct(100 * v.precision)}`) }, { v: 100 * v.recall, color: HUES[1], text: pct(100 * v.recall), tip: say(KINDS[k], `Identified: ${pct(100 * v.recall)}`) }] })), x: { max: 100, fmt: pct } }), legend([["Correct when assigned (precision)", HUES[0]], ["Share of the type identified (recall)", HUES[1]]]),
      more("The numbers", () => table(Object.entries(d.types).filter(([, v]) => typeof v === "object").map(([k, v]) => ({ name: KINDS[k] || k, ...v })), [["name", "Type"], ["precision", "Precision", fix(3)], ["recall", "Recall", fix(3)], ["f1-score", "F1", fix(3)], ["support", "Votes", fix(0)]], { name: "type-detector" })))];
}
async function routingAgeing() {
  const d = await load("shelf.json"), n = d.new, o = d.old, s = { limit: 5, start: n.dates[0] }, starts = n.dates.slice(0, -1);
  const averages = () => Object.values(Object.groupBy(n.rows.filter(r => r.limit === s.limit), r => r.age)).map(v => ({ age: v[0].age, starts: v.length, loss_frozen: mean(v.map(r => r.loss_frozen)), loss_tuned: mean(v.map(r => r.loss_tuned)) }));
  const curve = live(() => {
    const list = averages(), avg = k => list.map(r => [r.age, r[k]]);
    return [legend([["Never updated", HUES[1]], ["Re-tuned every month", HUES[0]]]), xy("Points behind the best model on sale, by months since set-up", { cross: true, x: { label: "Months since set-up", fmt: num, title: v => `${v} months after set-up` }, y: { min: 0, label: "Points behind the best model on sale", fmt: num }, marks: [{ type: "line", pts: avg("loss_frozen"), color: HUES[1], name: "Never updated", area: true, dots: true }, { type: "line", pts: avg("loss_tuned"), color: HUES[0], name: "Re-tuned", area: true, dots: true }] })];
  });
  const mid = live(() => table(averages(), [["age", "Months"], ["starts", "Start months"], ["loss_frozen", "Behind, never updated", fix(1)], ["loss_tuned", "Behind, re-tuned", fix(1)]], { name: "averages", first: 17 }));
  const one = live(() => table(n.rows.filter(r => r.limit === s.limit && r.start === s.start), [["date", "Month"], ["age", "Months"], ["loss_frozen", "Behind, never updated", fix(1)], ["loss_tuned", "Behind, re-tuned", fix(1)], ["usd_frozen", "USD per 1,000, never updated", usd], ["usd_tuned", "USD per 1,000, re-tuned", usd], ["unlisted_share", "Traffic on models no longer listed", v => pct(100 * v)], ["models_frozen", "Models, never updated"], ["models_tuned", "Models, re-tuned"]], { name: "one-start", first: 17 }));
  const ages = [...new Set(o.from_first_start.map(r => r.age))], kinds = ["one model", "segment table"], stale = Math.max(...Object.values(o.by_age.regret_pct_of_spend).map(v => v[2]));
  const gone = k => ages.map(a => { const v = o.by_age.displaced_pct[`${k}|${s.old}|${a}`]; return v ? [a, v[0], span(v, 0) + "%"] : null; }).filter(Boolean); s.old = 2;
  const label = { "one model": "One model for everything", "segment table": "Prompt-type table" }, color = { "one model": HUES[0], "segment table": HUES[1] };
  const moved = live(() => [legend(kinds.map(k => [label[k], color[k]])), xy("Share of traffic whose model was withdrawn", { cross: true, x: { label: "Months since set-up", title: v => `${v} months after set-up` }, y: { min: 0, label: "Traffic on withdrawn models", fmt: pct }, marks: kinds.map(k => ({ type: "line", pts: gone(k), color: color[k], name: label[k], dots: true })) })]);
  return [h("section", { class: "block first" }, h("h1", {}, "How routing policies age"), h("p", { class: "lead" }, "Better models are released continually. A router that is never updated falls behind. Monthly re-tuning keeps it current."),
      controls(seg("Maximum quality loss", [2, 5, 8].map(v => [v, `${v} points`]), s.limit, v => { s.limit = v; curve.draw(); mid.draw(); one.draw(); })), figure(null, curve, `Average over start months from ${month(n.dates[0])} to ${month(starts.at(-1))}. Later months are based on fewer starts. Quality comes from published ratings, and all models are assumed to write equally long answers.`),
      more("The averages in numbers", () => mid),
      more("Results for one start month", () => [controls(pick("Set-up month", starts, s.start, v => { s.start = v; one.draw(); })), one])),
    block("Model retirement is the main risk", `Of the ${o.candidates} models we audited, ${o.retired.length} were withdrawn by ${day(o.dates.at(-1))} and ${o.repriced.length} changed price. Outdated prices never cost more than ${num(stale, 1)}% of spend.`,
      figure("Audited models still sold", xy("Audited models still sold by month", { h: 300, x: { label: "", names: o.dates.map((t, i) => [i, t.slice(0, 7)]), min: -0.6, max: o.dates.length - 0.4 }, y: { min: 0, max: o.candidates }, marks: [{ type: "cols", w: 24, color: HUES[0], tags: [[0, String(o.still_sold[0]), 0, -8, "middle", 1], [o.still_sold.length - 1, String(o.still_sold.at(-1)), 0, -8, "middle", 1]], pts: o.still_sold.map((v, i) => [i, v, say(o.dates[i], `${v} of ${o.candidates} still sold`, ...o.retired.filter(r => r[1] <= o.dates[i] && (i === 0 || r[1] > o.dates[i - 1])).map(r => `Withdrawn: ${r[0]}`))]) }] })),
      figure("Traffic affected by withdrawn models", h("div", {}, controls(seg("Maximum quality loss", [2, 5, 8].map(v => [v, `${v} points`]), 2, v => { s.old = v; moved.draw(); })), moved), "This replay covers the 2025 models only, so it understates how fast a policy ages."),
      more("Withdrawn models", () => table(o.retired.map(([model, date]) => ({ model, date })), [["model", "Model"], ["date", "Withdrawn"]], { name: "withdrawn" })),
      more("Models that changed price", () => h("ul", { class: "points" }, o.repriced.map(m => h("li", {}, m)))),
      more("The first start month in numbers", () => table(o.from_first_start, [["policy", "Policy", v => label[v] || v], ["limit", "Limit"], ["age", "Months"], ["q_frozen", "Win rate, never updated", fix(1)], ["q_tuned", "Win rate, re-tuned", fix(1)], ["usd_frozen", "USD per 1,000, never updated", usd], ["usd_tuned", "USD per 1,000, re-tuned", usd], ["regret_points", "Cost of not updating, points", fix(2)], ["regret_pct_of_spend", "Cost of not updating, % of spend", fix(2)], ["displaced_pct", "Traffic moved, %", fix(0)], ["main_frozen", "Main model, never updated"], ["main_tuned", "Main model, re-tuned"]], { name: "first-start" })),
      more("Averages over all start months", () => table(Object.keys(o.by_age.regret_points).map(k => { const [p, l, a] = k.split("|"); return { policy: label[p] || p, limit: +l, age: +a, points: o.by_age.regret_points[k], spend: o.by_age.regret_pct_of_spend[k], moved: o.by_age.displaced_pct[k] }; }), [["policy", "Policy"], ["limit", "Limit"], ["age", "Months"], ["points", "Cost of not updating, points", ci(2)], ["spend", "Cost of not updating, % of spend", ci(2)], ["moved", "Traffic moved, %", ci(0)]], { name: "all-starts" })))];
}

// ---------------------------------------------------------------- models today
const CATEGORY = { overall: "Overall", coding: "Coding", math: "Math", creative_writing: "Creative writing", expert: "Expert prompts", english: "English", non_english: "Other languages", industry_software_and_it_services: "Software and IT", industry_legal_and_government: "Legal and government",
  industry_business_and_management_and_financial_operations: "Business and finance", industry_medicine_and_healthcare: "Medicine and healthcare" };
async function today() {
  const d = await load("today.json"), s = { cat: "overall", when: "before the votes" }, p = d.price.rows, cols = Object.keys(CATEGORY);
  const map = live(() => {
    const list = d.models.filter(m => m[s.cat] != null).sort((a, b) => a.usd_out - b.usd_out || b[s.cat] - a[s.cat]); let top = -Infinity;
    const edge = list.filter(m => m[s.cat] > top && (top = m[s.cat], true)), pt = m => [m.usd_out, m[s.cat], say(m.model, `Rating ${num(m[s.cat])}`, `${usd(m.usd_in)} in, ${usd(m.usd_out)} out per 1M tokens`, `${num(m.votes)} votes`)];
    return [legend([["Best value", HUES[0]], ["Other models", GREY]]), xy("Price against rating for models on sale", { h: 480, right: 24, x: { log: true, label: "USD per 1M output tokens, log scale", fmt: usdTick }, y: { label: `Rating: ${CATEGORY[s.cat].toLowerCase()}`, fmt: num }, marks: [{ type: "dots", pts: list.filter(m => !edge.includes(m)).map(pt), color: GREY, alpha: 0.5, r: 4 }, { type: "line", step: true, pts: edge.map(pt), color: HUES[0] }, { type: "dots", pts: edge.map(pt), color: HUES[0], r: 6, tags: [[edge.length - 1, edge.at(-1).model, 0, -14, "end", 1], [0, edge[0].model, 10, 20, "start", 1]] }] }),
      more(`The ${edge.length} best-value models`, () => table([...edge].reverse(), [["model", "Model"], ["organization", "Maker"], [s.cat, "Rating", fix(0)], ["usd_in", "USD per 1M input", usd], ["usd_out", "USD per 1M output", usd]], { name: "best-for-money", first: 20 }))];
  });
  const check = live(() => {
    const c = d.votes.checks[s.when], m = c.by_model, lo = Math.min(...m.flatMap(x => [x.rating_says, x.win_rate_against_best])) - 2, hi = Math.max(...m.flatMap(x => [x.rating_says, x.win_rate_against_best])) + 2, big = Math.max(...m.map(x => x.votes)), main = c.limits.find(l => l.limit === d.main_limit);
    return [stats([num(c.auc, 3), "ROC-AUC of ratings on votes"], [`${num(c.slope[0], 1)}×`, `real gap per rated gap [${num(c.slope[1], 1)}, ${num(c.slope[2], 1)}]`], [num(c.votes), `votes between ${c.models} models`]),
      xy("Win rate by rating against win rate on votes", { h: 440, x: { min: lo, max: hi, label: "Expected win rate by rating", fmt: pct }, y: { min: lo, max: hi, label: `Win rate on votes against ${c.best}`, fmt: pct }, marks: [{ type: "line", pts: [[lo, lo], [hi, hi]], color: GREY, dash: true }, { type: "dots", pts: m.map(x => [x.rating_says, x.win_rate_against_best, say(x.model, `By rating ${num(x.rating_says, 1)}%`, `On votes ${num(x.win_rate_against_best, 1)}%`, `${num(x.votes)} votes`), x.votes]), color: HUES[0], alpha: 0.8, r: q => 4 + 9 * Math.sqrt(q[3] / big) }] }),
      note(`The dashed line marks agreement between votes and ratings. Larger dots represent more votes. Ratings of ${/^\d{4}-/.test(c.ratings) ? day(c.ratings) : c.ratings} outperform a coin flip by ${span(c.gain, 3)} log loss. Overall ratings perform about as well: ${span(c.gain_overall, 3)}.`),
      h("h3", {}, `${main.limit}-point quality limit: ${main.holds ? "holds" : "not shown to hold"}`),
      lanes("Points lost on votes, by quality limit", { kind: "dot", rows: c.limits.map(l => ({ name: `Limit ${l.limit}: ${l.pick}`, v: l.lost[0], lo: l.lost[1], hi: l.lost[2], color: l.holds ? HUES[2] : HUES[1], text: num(l.lost[0], 1), tip: say(l.pick, `Loss expected from ratings: ${num(l.rating_says, 1)}`, `Loss on votes: ${span(l.lost)}`, `Saves ${pct(l.saved_pct)}`) })), x: { label: `Points lost to ${c.best}, with 95% interval` } }),
      more("The numbers", () => [table(c.limits, [["limit", "Limit"], ["pick", "Model picked"], ["rating_says", "Lost by rating", fix(1)], ["lost", "Lost on votes", ci(1)], ["saved_pct", "Saved, %", fix(0)], ["holds", "Limit holds", v => v ? "yes" : "not shown"]], { name: "limits" }), table(m, [["model", "Model"], ["rating", "Rating", fix(0)], ["rating_says", "Win rate by rating, %", fix(1)], ["win_rate_against_best", "Win rate on votes, %", fix(1)], ["votes", "Votes"]], { name: "ratings-and-votes" })])];
  });
  const at = (k) => p.map((r, i) => [i, r[k], `${usd(r[k])}, ${r[k === "usd_per_1k" ? "model" : "best_model"]}`]);
  return [h("section", { class: "block first" }, h("h1", {}, "Current models"), h("p", { class: "lead" }, `${d.excluded.priced} models with a published rating and a verified price. The blue line marks the best rating available at each price.`),
      controls(pick("Rated on", cols.map(c => [c, CATEGORY[c]]), s.cat, v => { s.cat = v; map.draw(); })), figure(null, map, `LMArena ratings of ${day(d.excluded.ratings_date)} with LiteLLM prices of ${day(d.excluded.price_date)}. Ratings do not measure your specific task. Their reliability is tested below.`),
      more(`All ${d.models.length} models`, () => table(d.models, [["model", "Model"], ["organization", "Maker"], ["usd_in", "USD per 1M input", usd], ["usd_out", "USD per 1M output", usd], ["reasoning", "Bills hidden tokens"], ...cols.map(c => [c, CATEGORY[c], fix(0)]), ["overall_lower", "Overall, low", fix(0)], ["overall_upper", "Overall, high", fix(0)], ["votes", "Votes"], ["license", "License"], ["price_source", "Price source"]], { name: "models-on-sale" })),
      more(`${d.excluded.excluded.length} models excluded`, () => table(d.excluded.excluded, [["model", "Model"], ["organization", "Maker"], ["rating", "Rating", fix(0)], ["reason", "Reason"]], { name: "left-out" }))),
    block("The cost of equal quality has fallen", `Matching the best-rated model of ${month(p[0].date)} (${esc(d.price.reference)}) cost ${usd(p[0].usd_per_1k)} per 1,000 answers then and ${usd(p.at(-1).usd_per_1k)} now. The best-rated model remains expensive.`,
      legend([["Cheapest model rated at least as high", HUES[2]], ["Best-rated model of the month", HUES[1]]]),
      figure(null, xy("Price of matching the best model of the first month", { cross: true, x: { names: p.map((r, i) => [i, r.date.slice(0, 7)]), title: i => month(p[i].date), min: 0, max: p.length - 1 }, y: { log: true, label: "USD per 1,000 answers, log scale", fmt: usdTick }, marks: [{ type: "line", step: true, pts: at("best_usd_per_1k"), color: HUES[1], name: "Best" }, { type: "line", step: true, pts: at("usd_per_1k"), color: HUES[2], name: "Cheapest at the first month's best quality", area: true }] }), "Real chat mix and average answer lengths of 2025. Visible tokens only: reasoning models bill more. Each maker's best-rated setting counts."),
      more("Month by month", () => table(p, [["date", "Month"], ["model", "Cheapest at that quality"], ["usd_per_1k", "USD per 1,000", usd], ["models", "Models at that quality"], ["best_model", "Best-rated model"], ["best_usd_per_1k", "USD per 1,000", usd]], { name: "price-of-quality", first: 17 }))),
    block("Reliability of the ratings", "Ratings rank models well but understate the gaps between them. Test a cheaper model on your own traffic before switching.", controls(seg("Ratings used", [["before the votes", "Published before the votes"], ["latest", "Latest"]], s.when, v => { s.when = v; check.draw(); })), check,
      note(`${num(d.votes.votes)} votes from ${day(d.votes.from)} to ${day(d.votes.to)} (${esc(d.votes.dataset)}). They cover one month and one task, web development. The selection method is not published. The criteria were set before any winner was read.`))];
}
