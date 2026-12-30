import streamlit as st

from app.common import read

st.title("LLM-cost: does routing between language models pay off?")
info = read("run_info.json")
pref, cost, router, shelf = read("comparison_preference.json"), read("comparison_cost.json"), read("router.json"), read("serving_info.json")
best = {c["task"]: next(m for m in c["models"] if m["model"] == c["winner"]) for c in (pref, cost)}
base = {c["task"]: next(m for m in c["models"] if m["model"] == c["reference"]) for c in (pref, cost)}

a, b, c = st.columns(3)
a.metric("Human votes", f"{info['votes']:,}")
b.metric("Preference: ROC-AUC on later votes", f"{best['preference']['roc_auc']:.3f}", f"{best['preference']['roc_auc'] - base['preference']['roc_auc']:+.3f} against {base['preference']['name']}")
c.metric("Cost: R² on later votes (log tokens)", f"{best['cost']['r2_log']:.3f}", f"{best['cost']['r2_log'] - base['cost']['r2_log']:+.3f} against {base['cost']['name']}")

st.subheader("Answers, by the rules fixed in advance")
g, low, high = best["preference"]["gain_over_baseline"]
st.write(f"- **Do new models predict preference better?** {'Yes' if pref['beats_baseline'] else 'Not proven'}. {best['preference']['name']} changes log loss by "
         f"{g:.4f} against {base['preference']['name']} (95% interval {low:.4f} to {high:.4f}, positive is better).")
g, low, high = best["cost"]["gain_over_baseline"]
st.write(f"- **Do they predict answer length better?** {'Yes' if cost['beats_baseline'] else 'Not proven'}. {best['cost']['name']} cuts squared error on log tokens by "
         f"{g:.3f} (95% interval {low:.3f} to {high:.3f}).")
g, low, high = router["gate"]["utility_gain_points"]
st.write(f"- **Do they route better than version 1's prompt-type table?** {'Yes' if router['gate']['passed'] else 'Not proven'}. Net utility changes by {g:.2f} points "
         f"(95% interval {low:.2f} to {high:.2f}). Live recommendations use: {shelf['router']}.")
st.caption(f"Written by the pipeline on {info['generated']} from code version {info['commit']}. Votes run from {info['votes_from']} to {info['votes_to']}. "
           "These are stored results, not live data. Only the What-if page computes something new.")
