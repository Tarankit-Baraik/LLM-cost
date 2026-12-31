import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.common import HUES, show
from src import serve
from src.config import CFG

st.title("What if")
st.caption("Computed live on this page. Your prompt is not stored or logged.")
known = serve.models()
names = list(known.model)

with st.form("ask"):
    prompt = st.text_area("Prompt", "Write a Python function that merges two sorted lists.", max_chars=CFG["serving"]["max_prompt_chars"])
    a, b, c = st.columns(3)
    one = a.selectbox("Model A", names, index=names.index("gemini-2.5-pro"))
    two = b.selectbox("Model B", names, index=names.index("gemini-2.5-flash"))
    turns = c.number_input("Turns in the chat", 1, CFG["serving"]["max_turns"], 1)
    d, e, f = st.columns(3)
    pool = d.radio("Recommend from", ["2025", "2026"], format_func={"2025": "2025 models, tested on votes", "2026": "Models on sale now, from ratings"}.get)
    limit = e.select_slider("Quality you accept to lose, points", CFG["routing"]["limits"][1:], value=CFG["routing"]["main_limit"])
    ratio = f.number_input("Billed tokens per visible token (models on sale now)", 1.0, float(CFG["serving"]["max_hidden_ratio"]), float(CFG["serving"]["hidden_ratio"]), 0.5, help="Reasoning models bill tokens you never see. The 2025 models use measured or assumed ratios.")
    st.form_submit_button("Predict")

try:
    p = serve.predict(prompt, one, two, turns)
    r = serve.recommend(prompt, limit, pool, turns, hidden_ratio=ratio if pool == "2026" else None)
except ValueError as error:
    st.error(str(error))
    st.stop()

st.subheader("Which answer would a person prefer?")
low, high = p["interval"]
a, b, c = st.columns(3)
a.metric(f"{one} wins", f"{p['probability_a']:.1%}")
b.metric(f"{p['interval_level']:.0%} interval", f"{low:.1%} to {high:.1%}")
c.metric("Detected prompt", f"{p['prompt_type']}, {'English' if p['english'] else 'other language'}")
st.caption(f"Model: {p['model']}. Ties count as half a win. The interval covers uncertainty in the fitted model, not the taste of one person.")

st.subheader("How long and how expensive?")
st.dataframe(pd.DataFrame(p["answers"]).round(2), hide_index=True, width="stretch",
             column_config={"tokens_low": f"tokens, low ({p['interval_level']:.0%})", "tokens_high": f"tokens, high ({p['interval_level']:.0%})"})

st.subheader("Why?")
x = p["explanation"]
steps = x["contributions"]
fig = go.Figure(go.Waterfall(orientation="h", y=[s["label"] + ("" if s["value"] is None else f" = {s['value']:.2f}") for s in steps] + ["Prediction"],
                             x=[s["log_odds"] for s in steps] + [0], measure=["relative"] * len(steps) + ["total"],
                             increasing_marker_color=HUES[7], decreasing_marker_color=HUES[0], totals_marker_color="#8c8c8c"))
show(fig.update_yaxes(autorange="reversed").update_xaxes(title=f"Log odds that {one} wins"), 480)
st.caption(f"Exact contributions from {x['model']}, which on its own predicts {x['probability_a']:.1%}. Inputs about models are {one} minus {two}.")

st.subheader("Recommended model")
a, b, c = st.columns(3)
a.metric("Use", r["model"])
b.metric("Instead of", r["best_single_model"])
c.metric("Saving", f"{r['saving_pct']:.0f}%")
st.caption(f"{r['basis']} Quality estimate: {r['method']}.")
st.dataframe(pd.DataFrame(r["candidates"]).round(2), hide_index=True, width="stretch")
