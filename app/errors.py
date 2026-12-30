import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.common import BLUES, DIVERGING, HUES, frame, read, show, spread, task_picker
from src.evaluation import metrics as mt

st.title("Where the models go wrong")
task = task_picker()
pref = task == "preference"
c = read(f"comparison_{task}.json")
names = [m["name"] for m in c["models"]]
winner = next(m["name"] for m in c["models"] if m["model"] == c["winner"])
p = read(f"predictions_{task}.parquet")
model = st.selectbox("Model", names, index=names.index(winner))
groups = list(p.select_dtypes("category"))
left, right = st.columns(2)
dim = left.selectbox("Limit to", ["All rows"] + groups)
if dim != "All rows":
    p = p[p[dim] == right.selectbox("Value", sorted(p[dim].dropna().unique()))]
y, m = p.y.to_numpy(float), p[model].to_numpy(float)

if pref:
    decided = y != 0.5
    st.caption(f"{len(p):,} later votes. {decided.sum():,} have a winner; ties are left out of the matrix below.")
    if len(np.unique(y[decided])) < 2:
        st.info("This group has too few decided votes.")
        st.stop()
    st.subheader("Confusion matrix")
    a, b = st.columns(2)
    cut = a.slider("Say “A wins” when the predicted chance is at least", 0.05, 0.95, 0.5, 0.01)
    shares = b.toggle("Show shares of each actual outcome", value=False)
    k = mt.confusion(m[decided], y[decided], cut)
    z = np.array([[k["tp"], k["fn"]], [k["fp"], k["tn"]]], float)
    text = z / z.sum(1, keepdims=True) if shares else z
    fig = go.Figure(go.Heatmap(z=text, x=["Predicted: A wins", "Predicted: B wins"], y=["Actual: A wins", "Actual: B wins"], colorscale=BLUES, showscale=False,
                               text=[[f"{v:.1%}" if shares else f"{v:,.0f}" for v in r] for r in text], texttemplate="%{text}", textfont_size=22))
    show(fig.update_yaxes(autorange="reversed"), 380)
    for col, (n, v) in zip(st.columns(4), mt.rates(k).items()):
        col.metric(n.capitalize(), f"{v:.3f}")
    st.subheader("Predicted chances by actual outcome")
    h = pd.DataFrame({"Predicted chance that A wins": 1 / (1 + np.exp(-m)), "Outcome": np.select([y == 1, y == 0], ["A won", "B won"], "Tie or both bad")})
    show(px.histogram(h, x="Predicted chance that A wins", color="Outcome", barmode="overlay", opacity=0.6, nbins=60, histnorm="percent", color_discrete_sequence=HUES))
else:
    e = y - m
    st.caption(f"{len(p):,} later answers. Residual = actual minus predicted log tokens. A residual of 0.69 means the answer was twice as long as predicted.")
    a, b = st.columns(2)
    with a:
        show(px.histogram(x=e, nbins=80, labels={"x": "Residual"}, title="Residuals", color_discrete_sequence=HUES))
    with b:
        q = mt.qq(e)
        fig = px.scatter(x=q[0], y=q[1], labels={"x": "Expected if normal", "y": "Observed"}, title="Q-Q plot", color_discrete_sequence=HUES)
        show(fig.add_scatter(x=[-3, 3], y=[-3, 3], mode="lines", name="Normal", line=dict(dash="dash", color="grey"), showlegend=False))
    s = pd.DataFrame({"Predicted log tokens": m, "Residual": e}).sample(min(len(p), 6000), random_state=0)
    fig = px.scatter(s, x="Predicted log tokens", y="Residual", opacity=0.25, title="Residual against prediction", color_discrete_sequence=HUES)
    show(fig.update_traces(marker_size=4).add_hline(0, line_dash="dash"), 460)

st.subheader("Performance by segment")
t = frame(f"slices_{task}.json")
a, b = st.columns(2)
cut_by = a.selectbox("Segment", t.slice.unique())
options = {"log_loss": "Log loss", "roc_auc": "ROC-AUC", "accuracy": "Accuracy", "f1": "F1", "calibration_error": "Calibration error"} if pref else {
    "rmse_log": "RMSE (log)", "mae_log": "MAE (log)", "r2_log": "R² (log)", "bias_log": "Bias (log)", "median_ape_pct": "Median error, %"}
metric = b.selectbox("Metric", list(options), format_func=options.get)
s = t[t.slice == cut_by]
order = s.drop_duplicates("value").value.tolist()
grid = s.pivot(index="value", columns="model", values=metric).loc[order, [n for n in names if n in set(s.model)]]
rows = s.drop_duplicates("value").set_index("value")["rows"]
signed = metric == "bias_log"
fig = go.Figure(go.Heatmap(z=grid.to_numpy(), x=list(grid), y=[f"{v} ({rows[v]:,})" for v in order], colorscale=DIVERGING if signed else BLUES,
                           zmid=0 if signed else None, text=grid.round(3).to_numpy(), texttemplate="%{text}"))
show(fig.update_yaxes(autorange="reversed", type="category"), max(320, 26 * len(order) + 120))
st.caption(f"{options[metric]} on later votes. The number of rows is in brackets; segments under the minimum size are left out.")
g = s[s.winner_gain.notna()][["value", "rows", "winner_gain"]]
st.write(f"Improvement of {winner} over the strongest baseline in each segment, with 95% intervals (above zero is better):")
st.dataframe(spread(g, "winner_gain", "improvement").sort_values("improvement").round(4), hide_index=True, width="stretch")

st.subheader(f"Worst clusters for {winner}")
st.caption("A small decision tree splits the later votes by loss. Each row is one leaf, worst first.")
st.dataframe(frame(f"clusters_{task}.json").round(3), hide_index=True, width="stretch")
