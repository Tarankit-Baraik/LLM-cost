import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.common import HUES, colors, frame, read, show, spread, task_picker

st.title("Compare models")
task = task_picker()
c = read(f"comparison_{task}.json")
pref = task == "preference"
t = pd.DataFrame(c["models"])
name = dict(zip(t.model, t.name))
paint = colors([n for m, n in name.items() if m not in name or not t.set_index("model").baseline[m]] + list(t.name[t.baseline]))
st.write(f"**Winner on validation: {name[c['winner']]}.** Strongest simple baseline: {name[c['reference']]}. "
         f"On {c['test_rows']:,} later {'votes' if pref else 'answers'} the winner is "
         + ("better, and the 95% interval excludes zero." if c["beats_baseline"] else "not proven better: the 95% interval includes zero."))
st.caption("Models were chosen on validation loss only. Click a column header to sort.")

num = {"validation_loss": "Validation loss"} | (
    {"log_loss": "Log loss", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "f1": "F1", "precision": "Precision", "recall": "Recall", "accuracy": "Accuracy",
     "brier": "Brier score", "calibration_error": "Calibration error"} if pref else
    {"rmse_log": "RMSE (log)", "mae_log": "MAE (log)", "r2_log": "R² (log)", "mae_tokens": "MAE, tokens", "rmse_tokens": "RMSE, tokens", "mape_pct": "MAPE, %",
     "median_ape_pct": "Median error, %", "total_cost_error_pct": "Error in total tokens, %"})
speed = {"fit_seconds": "Training, CPU seconds", "latency_ms_p50": "One prediction, ms (median)", "latency_ms_p95": "One prediction, ms (95th percentile)", "size_mb": "Size, MB"}
st.dataframe(t[["name", *num, *speed]].rename(columns={"name": "Model", **num, **speed}).round(4), hide_index=True, width="stretch")
if not pref:
    st.caption("MAPE is inflated by very short answers, where a small miss is a large percentage. Prefer the log errors and the median.")

st.subheader("Improvement over the strongest baseline")
g = spread(t[t.model != c["reference"]], "gain_over_baseline", "gain")
fig = go.Figure(go.Scatter(x=g.gain, y=g.name, mode="markers", marker=dict(size=10, color=HUES[0]),
                           error_x=dict(type="data", symmetric=False, array=g["gain: high"] - g.gain, arrayminus=g.gain - g["gain: low"])))
fig.add_vline(0, line_dash="dash").update_xaxes(title=f"Drop in {'log loss' if pref else 'squared log error'} on later votes, with 95% interval (right is better)")
show(fig.update_yaxes(autorange="reversed"))

if pref:
    st.subheader("Curves on later votes")
    curves = read("curves.json")
    kind = st.selectbox("Curve", ["ROC", "Precision-recall", "Calibration", "Cumulative gains", "Lift"])
    key = {"ROC": "roc", "Precision-recall": "pr", "Calibration": "calibration", "Cumulative gains": "gains", "Lift": "lift"}[kind]
    chosen = st.multiselect("Models", list(curves), default=list(dict.fromkeys([name[c["winner"]], name[c["reference"]], "Linear", "LightGBM"])))
    axes = {"roc": ("False positive rate", "True positive rate"), "pr": ("Recall", "Precision"), "calibration": ("Predicted chance that A wins", "Observed share"),
            "gains": ("Share of votes, highest predictions first", "Share of A wins found"), "lift": ("Share of votes, highest predictions first", "Lift over random")}[key]
    fig = go.Figure([go.Scatter(x=curves[m][key]["x"], y=curves[m][key]["y"], name=m, mode="lines+markers" if key == "calibration" else "lines",
                                line=dict(color=paint.get(m), width=2)) for m in chosen])
    if key in ("roc", "calibration", "gains"):
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Chance" if key != "calibration" else "Perfect", line=dict(dash="dash", color="grey", width=1))
    show(fig.update_xaxes(title=axes[0]).update_yaxes(title=axes[1]), 520, showlegend=True)
    st.caption("Curves lie close together because votes are noisy: two people often disagree about the same pair of answers.")
else:
    st.subheader("Predicted against actual")
    p = read("predictions_cost.parquet")
    m = st.selectbox("Model", list(t.name), index=list(t.name).index(name[c["winner"]]))
    s = p.sample(6000, random_state=0)
    s = pd.DataFrame({"Predicted tokens": np.expm1(s[m]), "Actual tokens": np.expm1(s.y)}).clip(lower=1)
    fig = px.scatter(s, x="Predicted tokens", y="Actual tokens", log_x=True, log_y=True, opacity=0.25, color_discrete_sequence=HUES)
    ends = [s.min().min(), s.max().max()]
    show(fig.update_traces(marker_size=4).add_scatter(x=ends, y=ends, mode="lines", name="Perfect", line=dict(dash="dash", color="grey")), 560)

st.subheader("Ablation: what each group of inputs adds")
a = pd.DataFrame(read("ablation.json")[task])
unit = "log loss" if pref else "RMSE on log tokens"
add = a[a.kind == "add"]
step = add.loss.diff()
fig = go.Figure(go.Waterfall(x=add.step, y=[add.loss.iloc[0], *step.iloc[1:]], measure=["absolute"] + ["relative"] * (len(add) - 1),
                             text=[f"{add.loss.iloc[0]:.4f}"] + [f"{v:+.4f}" for v in step.iloc[1:]],
                             decreasing_marker_color=HUES[0], increasing_marker_color=HUES[1], totals_marker_color="#8c8c8c"))
low = add.loss.min() - (add.loss.max() - add.loss.min()) * 0.3
show(fig.update_yaxes(title=f"Validation {unit}", range=[low, add.loss.max() + (add.loss.max() - low) * 0.1]).add_hline(add.loss.iloc[-1], line_dash="dot"), 480)
st.caption("LightGBM with tuned settings, validation folds. Groups are added from left to right. Blue steps lower the loss, which is better. The axis does not start at zero.")
rest = a[a.gain.notna()].copy()
rest = spread(rest, "gain", "improvement")
st.dataframe(rest.rename(columns={"loss": f"validation {unit}"}).round(5), hide_index=True, width="stretch")
st.caption(f"Improvement is the drop in {'log loss' if pref else 'squared log error'} with a 95% interval: against the previous step for “+” rows, against the full model for the others. "
           "The leaky row uses answer length, which nobody knows before the answer exists. It shows the ceiling a leak would fake.")

st.subheader("Tuning history")
fam = st.selectbox("Model family", ["lightgbm", "xgboost", "catboost", "mlp", "linear"], format_func={v: k for k, v in {n: m for m, n in name.items()}.items()}.get)
o = read(f"tuning/{task}_{fam}.json")
tr = pd.DataFrame(o["trials"])
tr["best so far"] = tr.loss.where(tr.state == "complete").cummin().ffill()
left, right = st.columns(2)
with left:
    fig = px.scatter(tr, x="number", y="loss", color="state", labels={"number": "Trial", "loss": f"Validation {unit}"}, color_discrete_map={"complete": HUES[0], "pruned": "#8c8c8c"})
    show(fig.add_scatter(x=tr.number, y=tr["best so far"], mode="lines", name="best so far", line=dict(color=HUES[1])))
with right:
    if o["importance"]:
        show(px.bar(x=list(o["importance"].values()), y=list(o["importance"]), orientation="h", labels={"x": "Share of the variation in loss", "y": ""},
                    color_discrete_sequence=HUES, title="Which settings mattered").update_yaxes(autorange="reversed"))
st.write(f"{len(tr)} trials in {o['seconds']:.0f} seconds. Best settings:", o["best_params"], "Pruned trials stopped after a weak first or second fold. Their loss covers fewer folds, so it cannot be compared with the others.")
