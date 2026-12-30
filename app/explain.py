import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.common import DIVERGING, HUES, read, show, task_picker
from src.config import CFG
from src.features.labels import label

st.title("What drives the predictions")
task = task_picker()
pref = task == "preference"
i, s = read(f"importance_{task}.json"), read(f"shap_{task}.parquet")
unit = "log odds that A wins" if pref else "log tokens"
st.caption(f"SHAP values come from {i['tree_model']}, the best tree model, because they are exact there. The overall winner is {i['winner']}. "
           f"{len(s):,} later {'votes' if pref else 'answers'} are shown." + (" Model inputs are A minus B." if pref else ""))

st.subheader("Overall importance")
a, b = st.columns(2)
top = pd.DataFrame(i["shap"]).head(20)
with a:
    show(px.bar(top, x="mean_abs_shap", y=top.feature.map(label), orientation="h", labels={"mean_abs_shap": f"Average size of effect ({unit})", "y": ""}, title="SHAP",
                color_discrete_sequence=HUES).update_yaxes(autorange="reversed"), 560)
perm = pd.DataFrame(i["permutation"])
with b:
    perm["name"] = perm.feature.map(label)
    keep = perm.groupby("name").loss_increase.max().nlargest(20).index
    fig = px.bar(perm[perm.name.isin(keep)], x="loss_increase", y="name", color="model", barmode="group", orientation="h", category_orders={"name": list(keep)},
                 labels={"loss_increase": "Rise in loss when shuffled", "name": "", "model": ""}, title="Permutation importance", color_discrete_sequence=HUES)
    show(fig, 560)
g = pd.DataFrame(i["shap_groups"]).set_index("group").join(pd.DataFrame(i["permutation_groups"]).pivot(index="group", columns="model", values="loss_increase").add_prefix("Shuffled, "))
st.write("The same by group of inputs. Shuffling a whole group is fairer when inputs overlap, as the history features do.")
st.dataframe(g.sort_values("mean_abs_shap", ascending=False).round(5), width="stretch")

st.subheader("Summary plot")
feats = [c.removeprefix("shap ") for c in s if c.startswith("shap ") and c not in ("shap base", "shap rest")]
rng, parts = np.random.default_rng(0), []
for k, f in enumerate(feats[:15]):
    v = s[f"value {f}"]
    parts.append(pd.DataFrame({"effect": s[f"shap {f}"], "y": k + rng.uniform(-0.3, 0.3, len(s)), "rank": v.rank(pct=True), "value": v, "name": label(f)}))
d = pd.concat(parts)
fig = px.scatter(d, x="effect", y="y", color="rank", color_continuous_scale=DIVERGING, hover_data={"name": True, "value": ":.3f", "y": False}, opacity=0.6,
                 labels={"effect": f"Effect on the prediction ({unit})", "rank": "Input value,<br>low to high"}, render_mode="webgl")
fig.update_yaxes(tickvals=list(range(15)), ticktext=[label(f) for f in feats[:15]], title="", autorange="reversed")
show(fig.update_traces(marker_size=4), 640)

st.subheader("Dependence")
a, b = st.columns(2)
f = a.selectbox("Input", feats, format_func=label)
other = b.selectbox("Colour by", feats, index=1, format_func=label)
fig = px.scatter(x=s[f"value {f}"], y=s[f"shap {f}"], color=s[f"value {other}"], color_continuous_scale=DIVERGING, opacity=0.6, render_mode="webgl",
                 range_color=list(s[f"value {other}"].quantile([0.02, 0.98])),
                 labels={"x": label(f), "y": f"Effect ({unit})", "color": label(other).replace(" ", "<br>", 1)})
show(fig.update_traces(marker_size=5), 460)

st.subheader("One prediction, step by step")
r = s.iloc[st.number_input("Example", 0, len(s) - 1, 0, help="Any of the sampled later votes.")]
parts = r[[f"shap {f}" for f in feats]].rename(lambda c: c.removeprefix("shap "))
big = parts.reindex(parts.abs().sort_values(ascending=False).index)[:CFG["serving"]["top_features"]]
rest = parts.sum() - big.sum() + r["shap rest"]
fig = go.Figure(go.Waterfall(orientation="h", y=["Starting point", *[f"{label(k)} = {r[f'value {k}']:.2f}" for k in big.index], "All other inputs", "Prediction"],
                             x=[r["shap base"], *big, rest, 0], measure=["absolute"] + ["relative"] * (len(big) + 1) + ["total"],
                             increasing_marker_color=HUES[7], decreasing_marker_color=HUES[0], totals_marker_color="#8c8c8c"))
show(fig.update_yaxes(autorange="reversed").update_xaxes(title=unit), 520)
total = r["shap base"] + big.sum() + rest
st.write(f"Predicted chance that A wins: **{1 / (1 + np.exp(-total)):.1%}**" if pref else f"Predicted answer length: **{np.expm1(total):,.0f} tokens**")
