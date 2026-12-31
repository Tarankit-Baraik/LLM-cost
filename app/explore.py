from textwrap import wrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.common import DIVERGING, HUES, colors, frame, read, show
from src.config import CFG
from src.evaluation.metrics import density
from src.labels import label

GROUPS = ["Prompt type", "Language", "Result", "Split", "Provider A", "Month"]
RAW = ["Prompt characters", "Turns", "Answer length, A (tokens)", "Answer length, B (tokens)"]

st.title("Explore the votes")
df = read("explore.parquet")
st.caption(f"A random sample of {len(df):,} votes. Model columns are always A minus B. Prompt text is not shown, because it can hold personal data.")

cols = st.columns(3)
for c, g in zip(cols, ["Prompt type", "Language", "Split"]):
    options = sorted(df[g].unique())
    keep = c.multiselect(g, options, default=options)
    df = df[df[g].isin(keep)]
if len(df) < 20:
    st.info("Fewer than 20 votes match these filters. Select more groups.")
    st.stop()
numeric = RAW + [c for c in df if c not in GROUPS + RAW and c not in ("Topic", "t-SNE 1", "t-SNE 2", "UMAP 1", "UMAP 2")]

st.subheader("One variable")
a, b, c, d = st.columns(4)
var = a.selectbox("Variable", numeric, format_func=label)
kind = b.selectbox("Chart", ["Histogram", "Density curve (KDE)", "Box plot", "Violin plot"])
group = c.selectbox("Compare by", ["No groups"] + GROUPS)
positive = df[var].min() > 0
log = d.toggle("Logarithmic scale", value=positive and var in RAW, disabled=not positive, help="Only for variables that are always above zero.")
x = df[[var] + ([] if group == "No groups" else [group])].dropna()
x["value"] = np.log10(x[var]) if log else x[var]
by = None if group == "No groups" else group
name = label(var) + (" (log10)" if log else "")
order = sorted(df[group].unique()) if by else []
style = dict(color=by, color_discrete_map=colors(order), category_orders={group: order}, color_discrete_sequence=HUES, labels={"value": name})
if kind == "Histogram":
    show(px.histogram(x, x="value", nbins=60, barmode="overlay", opacity=0.6 if by else 1, histnorm="percent" if by else None, **style))
elif kind == "Density curve (KDE)":
    parts = [(g, density(v.value.to_numpy())) for g, v in (x.groupby(by) if by else [("All votes", x)]) if len(v) > 20 and v.value.nunique() > 1]
    k = pd.concat([pd.DataFrame({"value": p[0], "density": p[1], group: g}) for g, p in parts]) if parts else pd.DataFrame(columns=["value", "density", group])
    show(px.line(k, x="value", y="density", **style))
elif kind == "Box plot":
    show(px.box(x, y="value", x=by, points="outliers", **style))
else:
    show(px.violin(x, y="value", x=by, box=True, points=False, **style))
stats = (x.groupby(by) if by else x.groupby(lambda _: "All votes"))[var].describe()
st.dataframe(stats.round(3), width="stretch")

st.subheader("Correlation")
corr = read("diagnostics/correlation.json")
m = pd.DataFrame(corr["values"], corr["features"], corr["features"]).astype(float)
pick = st.multiselect("Inputs", list(m), default=list(m)[:20], format_func=label)
if len(pick) > 1:
    names = [label(p) for p in pick]
    show(go.Figure(go.Heatmap(z=m.loc[pick, pick], x=names, y=names, zmin=-1, zmax=1, colorscale=DIVERGING)).update_yaxes(autorange="reversed"), 700)
st.caption("Spearman rank correlation on training votes.")

st.subheader("Pairs of variables")
few = st.multiselect("Variables", numeric, default=CFG["diagnostics"]["pair_plot"], max_selections=6, format_func=label)
tint = st.selectbox("Colour by", ["Language", "Split", "Result", "Prompt type"])
if len(few) > 1:
    s = df.sample(min(len(df), 1500), random_state=0)
    fig = px.scatter_matrix(s, dimensions=few, color=tint, labels={v: "<br>".join(wrap(label(v), 16)) for v in few}, opacity=0.4, color_discrete_map=colors(sorted(df[tint].unique())))
    show(fig.update_traces(diagonal_visible=False, marker_size=3), 800)

st.subheader("Prompts by meaning")
way = st.radio("Projection", ["PCA", "t-SNE", "UMAP"], horizontal=True)
shade = st.selectbox("Colour points by", ["Prompt type", "Language", "Result"])
px_, py_ = ("pc_00", "pc_01") if way == "PCA" else (f"{way} 1", f"{way} 2")
only = st.selectbox("Show", ["Everything"] + sorted(df[shade].unique()))
df = df.join(read("umap.parquet"))
s = df.dropna(subset=[px_]) if only == "Everything" else df[df[shade] == only].dropna(subset=[px_])
show(px.scatter(s, x=px_, y=py_, color=shade, color_discrete_map=colors(sorted(df[shade].unique())), hover_data=["Topic"], opacity=0.5,
                labels={px_: "Component 1", py_: "Component 2"}).update_traces(marker_size=4), 600)
var2 = read("diagnostics/pca.json")["explained_variance"]
st.caption(f"The first two PCA components hold {100 * sum(var2[:2]):.0f}% of the variance of the prompt embeddings; the {len(var2)} used by the models hold {100 * sum(var2):.0f}%.")
st.write("Topics found by k-means, with their most typical words:")
st.dataframe(frame("diagnostics/topics.json").round(0), hide_index=True, width="stretch")
