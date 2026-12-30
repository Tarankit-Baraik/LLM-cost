import pandas as pd
import plotly.express as px
import streamlit as st

from app.common import HUES, frame, read, show
from src.config import CFG
from src.features.labels import label

st.title("Data quality")
clean = read("diagnostics/cleaning.json")
st.subheader("From raw download to training rows")
st.dataframe(pd.DataFrame(clean["steps"]), hide_index=True, width="stretch")

st.subheader("Raw against cleaned columns")
st.caption(f"Outliers lie more than {CFG['diagnostics']['outlier_iqr']} interquartile ranges outside the middle half. They are kept: long chats are real.")
st.dataframe(pd.DataFrame(clean["columns"]).round(2), hide_index=True, width="stretch")

st.subheader("Missing values and outliers in the model inputs")
f = frame("diagnostics/features.json")
f.insert(1, "name", f.feature.map(label))
split = st.radio("Split", ["training", "test"], horizontal=True)
f = f[f.split == split].drop(columns="split")
missing = f[f.missing_pct > 0]
st.write(f"{len(missing)} of {len(f)} inputs have missing values: " + (", ".join(f"{n} ({p:.0f}%)" for n, p in zip(missing.name, missing.missing_pct)) or "none")
         + ". Prices are missing for models with no price source.")
st.dataframe(f.round(3), hide_index=True, width="stretch")

st.subheader("Splits")
st.caption("Votes are split by time. A session or repeated prompt never appears on both sides.")
s = frame("diagnostics/splits.json").round(1)
st.dataframe(s, hide_index=True, width="stretch")
types = s.melt("split", [c for c in s if c in ("code_pct", "creative_pct", "math_pct", "other_pct")], "Prompt type", "Share of votes, %")
types["Prompt type"] = types["Prompt type"].str.removesuffix("_pct")
show(px.bar(types, x="Share of votes, %", y="split", color="Prompt type", orientation="h", color_discrete_sequence=HUES, title="Prompt types per split"))

st.subheader("Drift")
d = frame("diagnostics/drift.json")
d["name"] = d.feature.map(label)
which = st.selectbox("Comparison", d.comparison.unique())
d = d[d.comparison == which].sort_values("psi", ascending=False)
warn, alert = CFG["diagnostics"]["psi_warn"], CFG["diagnostics"]["psi_alert"]
st.caption(f"Population stability index (PSI): above {warn} is a moderate shift, above {alert} a large one.")
fig = px.bar(d.head(15), x="psi", y="name", orientation="h", labels={"psi": "PSI", "name": ""}, color_discrete_sequence=HUES, title="Largest shifts")
fig.add_vline(alert, line_dash="dash").update_yaxes(autorange="reversed")
show(fig, 480)
st.dataframe(d[["name", "level", "psi", "ks", "mean_before", "mean_after", "feature"]].round(3), hide_index=True, width="stretch")

st.subheader("Licenses, checked against each publisher's page")
st.dataframe(pd.DataFrame(read("diagnostics/licenses.json").items(), columns=["dataset", "license"]), hide_index=True)
