import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.common import HUES, colors, frame, read, show, spread
from src.config import CFG

st.title("Does routing pay off?")
hidden = st.radio("Hidden reasoning tokens", ["main", "visible", "high"], horizontal=True,
                  format_func={"main": "Best estimate", "visible": "None billed", "high": "Five times the visible tokens"}.get)
r = read("router.json")

st.subheader("Do the new models route better?")
s = pd.DataFrame(r["scenarios"][hidden])
g, low, high = r["gate"]["utility_gain_points"]
st.write(f"**{'Yes' if r['gate']['passed'] else 'Not proven'}** by the rule fixed in advance: net utility against version 1's table changes by {g:.2f} points "
         f"(95% interval {low:.2f} to {high:.2f}) at the {r['main_limit']}-point setting with the best estimate of hidden tokens.")
order = list(s.policy.unique())
fig = go.Figure()
for name, hue in colors(order).items():
    k = s[s.policy == name]
    fig.add_scatter(x=[v[0] for v in k.saved_pct], y=[v[0] for v in k.loss], name=name, mode="lines+markers", line=dict(color=hue, width=2),
                    text=[f"limit {v} points" for v in k.limit], hovertemplate="%{text}<br>saved %{x:.1f}%<br>quality lost %{y:.2f} points")
fig.update_xaxes(title=f"Money saved against always using {r['reference']}, %").update_yaxes(title="Quality lost, points (lower is better)")
show(fig, 480)
limit = st.select_slider("Allowed quality loss, points", r["limits"], value=r["main_limit"])
k = s[s.limit == limit].drop(columns=["limit", "lambda"])
for col in ("loss", "saved_pct", "usd_per_1k", "utility_gain_points"):
    k = spread(k, col, {"loss": "quality lost", "saved_pct": "saved %", "usd_per_1k": "USD per 1,000", "utility_gain_points": "utility against v1 table"}[col])
st.dataframe(k.round(2), hide_index=True, width="stretch")

st.subheader("Version 1 audit: routing against simpler choices")
later = read(f"later_votes_{hidden}.json", "results")
p = pd.DataFrame(later["policies"])
for col, n in (("loss", "quality lost"), ("saved_pct", "saved %"), ("usd_per_1k", "USD per 1,000"), ("vs_random_mix", "against a random mix")):
    p = spread(p, col, n)
p["models"] = p.models.map(lambda m: ", ".join(f"{a} {b:.0%}" for a, b in m.items()))
st.dataframe(p.round(2), hide_index=True, width="stretch")
st.caption("“Against a random mix” compares each policy with randomly mixing single models at the same cost. Below zero means routing adds nothing.")

st.subheader("Shelf life with new models arriving")
sh = read("shelf_life_2026.json")
q = pd.DataFrame(sh["rows"])
lim = st.radio("Allowed quality loss, points", sorted(q.limit.unique()), index=1, horizontal=True)
q = q[q.limit == lim]
m = q.groupby("age")[["loss_frozen", "loss_tuned"]].mean().rename(columns={"loss_frozen": "Router never updated", "loss_tuned": "Router re-tuned every month"})
fig = px.line(m.reset_index().melt("age", var_name="Router", value_name="loss"), x="age", y="loss", color="Router", color_discrete_sequence=HUES, markers=True,
              labels={"age": "Months since set-up", "loss": "Points behind the best model on sale"})
show(fig)
st.caption(f"Average over start months from {sh['dates'][0]} to {sh['dates'][-2]}; older ages rest on fewer starts. Quality comes from LMArena's published ratings, not from votes in this data. "
           "All models are assumed to write equally long answers.")
start = st.selectbox("Set-up month", sh["dates"][:-1])
st.dataframe(q[q.start == start].drop(columns=["start", "limit"]).round(2), hide_index=True, width="stretch")
old = read("shelf_life.json", "results")
st.write(f"Version 1's replay kept the 2025 models only. By {old['dates'][-1]} these had been withdrawn:")
st.dataframe(pd.DataFrame(old["retired"], columns=["model", "withdrawn"]), hide_index=True)

st.subheader("Do published ratings predict real votes on 2026 models?")
new = read("votes_2026.json")
when = st.radio("Ratings used", list(new["checks"]), horizontal=True, format_func=lambda k: {"before the votes": "Published before the votes (main test)", "latest": "Latest"}[k])
c = new["checks"][when]
st.write(f"**Ratings carry over: {'yes' if c['ratings_carry_over'] else 'no'}.** On {c['votes']:,} votes between {c['models']} models, the ratings of {c['ratings']} beat a coin flip by "
         f"{c['gain'][0]:.3f} log loss [{c['gain'][1]:.3f}, {c['gain'][2]:.3f}]; AUC is {c['auc']:.3f}. Real gaps were {c['slope'][0]:.1f} times as large as the ratings say "
         f"[{c['slope'][1]:.1f}, {c['slope'][2]:.1f}].")
main = next(x for x in c["limits"] if x["limit"] == CFG["current_models"]["main_limit"])
st.write(f"**Points limit of {main['limit']} holds: {'yes' if main['holds'] else 'not shown'}.** The model picked by the rule lost {main['lost'][0]:.1f} points "
         f"[{main['lost'][1]:.1f}, {main['lost'][2]:.1f}] to {c['best']}. A negative loss is a gain.")
st.dataframe(spread(pd.DataFrame(c["limits"]), "lost", "points lost on votes").rename(columns={"rating_says": "points lost by rating", "saved_pct": "saved %"}).round(1),
             hide_index=True, width="stretch")
m = pd.DataFrame(c["by_model"])
fig = px.scatter(m, x="rating_says", y="win_rate_against_best", size="votes", size_max=18, hover_name="model", hover_data=["votes"], color_discrete_sequence=HUES,
                 labels={"rating_says": "Expected win rate by rating, %", "win_rate_against_best": "Win rate on votes, %"}, title=f"Win rate against {c['best']}")
low, high = m[["rating_says", "win_rate_against_best"]].min().min() - 2, m[["rating_says", "win_rate_against_best"]].max().max() + 2
show(fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(dash="dash", color="#8c8c8c")), 460)
st.caption(f"{new['votes']:,} votes from {new['from']} to {new['to']} in {new['dataset']}. One month, one kind of task (building websites), and nobody knows how the votes were selected. "
           "On the dashed line, votes agree with the ratings. The rules were fixed before any winner was read; see PROGRESS.md.")

st.subheader("Models on sale now")
ex = read("current_excluded.json")
st.caption(f"LMArena ratings of {ex['ratings_date']} with LiteLLM prices of {ex['price_date']}. Based on ratings; the section above shows how far these hold on votes. "
           f"{ex['priced']} models have an exact price match; {len(ex['excluded'])} do not and are listed below.")
now = read("current_models.parquet")
cat = st.selectbox("Rating category", [c for c in now if c not in ("model", "organization", "license", "votes", "price_source", "usd_in", "usd_out", "reasoning", "overall_lower", "overall_upper", "ratings_date", "price_date")])
fig = px.scatter(now, x="usd_out", y=cat, log_x=True, hover_name="model", hover_data=["usd_in", "votes"], color_discrete_sequence=HUES,
                 labels={"usd_out": "USD per 1M output tokens", cat: f"Rating: {cat.replace('_', ' ')}"})
show(fig, 500)
st.dataframe(now.round(2), hide_index=True, width="stretch")
with st.expander("Models left out"):
    st.dataframe(pd.DataFrame(ex["excluded"]).round(0), hide_index=True, width="stretch")
