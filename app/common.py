"""Shared helpers for the pages: load artifacts, draw charts. No modelling here."""
import json

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS, RESULTS
from src.features.labels import label

# A colour-blind-checked order. Each name keeps its colour on every chart, whatever is filtered.
HUES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES, DIVERGING = ["#e8f1fc", "#257de0", "#0b2f5c"], ["#257de0", "#d9d9d9", "#ec4647"]
TASKS = {"Preference: which answer wins": "preference", "Cost: how many tokens": "cost"}


@st.cache_data
def read(name, folder="artifacts"):
    path = (ARTIFACTS if folder == "artifacts" else RESULTS) / name
    return pd.read_parquet(path) if path.suffix == ".parquet" else json.loads(path.read_text())


def frame(name, folder="artifacts"):
    return pd.DataFrame(read(name, folder))


def colors(names):
    """name -> colour, fixed by the full list of names. Beyond eight names the rest are grey."""
    return {n: HUES[i] if i < len(HUES) else "#8c8c8c" for i, n in enumerate(names)}


def show(fig, height=420, **layout):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), **layout)
    st.plotly_chart(fig, width="stretch")


def task_picker():
    return TASKS[st.radio("Task", list(TASKS), horizontal=True)]


def nice(columns):
    """Labels for a select box: plain names, with the column name kept for reference."""
    return {c: label(c) for c in columns}


def spread(df, column, name):
    """Turns a [value, low, high] column into three numeric columns."""
    v = pd.DataFrame(df[column].tolist(), index=df.index, columns=[name, f"{name}: low", f"{name}: high"])
    return pd.concat([df.drop(columns=column), v], axis=1)
