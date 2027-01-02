"""The website. Start with: streamlit run streamlit_app.py

web/ holds the pages, static/data/ the stored results (written by src/site.py). Python only hosts them and answers live predictions.
"""
import hashlib
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
SCRIPTS = ("kit", "charts", "wave", "views", "evidence", "site")
# Addresses of the first dashboard, so old links still open the right page.
PLACES = {"try": ["try"], "routing": ["routing"], "today": ["today"], "predictions": ["predictions"], "explore": ["data", "explore"], "data": ["data", "quality"],
          "compare": ["predictions"], "errors": ["predictions", "errors"], "explain": ["predictions", "explain"], "router": ["routing"], "whatif": ["try"]}


@st.cache_resource
def site():
    """(component, version of the stored results). Read once per server."""
    data = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((ROOT / "static/data").glob("*.gz")))).hexdigest()[:12]
    read = lambda name: (ROOT / "web" / name).read_text()
    return st.components.v2.component("site", html='<div class="site"></div>', css=read("site.css"), js="\n".join([f"const LOGO = `{read('logo.svg')}`;", *(read(f"{s}.js") for s in SCRIPTS)]), isolate_styles=False), data


def answer():
    """Runs when a visitor presses Predict. Everything in `q` comes from a browser, so it is converted and checked here and in src/serve.py."""
    from src import serve  # here, because it loads the models

    q = st.session_state.site.ask or {}
    try:
        pool, text, turns = str(q["pool"]), str(q["prompt"]), int(q["turns"])
        out = {"predict": serve.predict(text, str(q["model_a"]), str(q["model_b"]), turns),
               "recommend": serve.recommend(text, float(q["limit"]), pool, turns, hidden_ratio=float(q["ratio"]) if pool == "2026" else None)}
    except ValueError as error:
        out = {"error": str(error)}
    except (KeyError, TypeError, OverflowError):
        out = {"error": "Fill in every field, then press Predict again."}
    st.session_state.answer = {"id": q.get("id")} | out


def page(start=("home", "")):
    component, version = site()
    component(key="site", data={"version": version, "base": "app/static/data/", "start": [*start, ""][:2], "answer": st.session_state.get("answer")}, on_ask_change=answer)


st.set_page_config(page_title="LLM-cost: model selection and routing audit", page_icon=str(ROOT / "web/logo.svg"), layout="wide", initial_sidebar_state="collapsed")
st.navigation([st.Page(page, title="LLM-cost", default=True), *(st.Page(lambda start=start: page(start), title=name, url_path=name) for name, start in PLACES.items())], position="hidden").run()
