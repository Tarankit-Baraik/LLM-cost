"""Dashboard. Start with: streamlit run streamlit_app.py"""
import streamlit as st

st.set_page_config(page_title="LLM-cost", layout="wide")
st.navigation([
    st.Page("app/overview.py", title="Overview", default=True),
    st.Page("app/data.py", title="Data"),
    st.Page("app/explore.py", title="Explore"),
    st.Page("app/compare.py", title="Compare models"),
    st.Page("app/errors.py", title="Errors"),
    st.Page("app/explain.py", title="Explain"),
    st.Page("app/router.py", title="Router"),
    st.Page("app/whatif.py", title="What-if"),
]).run()
