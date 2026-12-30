"""Landslide analysis website.

Run from the repo folder (it opens in your browser):

    streamlit run app/streamlit_app.py

Three pages: what the analysis found, a page where anyone can upload their own
landslide CSV and get the same checks and the death-risk model, and how it was done.
No login. Uploaded files stay in memory and are never saved.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Landslide analysis", page_icon="🌍", layout="wide")

from style import apply_style  # noqa: E402
from views import GITHUB, page_findings, page_method, page_upload  # noqa: E402

apply_style("#1d4ed8", "#0891b2", "#4f46e5")

pages = [
    st.Page(page_findings, title="Findings", icon="📊", default=True),
    st.Page(page_upload, title="Try your own data", icon="📤", url_path="try"),
    st.Page(page_method, title="How it was done", icon="🛠️", url_path="method"),
]
st.navigation(pages).run()
with st.sidebar:
    st.caption("Made by Ejjurothu Gowtham")
    st.caption(f"[Code on GitHub]({GITHUB})")
