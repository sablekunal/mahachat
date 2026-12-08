"""Streamlit Documentation & Benchmarks Page — served at http://localhost:8501/docs."""

from __future__ import annotations

from pathlib import Path
import re
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
DOCS_MD = BASE_DIR / "docs" / "index.md"
ASSETS_DIR = BASE_DIR / "docs" / "assets"

st.set_page_config(
    page_title="MahaChat Docs — Benchmarks, Charts & Corpus Architecture",
    layout="wide",
)

if not DOCS_MD.exists():
    st.error(f"Documentation file not found: {DOCS_MD}")
    st.stop()

raw_md = DOCS_MD.read_text(encoding="utf-8")

# Split on markdown image tags so each chart renders natively via st.image()
IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

pos = 0
for match in IMAGE_RE.finditer(raw_md):
    text_chunk = raw_md[pos : match.start()].strip()
    if text_chunk:
        st.markdown(text_chunk)

    alt_text = match.group(1)
    rel_path = match.group(2)
    img_path = (DOCS_MD.parent / rel_path).resolve()
    if img_path.exists():
        st.image(str(img_path), caption=alt_text, use_container_width=True)
    else:
        st.warning(f"Image not found: {img_path}")

    pos = match.end()

remaining = raw_md[pos:].strip()
if remaining:
    st.markdown(remaining)
