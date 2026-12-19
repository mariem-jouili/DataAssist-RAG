import html
import streamlit as st

from src.config import (
    APP_NAME,
    APP_VERSION,
    ASSETS_DIR,
    EMBEDDING_DIMENSION
)


# ==============================
# Custom CSS
# ==============================

def load_css():

    css_file = ASSETS_DIR / "style.css"

    if css_file.exists():
        st.markdown(
            f"<style>{css_file.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


# ==============================
# Application header
# ==============================

def render_header(title, subtitle):

    st.markdown(
        f"""
        <div class="page-header">
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================
# Section header
# ==============================

def render_section(title, description=None):

    st.subheader(title)

    if description:
        st.caption(description)


# ==============================
# Metric card
# ==============================

def render_metric_card(label, value, description=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                {html.escape(str(label))}
            </div>
            <div class="metric-value">
                {html.escape(str(value))}
            </div>
            <div class="metric-description">
                {html.escape(str(description))}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==============================
# Knowledge base statistics
# ==============================

def render_statistics(stats):

    col1, col2, col3 = st.columns(3)

    with col1:
        render_metric_card(
            "Documents",
            stats["documents"],
            "Technical PDF files"
        )

    with col2:
        render_metric_card(
            "Indexed Chunks",
            stats["chunks"],
            "Stored in ChromaDB"
        )

    with col3:
        render_metric_card(
            "Embedding Dimensions",
            EMBEDDING_DIMENSION,
            "Vector representation"
        )


# ==============================
# Retrieved sources
# ==============================

def render_sources(sources):

    if not sources:
        return

    st.markdown("**Retrieved Sources**")

    grouped_sources = {}

    for source in sources:

        key = (
            source["source"],
            source["page"]
        )

        grouped_sources.setdefault(key, []).append(
            source["content"]
        )

    for (filename, page), contents in grouped_sources.items():

        with st.expander(f"{filename} | Page {page}"):

            for index, content in enumerate(contents, start=1):

                st.caption(f"Retrieved chunk {index}")
                st.text(content)

                if index < len(contents):
                    st.divider()


# ==============================
# Footer
# ==============================

def render_footer():

    st.markdown(
        f"""
        <div class="app-footer">
            <p>{APP_NAME} · v{APP_VERSION}</p>
            <p>Powered by LangChain, ChromaDB and Gemini</p>
            <p>AI-generated answers. Verify the cited sources.</p>
        </div>
        """,
        unsafe_allow_html=True
    )