import streamlit as st

from src.config import (
    APP_NAME,
    APP_VERSION,
    APP_DESCRIPTION,
    EMBEDDING_DIMENSION,
    GEMINI_MODEL,
    TOP_K
)

from src.rag_service import RAGService

from src.ui_components import (
    load_css,
    render_footer
)

from views.assistant import (
    render_assistant,
    clear_chat
)

from views.knowledge_base import render_knowledge_base
from views.evaluation import render_evaluation
st.set_page_config(
    page_title=APP_NAME,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_css()
@st.cache_resource(show_spinner=False)
def get_rag_service():

    return RAGService()
def start_new_chat():

    clear_chat()

    st.session_state.navigation = "AI Assistant"
def render_sidebar(rag_service):

    stats = rag_service.get_statistics()

    with st.sidebar:

        # Application branding
        st.markdown(
            f"""
            <div class="sidebar-brand">
                <h2>🧠 {APP_NAME}</h2>
                <p>{APP_DESCRIPTION}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # New conversation
        st.button(
            "＋ New chat",
            type="primary",
            use_container_width=True,
            on_click=start_new_chat
        )

        # Navigation
        st.markdown(
            '<div class="sidebar-label">Workspace</div>',
            unsafe_allow_html=True
        )

        page = st.radio(
            "Navigation",
            options=[
                "AI Assistant",
                "Knowledge Base",
                "Evaluation"
            ],
            key="navigation",
            label_visibility="collapsed"
        )

        st.divider()

        # Knowledge base statistics
        st.markdown(
            '<div class="sidebar-label">Knowledge Base</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"Documents: **{stats['documents']}**"
        )

        st.markdown(
            f"Indexed chunks: **{stats['chunks']}**"
        )

        st.markdown(
            f"Dimensions: **{EMBEDDING_DIMENSION}**"
        )

        st.divider()

        # System configuration
        st.markdown(
            '<div class="sidebar-label">System Configuration</div>',
            unsafe_allow_html=True
        )

        st.caption("Generation Model")
        st.markdown(f"**{GEMINI_MODEL}**")

        st.caption("Vector Database")
        st.markdown("**ChromaDB**")

        st.caption("Retrieval Configuration")
        st.markdown(f"**Top-K = {TOP_K}**")

        st.divider()

        # Initialization status
        st.markdown(
            """
            <div class="sidebar-status">
                <span class="status-dot"></span>
                System ready
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(f"Version {APP_VERSION}")

    return page
def main():

    # Initialize navigation
    if "navigation" not in st.session_state:

        st.session_state.navigation = "AI Assistant"

    # Initialize RAG service
    try:

        with st.spinner("Initializing DataAssist AI..."):

            rag_service = get_rag_service()

    except Exception:

        st.error(
            "Unable to initialize DataAssist AI."
        )

        st.info(
            "Please verify the API key, embedding model "
            "and ChromaDB configuration."
        )

        st.stop()

    # Render sidebar
    selected_page = render_sidebar(rag_service)

    # Page routing
    if selected_page == "AI Assistant":

        render_assistant(rag_service)

    elif selected_page == "Knowledge Base":

        render_knowledge_base(rag_service)

    elif selected_page == "Evaluation":

        render_evaluation()

    # Application footer
    render_footer()
if __name__ == "__main__":

    main()
