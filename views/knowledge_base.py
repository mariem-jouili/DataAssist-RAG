import pandas as pd
import streamlit as st
import plotly.express as px

from pypdf import PdfReader
from collections import Counter

from src.config import (
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    EMBEDDING_MODEL,
    COLLECTION_NAME
)

from src.ui_components import (
    render_header,
    render_section,
    render_statistics
)
def get_document_information(rag_service):

    metadata = rag_service.collection.get(
        include=["metadatas"]
    )["metadatas"]

    chunk_counts = Counter(
        item["source"]
        for item in metadata
        if item and "source" in item
    )

    documents = []

    for pdf_file in sorted(DATA_DIR.glob("*.pdf")):

        reader = PdfReader(pdf_file)

        documents.append({
            "Document": pdf_file.name,
            "Pages": len(reader.pages),
            "Chunks": chunk_counts.get(pdf_file.name, 0),
            "Size (KB)": round(
                pdf_file.stat().st_size / 1024, 2
            ),
            "Status": (
                "Indexed"
                if chunk_counts.get(pdf_file.name, 0) > 0
                else "Not indexed"
            )
        })

    return pd.DataFrame(documents)
def render_document_library(df):

    render_section(
        "Document Library",
        "Browse the technical documents in your knowledge base."
    )

    search = st.text_input(
        "Search documents",
        placeholder="Search by document name...",
        key="document_search"
    )

    filtered_df = df.copy()

    if search:

        filtered_df = filtered_df[
            filtered_df["Document"].str.contains(
                search,
                case=False,
                regex=False
            )
        ]

    st.dataframe(
        filtered_df,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        f"Showing {len(filtered_df)} of {len(df)} documents"
    )
def render_chunk_distribution(df):

    render_section(
        "Chunk Distribution",
        "Number of indexed chunks per document."
    )

    chart_df = df.sort_values(
        "Chunks",
        ascending=True
    )

    fig = px.bar(
        chart_df,
        x="Chunks",
        y="Document",
        orientation="h",
        text="Chunks",
        color_discrete_sequence=["#6BA3F5"]
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=420,
        xaxis_title="Number of chunks",
        yaxis_title=None,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=40, t=10, b=10),
        font=dict(
            family="Arial",
            size=12
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )
def render_document_download(df):

    render_section(
        "Document Access",
        "Download the original PDF documentation."
    )

    selected_document = st.selectbox(
        "Select a document",
        options=df["Document"].tolist()
    )

    if selected_document:

        pdf_path = DATA_DIR / selected_document

        if pdf_path.exists():

            st.download_button(
                label="Download PDF",
                data=pdf_path.read_bytes(),
                file_name=selected_document,
                mime="application/pdf",
                width="stretch"
            )
def render_index_configuration():

    render_section(
        "Index Configuration",
        "Technical configuration of the retrieval pipeline."
    )

    configuration = {
        "Vector Store": "ChromaDB",
        "Collection": COLLECTION_NAME,
        "Index Type": "HNSW",
        "Distance Metric": "Cosine",
        "Chunk Size": f"{CHUNK_SIZE} characters",
        "Chunk Overlap": f"{CHUNK_OVERLAP} characters",
        "Retrieval Top-K": TOP_K,
        "Embedding Model": EMBEDDING_MODEL
    }

    columns = st.columns(2)

    for index, (label, value) in enumerate(
        configuration.items()
    ):

        with columns[index % 2]:

            with st.container(border=True):

                st.caption(label)
                st.markdown(f"**{value}**")
def render_knowledge_base(rag_service):

    render_header(
        "Knowledge Base",
        "Explore and inspect your indexed technical documentation."
    )

    # Knowledge base statistics
    stats = rag_service.get_statistics()

    render_statistics(stats)

    st.divider()

    # Load document information
    df = get_document_information(rag_service)

    if df.empty:

        st.warning("No PDF documents were found.")
        return

    # Document library
    render_document_library(df)

    st.divider()

    # Explore the index and access the original documents side by side.
    chart_column, access_column = st.columns([2, 1])
    with chart_column:
        render_chunk_distribution(df)
    with access_column:
        render_document_download(df)

    st.divider()

    # Index configuration
    render_index_configuration()
