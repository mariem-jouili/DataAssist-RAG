import pandas as pd
import streamlit as st
import plotly.express as px

from src.config import EVALUATION_DIR, TOP_K

from src.ui_components import (
    render_header,
    render_section,
    render_metric_card
)
def load_evaluation_data():

    files = {
        "retrieval_results": "retrieval_results.csv",
        "retrieval_metrics": "retrieval_metrics.csv",
        "generation_results": "generation_results.csv",
        "generation_metrics": "generation_metrics.csv"
    }

    data = {}

    for key, filename in files.items():

        file_path = EVALUATION_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Evaluation file not found: {filename}"
            )

        data[key] = pd.read_csv(file_path)

    return data
def render_performance_overview(data):

    retrieval = data["retrieval_metrics"]
    generation = data["generation_metrics"]

    precision = retrieval["Precision@4"].mean()
    hit_rate = retrieval["Hit Rate@4"].mean()
    mrr = retrieval["Reciprocal Rank@4"].mean()

    generation_score = generation["score"].mean()

    columns = st.columns(4)

    with columns[0]:
        render_metric_card(
            "Retrieval Precision",
            f"{precision:.0%}",
            "Precision@4"
        )

    with columns[1]:
        render_metric_card(
            "Hit Rate",
            f"{hit_rate:.0%}",
            "Hit Rate@4"
        )

    with columns[2]:
        render_metric_card(
            "Mean Reciprocal Rank",
            f"{mrr:.2f}",
            "MRR@4"
        )

    with columns[3]:
        render_metric_card(
            "Generation Quality",
            f"{generation_score:.0%}",
            "Overall score"
        )
def render_retrieval_evaluation(data):

    render_section(
        "Retrieval Performance",
        "Evaluation of retrieved document relevance."
    )

    df = data["retrieval_metrics"]

    chart_df = pd.DataFrame({
        "Metric": [
            "Precision@4",
            "Hit Rate@4",
            "MRR@4"
        ],
        "Score": [
            df["Precision@4"].mean(),
            df["Hit Rate@4"].mean(),
            df["Reciprocal Rank@4"].mean()
        ]
    })

    fig = px.bar(
        chart_df,
        x="Metric",
        y="Score",
        text="Score",
        color_discrete_sequence=["#3155A6"]
    )

    fig.update_traces(
        texttemplate="%{text:.0%}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=350,
        yaxis=dict(
            range=[0, 1.15],
            tickformat=".0%"
        ),
        xaxis_title=None,
        yaxis_title="Score",
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=20, b=10)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.metric(
        "Average Similarity",
        f"{df['Average Similarity'].mean():.4f}"
    )

    with st.expander("View detailed retrieval metrics"):

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )
def render_generation_evaluation(data):

    render_section(
        "Generation Quality",
        "Evaluation of generated answer quality."
    )

    df = data["generation_metrics"].copy()

    df["Metric"] = (
        df["metric"]
        .str.replace("_", " ", regex=False)
        .str.title()
    )

    fig = px.bar(
        df,
        x="score",
        y="Metric",
        orientation="h",
        text="score",
        color_discrete_sequence=["#3155A6"]
    )

    fig.update_traces(
        texttemplate="%{text:.0%}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=350,
        xaxis=dict(
            range=[0, 1.15],
            tickformat=".0%"
        ),
        yaxis=dict(
            autorange="reversed"
        ),
        xaxis_title="Score",
        yaxis_title=None,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=40, t=10, b=10)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    with st.expander("View detailed generation metrics"):

        st.dataframe(
            df[["Metric", "score"]],
            hide_index=True,
            use_container_width=True
        )
def render_generation_evaluation(data):

    render_section(
        "Generation Quality",
        "Evaluation of generated answer quality."
    )

    df = data["generation_metrics"].copy()

    df["Metric"] = (
        df["metric"]
        .str.replace("_", " ", regex=False)
        .str.title()
    )

    fig = px.bar(
        df,
        x="score",
        y="Metric",
        orientation="h",
        text="score",
        color_discrete_sequence=["#3155A6"]
    )

    fig.update_traces(
        texttemplate="%{text:.0%}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        height=350,
        xaxis=dict(
            range=[0, 1.15],
            tickformat=".0%"
        ),
        yaxis=dict(
            autorange="reversed"
        ),
        xaxis_title="Score",
        yaxis_title=None,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=40, t=10, b=10)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    with st.expander("View detailed generation metrics"):

        st.dataframe(
            df[["Metric", "score"]],
            hide_index=True,
            use_container_width=True
        )
def render_evaluation_statistics(data):

    render_section(
        "Evaluation Dataset",
        "Overview of the manually evaluated questions and chunks."
    )

    df = data["retrieval_results"]

    total_questions = df["question_id"].nunique()
    total_chunks = len(df)

    relevant_chunks = int(df["relevant"].sum())

    non_relevant_chunks = (
        total_chunks - relevant_chunks
    )

    columns = st.columns(4)

    with columns[0]:
        render_metric_card(
            "Test Questions",
            total_questions,
            "Evaluation dataset"
        )

    with columns[1]:
        render_metric_card(
            "Retrieved Chunks",
            total_chunks,
            f"Top-K = {TOP_K}"
        )

    with columns[2]:
        render_metric_card(
            "Relevant Chunks",
            relevant_chunks,
            "Manually validated"
        )

    with columns[3]:
        render_metric_card(
            "Non-relevant Chunks",
            non_relevant_chunks,
            "Retrieval noise"
        )
def render_relevance_distribution(data):

    df = data["retrieval_results"]

    relevant = int(df["relevant"].sum())
    non_relevant = len(df) - relevant

    chart_df = pd.DataFrame({
        "Relevance": [
            "Relevant",
            "Non-relevant"
        ],
        "Chunks": [
            relevant,
            non_relevant
        ]
    })

    fig = px.pie(
        chart_df,
        names="Relevance",
        values="Chunks",
        hole=0.65,
        color="Relevance",
        color_discrete_map={
            "Relevant": "#3155A6",
            "Non-relevant": "#CBD5E1"
        }
    )

    fig.update_traces(
        textinfo="percent+value"
    )

    fig.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(
            orientation="h",
            y=-0.1
        ),
        annotations=[
            dict(
                text=f"<b>{len(df)}</b><br>Chunks",
                x=0.5,
                y=0.5,
                font_size=20,
                showarrow=False
            )
        ]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )
def render_detailed_results(data):

    render_section(
        "Detailed Evaluation Results",
        "Inspect retrieved chunks and generated answers."
    )

    retrieval_tab, generation_tab = st.tabs([
        "Retrieval Results",
        "Generation Results"
    ])

    with retrieval_tab:

        df = data["retrieval_results"]

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            label="Download Retrieval Results",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="retrieval_results.csv",
            mime="text/csv"
        )

    with generation_tab:

        df = data["generation_results"]

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            label="Download Generation Results",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="generation_results.csv",
            mime="text/csv"
        )
def render_evaluation():

    render_header(
        "Evaluation Dashboard",
        "Monitor retrieval performance and generation quality."
    )

    try:

        data = load_evaluation_data()

    except (
        FileNotFoundError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError
    ) as e:

        st.error(str(e))
        return

    # Global performance
    render_performance_overview(data)

    st.divider()

    # Retrieval and generation evaluation
    col1, col2 = st.columns(2)

    with col1:
        render_retrieval_evaluation(data)

    with col2:
        render_generation_evaluation(data)

    st.divider()

    # Evaluation dataset
    render_evaluation_statistics(data)

    st.divider()

    # Relevance distribution
    render_section(
        "Retrieved Chunk Relevance",
        "Distribution of relevant and non-relevant chunks."
    )

    render_relevance_distribution(data)

    st.divider()

    # Detailed results
    render_detailed_results(data)

    st.divider()

    # Evaluation limitations
    st.info(
        "This evaluation is preliminary and based on "
        "two manually evaluated technical questions. "
        "The results are not representative of all "
        "possible queries."
    )
