import streamlit as st

from src.ui_components import (
    render_header,
    render_sources
)


SUGGESTED_QUESTIONS = [
    (
        "Machine Learning",
        "How does Random Forest work?"
    ),
    (
        "Deep Learning",
        "What is backpropagation in PyTorch?"
    ),
    (
        "MLOps",
        "How does MLflow Tracking work?"
    ),
    (
        "Generative AI",
        "What is Retrieval-Augmented Generation?"
    )
]
def initialize_chat():

    if "messages" not in st.session_state:
        st.session_state.messages = []

def clear_chat():
  st.session_state.messages = []
def render_welcome():

    st.markdown(
        """
        <div class="welcome-section">
            <div class="welcome-label">
                YOUR KNOWLEDGE WORKSPACE
            </div>
            <h1>Ask better questions.<br>Get grounded answers.</h1>
            <p>
                Explore Data Science, Machine Learning,
                Deep Learning, MLOps and Generative AI
                with document-grounded answers.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("#### Start with a question")
    st.caption("Choose a prompt below or write your own in the message box.")

    columns = st.columns(2)

    selected_question = None

    for index, (category, question) in enumerate(
        SUGGESTED_QUESTIONS
    ):

        with columns[index % 2]:

            with st.container(border=True):

                st.markdown(f"**{category}**")

                if st.button(
                    question,
                    key=f"suggestion_{index}",
                    width="stretch"
                ):
                    selected_question = question

    return selected_question
def render_chat_history():

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            if message.get("success", True):

                st.markdown(message["content"])

            else:

                st.error(message["content"])

            if message["role"] == "assistant":

                render_sources(
                    message.get("sources", [])
                )
def process_question(question, rag_service):

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching the knowledge base..."
        ):

            result = rag_service.safe_rag_answer(
                question
            )

        # Display answer
        if result["success"]:

            st.markdown(result["answer"])

            render_sources(result["sources"])

        else:

            st.error(result["answer"])

    # Store assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
        "success": result["success"]
    })
def render_assistant(rag_service):

    initialize_chat()

    render_header(
        "AI Assistant",
        "Explore your technical knowledge base."
    )

    selected_question = None

    # Welcome screen or conversation history
    if not st.session_state.messages:

        selected_question = render_welcome()

    else:

        render_chat_history()

    # User input
    user_question = st.chat_input(
        "Ask a technical question..."
    )

    question = user_question or selected_question

    # Process question
    if question:

        process_question(
            question,
            rag_service
        )

        st.rerun()
