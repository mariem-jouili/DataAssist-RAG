import pytest

from unittest.mock import MagicMock
from langchain_core.documents import Document
from google.genai.errors import APIError

from src.rag_service import RAGService


# =========================================
# FIXTURE
# =========================================

@pytest.fixture
def rag_service():

    service = RAGService.__new__(RAGService)

    service.retriever = MagicMock()
    service.generation_chain = MagicMock()
    service.collection = MagicMock()

    return service


# =========================================
# INVALID QUESTIONS
# =========================================

@pytest.mark.parametrize(
    "question",
    ["", "   ", None, 123]
)
def test_invalid_question(rag_service, question):

    result = rag_service.safe_rag_answer(question)

    assert result["success"] is False
    assert result["answer"] == "Please enter a valid question."
    assert result["sources"] == []

    rag_service.retriever.invoke.assert_not_called()


# =========================================
# NO DOCUMENTS FOUND
# =========================================

def test_no_documents_found(rag_service):

    rag_service.retriever.invoke.return_value = []

    result = rag_service.safe_rag_answer(
        "What is Random Forest?"
    )

    assert result["success"] is False
    assert result["answer"] == "No documents were found."
    assert result["sources"] == []

    rag_service.generation_chain.invoke.assert_not_called()


# =========================================
# EMPTY CONTEXT
# =========================================

def test_empty_context(rag_service):

    rag_service.retriever.invoke.return_value = [
        Document(page_content="   ")
    ]

    result = rag_service.safe_rag_answer(
        "What is Random Forest?"
    )

    assert result["success"] is False
    assert result["answer"] == "The retrieved context is empty."
    assert result["sources"] == []

    rag_service.generation_chain.invoke.assert_not_called()


# =========================================
# SUCCESSFUL RAG ANSWER
# =========================================

def test_successful_rag_answer(rag_service):

    rag_service.retriever.invoke.return_value = [
        Document(
            page_content=(
                "Random Forest combines multiple decision trees."
            ),
            metadata={
                "source": "machine_learning.pdf",
                "page": 15
            }
        )
    ]

    rag_service.generation_chain.invoke.return_value = (
        "Random Forest is an ensemble of decision trees."
    )

    result = rag_service.safe_rag_answer(
        "What is Random Forest?"
    )

    assert result["success"] is True

    assert result["answer"] == (
        "Random Forest is an ensemble of decision trees."
    )

    assert len(result["sources"]) == 1

    assert result["sources"][0]["source"] == (
        "machine_learning.pdf"
    )

    assert result["sources"][0]["page"] == 15

    rag_service.retriever.invoke.assert_called_once_with(
        "What is Random Forest?"
    )

    rag_service.generation_chain.invoke.assert_called_once_with({
        "context": (
            "Source: machine_learning.pdf\n"
            "Page: 15\n"
            "Content: Random Forest combines multiple decision trees."
        ),
        "question": "What is Random Forest?"
    })


# =========================================
# EMPTY GENERATED ANSWER
# =========================================

def test_empty_generated_answer(rag_service):

    rag_service.retriever.invoke.return_value = [
        Document(
            page_content="Random Forest documentation.",
            metadata={
                "source": "machine_learning.pdf",
                "page": 15
            }
        )
    ]

    rag_service.generation_chain.invoke.return_value = ""

    result = rag_service.safe_rag_answer(
        "What is Random Forest?"
    )

    assert result["success"] is False
    assert result["answer"] == "No answer could be generated."
    assert result["sources"] == []


# =========================================
# UNEXPECTED ERROR
# =========================================

def test_unexpected_error(rag_service):

    rag_service.retriever.invoke.side_effect = (
        RuntimeError("Simulated retrieval error")
    )

    result = rag_service.safe_rag_answer(
        "What is Random Forest?"
    )

    assert result["success"] is False

    assert result["answer"] == (
        "An error occurred. Please try again later."
    )

    assert result["sources"] == []


# =========================================
# GEMINI API ERROR HANDLING
# =========================================

@pytest.mark.parametrize(
    "status_code, expected_message",
    [
        (400, "Invalid API request."),
        (401, "API authentication or access error."),
        (403, "API authentication or access error."),
        (404, "The Gemini model is unavailable."),
        (429, "API quota or rate limit reached."),
        (500, "Gemini service is temporarily unavailable."),
        (502, "Gemini service is temporarily unavailable."),
        (503, "Gemini service is temporarily unavailable."),
        (504, "Gemini service is temporarily unavailable.")
    ]
)
def test_api_error_handling(
    rag_service,
    status_code,
    expected_message
):

    error = APIError(
        status_code,
        {
            "error": {
                "code": status_code,
                "message": "Simulated API error"
            }
        }
    )

    rag_service.retriever.invoke.return_value = [
        Document(
            page_content="Technical documentation.",
            metadata={
                "source": "machine_learning.pdf",
                "page": 15
            }
        )
    ]

    rag_service.generation_chain.invoke.side_effect = error

    result = rag_service.safe_rag_answer(
        "What is Random Forest?"
    )

    assert result["success"] is False
    assert result["answer"] == expected_message
    assert result["sources"] == []


# =========================================
# RAG STATISTICS
# =========================================

def test_get_statistics(rag_service):

    rag_service.collection.count.return_value = 3

    rag_service.collection.get.return_value = {
        "metadatas": [
            {"source": "machine_learning.pdf"},
            {"source": "machine_learning.pdf"},
            {"source": "mlops.pdf"}
        ]
    }

    stats = rag_service.get_statistics()

    assert stats["documents"] == 2
    assert stats["chunks"] == 3
    assert stats["top_k"] == 4

    assert stats["embedding_model"] == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    assert stats["generation_model"] == (
        "gemini-3.5-flash-lite"
    )