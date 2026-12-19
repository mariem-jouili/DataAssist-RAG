import pytest

from unittest.mock import MagicMock
from pypdf import PdfWriter

from src.config import DATA_DIR
from views.knowledge_base import get_document_information


# =========================================
# FIXTURE
# =========================================

@pytest.fixture
def rag_service():

    service = MagicMock()

    service.collection.get.return_value = {
        "metadatas": [
            {"source": "data_preprocessing.pdf"}
        ] * 65 + [
            {"source": "deep_learning.pdf"}
        ] * 6 + [
            {"source": "deep_learning_autograd.pdf"}
        ] * 16 + [
            {"source": "deep_learning_neural_network.pdf"}
        ] * 14 + [
            {"source": "deep_learning_optimization.pdf"}
        ] * 16 + [
            {"source": "generative_ai.pdf"}
        ] * 78 + [
            {"source": "machine_learning.pdf"}
        ] * 86 + [
            {"source": "mlops.pdf"}
        ] * 25 + [
            {"source": "model_evaluation.pdf"}
        ] * 154
    }

    return service


@pytest.fixture
def document_df(rag_service):

    return get_document_information(rag_service)


# =========================================
# PDF FILES
# =========================================

def test_pdf_files_exist():

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    assert len(pdf_files) == 9


def test_pdf_files_not_empty():

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    assert pdf_files

    for pdf_file in pdf_files:
        assert pdf_file.stat().st_size > 0


# =========================================
# DOCUMENT INFORMATION
# =========================================

def test_dataframe_not_empty(document_df):

    assert not document_df.empty


def test_dataframe_columns(document_df):

    expected_columns = [
        "Document",
        "Pages",
        "Chunks",
        "Size (KB)",
        "Status"
    ]

    assert document_df.columns.tolist() == expected_columns


def test_total_documents(document_df):

    assert len(document_df) == 9


def test_total_pages(document_df):

    assert document_df["Pages"].sum() == 178


def test_total_chunks(document_df):

    assert document_df["Chunks"].sum() == 460


# =========================================
# DOCUMENT VALIDATION
# =========================================

def test_positive_page_counts(document_df):

    assert (document_df["Pages"] > 0).all()


def test_positive_chunk_counts(document_df):

    assert (document_df["Chunks"] > 0).all()


def test_positive_file_sizes(document_df):

    assert (document_df["Size (KB)"] > 0).all()


def test_unique_document_names(document_df):

    assert document_df["Document"].is_unique


def test_all_documents_indexed(document_df):

    assert (document_df["Status"] == "Indexed").all()


# =========================================
# SPECIFIC DOCUMENT
# =========================================

def test_mlops_document(document_df):

    document = document_df[
        document_df["Document"] == "mlops.pdf"
    ]

    assert len(document) == 1

    assert document.iloc[0]["Pages"] == 11
    assert document.iloc[0]["Chunks"] == 25
    assert document.iloc[0]["Status"] == "Indexed"


# =========================================
# EMPTY KNOWLEDGE BASE
# =========================================

def test_empty_knowledge_base(
    rag_service,
    tmp_path,
    monkeypatch
):

    monkeypatch.setattr(
        "views.knowledge_base.DATA_DIR",
        tmp_path
    )

    rag_service.collection.get.return_value = {
        "metadatas": []
    }

    df = get_document_information(rag_service)

    assert df.empty


# =========================================
# NON-INDEXED DOCUMENT
# =========================================

def test_non_indexed_document(
    rag_service,
    tmp_path,
    monkeypatch
):

    pdf_path = tmp_path / "new_document.pdf"

    writer = PdfWriter()

    writer.add_blank_page(
        width=595,
        height=842
    )

    with pdf_path.open("wb") as file:
        writer.write(file)

    monkeypatch.setattr(
        "views.knowledge_base.DATA_DIR",
        tmp_path
    )

    rag_service.collection.get.return_value = {
        "metadatas": []
    }

    df = get_document_information(rag_service)

    assert len(df) == 1

    assert df.iloc[0]["Document"] == "new_document.pdf"
    assert df.iloc[0]["Pages"] == 1
    assert df.iloc[0]["Chunks"] == 0
    assert df.iloc[0]["Status"] == "Not indexed"