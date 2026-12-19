from src.config import (
    APP_NAME,
    DATA_DIR,
    CHROMA_DIR,
    EVALUATION_DIR,
    ASSETS_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    COLLECTION_NAME,
    TOP_K,
    GEMINI_MODEL
)


# Application configuration

def test_application_name():
    assert APP_NAME == "DataAssist AI"


# Project directories

def test_data_directory():
    assert DATA_DIR.is_dir()


def test_chroma_directory():
    assert CHROMA_DIR.is_dir()


def test_evaluation_directory():
    assert EVALUATION_DIR.is_dir()


def test_assets_directory():
    assert ASSETS_DIR.is_dir()


# Chunking configuration

def test_chunk_size():
    assert CHUNK_SIZE == 800


def test_chunk_overlap():
    assert CHUNK_OVERLAP == 100


def test_chunking_configuration():
    assert 0 <= CHUNK_OVERLAP < CHUNK_SIZE


# Embedding configuration

def test_embedding_dimension():
    assert EMBEDDING_DIMENSION == 384


def test_embedding_model():
    assert EMBEDDING_MODEL == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )


# Retrieval configuration

def test_collection_name():
    assert COLLECTION_NAME == "dataassist_knowledge"


def test_top_k():
    assert TOP_K == 4


# Generation configuration

def test_generation_model():
    assert GEMINI_MODEL == "gemini-3.5-flash-lite"