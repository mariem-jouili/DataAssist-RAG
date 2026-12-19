# 🧠 DataAssist AI

**An intelligent technical knowledge assistant powered by Retrieval-Augmented Generation (RAG).**

![Python](https://img.shields.io/badge/Python-3.12-blue)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![ChromaDB](https://img.shields.io/badge/Vector_DB-ChromaDB-orange)
![Gemini](https://img.shields.io/badge/LLM-Gemini-blue)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![Tests](https://img.shields.io/badge/Tests-75_passed-brightgreen)

## 1. Project Overview

DataAssist AI is a technical knowledge assistant based on a Naive RAG architecture.

It allows users to ask technical questions and receive context-grounded answers based on official technical documentation, with source references and page numbers.

The knowledge base covers:

- Data Science
- Machine Learning
- Deep Learning
- MLOps
- Generative AI

## 2. Key Features

- PDF document extraction and processing.
- Recursive text chunking.
- Semantic search using sentence embeddings.
- Persistent vector storage with ChromaDB.
- Context-grounded answer generation using Google Gemini.
- Source and page references.
- Interactive Streamlit interface.
- Knowledge base exploration.
- Retrieval and generation evaluation dashboard.
- Error handling and input validation.
- 75 automated tests using Pytest.

## 3. Technical Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| RAG framework | LangChain |
| PDF processing | PyPDF |
| Text splitting | RecursiveCharacterTextSplitter |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Vector index | HNSW |
| Similarity metric | Cosine similarity |
| Large Language Model | Gemini 3.5 Flash-Lite |
| User interface | Streamlit |
| Data visualization | Plotly |
| Data processing | Pandas |
| Automated testing | Pytest |
| Version control | Git and GitHub |

## 4. RAG Architecture

The application follows a Naive Retrieval-Augmented Generation architecture composed of two main pipelines.

### 4.1. Indexing Pipeline

PDF Documents → Text Extraction → Chunking → Embedding Generation → ChromaDB

### 4.2. Question-Answering Pipeline

User Question → Question Embedding → Similarity Search → Top-4 Chunks → Prompt Construction → Gemini → Answer with Sources

## 5. Knowledge Base

The knowledge base is built from technical documentation covering several areas of artificial intelligence and data science.

| Document | Pages | Chunks |
|---|---:|---:|
| data_preprocessing.pdf | 24 | 65 |
| deep_learning.pdf | 3 | 6 |
| deep_learning_autograd.pdf | 8 | 16 |
| deep_learning_neural_network.pdf | 8 | 14 |
| deep_learning_optimization.pdf | 8 | 16 |
| generative_ai.pdf | 26 | 78 |
| machine_learning.pdf | 31 | 86 |
| mlops.pdf | 11 | 25 |
| model_evaluation.pdf | 59 | 154 |
| **Total** | **178** | **460** |

## 6. RAG Configuration

| Parameter | Value |
|---|---|
| Chunk size | 800 characters |
| Chunk overlap | 100 characters |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Embedding dimension | 384 |
| Indexed vectors | 460 |
| Vector store | ChromaDB |
| Collection | dataassist_knowledge |
| Index type | HNSW |
| Distance metric | Cosine |
| Retrieval strategy | Similarity search |
| Top-K | 4 |
| Generation model | gemini-3.5-flash-lite |

## 7. Application Interface

The Streamlit application provides three main sections.

### AI Assistant

An interactive chat interface that allows users to ask technical questions and explore retrieved sources.

### Knowledge Base

A document management interface displaying PDF information, page counts, chunk distribution, indexing status and document downloads.

### Evaluation

An interactive dashboard presenting retrieval metrics, generation metrics, relevance distribution and detailed evaluation results.

## 8. Evaluation Results

The evaluation was conducted manually using two technical questions.

### 8.1. Retrieval Evaluation

| Metric | Result |
|---|---:|
| Precision@4 | 75% |
| Hit Rate@4 | 100% |
| MRR@4 | 1.00 |
| Average Similarity | 0.6523 |
| Retrieved chunks | 8 |
| Relevant chunks | 6 |
| Non-relevant chunks | 2 |

### 8.2. Generation Evaluation

| Metric | Score |
|---|---:|
| Answer relevance | 100% |
| Faithfulness | 75% |
| Answer correctness | 75% |
| Citation accuracy | 75% |
| Answer completeness | 75% |
| **Overall generation score** | **80%** |

These results provide an initial assessment of the RAG pipeline and should not be interpreted as statistically representative performance.

## 9. Automated Testing

The project includes automated tests covering configuration, RAG business logic, document processing and evaluation data.

| Test module | Passed tests |
|---|---:|
| test_config.py | 13 |
| test_rag_service.py | 19 |
| test_knowledge_base.py | 15 |
| test_evaluation.py | 28 |
| **Total** | **75** |

Test execution results:

- Passed: 75
- Failed: 0
- Success rate: 100%
- Execution time: 6.40 seconds

Mocks are used to simulate external services during unit testing, avoiding unnecessary API calls.

## 10. Installation

### Prerequisites

- Python 3.12
- Git
- Google Gemini API key

### Create a virtual environment

```powershell
py -3.12 -m venv .venv
```

### Activate the virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Configure environment variables

```powershell
Copy-Item .env.example .env
```

Add your Google Gemini API key to the `.env` file:

```env
GOOGLE_API_KEY=your_api_key_here
```

### Build the vector database

Ensure that the required PDF documents are available in the `data/` directory.

Open the notebook:

```text
notebooks/naive_rag.ipynb
```

Execute the document extraction, chunking, embedding and ChromaDB indexing cells to reconstruct the local vector database.

The generated ChromaDB directory is excluded from version control.

### Launch the application

```powershell
python -m streamlit run app.py
```

Open the application at:

```text
http://localhost:8501
```

### Run automated tests

After preparing the documents, vector database and evaluation CSV files, execute:

```powershell
python -m pytest tests/ -v
```

## 11. Project Structure

```text
DataAssist-RAG/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── style.css
├── chroma_db/
├── data/
│   └── evaluation/
├── docs/
├── notebooks/
│   └── naive_rag.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── rag_service.py
│   └── ui_components.py
├── views/
│   ├── __init__.py
│   ├── assistant.py
│   ├── knowledge_base.py
│   └── evaluation.py
├── tests/
│   ├── __init__.py
│   ├── test_config.py
│   ├── test_rag_service.py
│   ├── test_knowledge_base.py
│   └── test_evaluation.py
├── .env.example
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

## 12. Security and Error Handling

- Environment variables for API credentials.
- Sensitive files excluded from Git.
- User input validation.
- Empty retrieval and context handling.
- API authentication error handling.
- API quota and rate limit handling.
- External service error handling.

## 13. Current Limitations

- Evaluation based on only two questions.
- Manual generation evaluation.
- Fixed chunk size and retrieval Top-K.
- No similarity threshold.
- No reranking mechanism.
- No conversational memory in the RAG pipeline.
- Dependence on an external generation API.

## 14. Future Improvements

- Larger evaluation dataset.
- Automated RAG evaluation.
- Hybrid search combining semantic and keyword retrieval.
- Cross-encoder reranking.
- Dynamic retrieval strategies.
- Conversational memory.
- Docker containerization.
- CI/CD pipeline integration.

## 15. Author

**Mariem Jouili**

Data Science Engineering Student

Academic project focused on Retrieval-Augmented Generation, Large Language Models and intelligent technical assistants.