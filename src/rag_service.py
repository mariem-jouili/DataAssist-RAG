import logging
import chromadb

from google.genai.errors import APIError
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.config import (
    GOOGLE_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_DIR,
    COLLECTION_NAME,
    TOP_K,
    GEMINI_MODEL,
    TEMPERATURE
)

logger = logging.getLogger(__name__)
class RAGService:

    def __init__(self):
        # Validate configuration
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is missing.")

        if not CHROMA_DIR.exists():
            raise FileNotFoundError("ChromaDB directory not found.")

        # Load embedding model
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        # Connect to ChromaDB
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )

        # Load existing collection
        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

        if self.collection.count() == 0:
            raise ValueError("The vector database is empty.")

        # Initialize vector store
        self.vector_store = Chroma(
            client=self.client,
            collection_name=COLLECTION_NAME,
            embedding_function=self.embedding_model
        )

        # Initialize retriever
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": TOP_K}
        )

        # Initialize Gemini
        self.llm = ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY
        )

        # Initialize prompt
        self.prompt = self.create_prompt()

        # Initialize generation chain
        self.generation_chain = (
            self.prompt
            | self.llm
            | StrOutputParser()
        )


    def create_prompt(self):

        return ChatPromptTemplate.from_messages([
                (
                    "system",
                    """You are DataAssist AI, a technical assistant specialized
    in Data Science, Machine Learning, Deep Learning,
    MLOps and Generative AI.

    Follow these instructions:
    - Answer using only the provided context.
    - Ignore irrelevant information.
    - Do not invent information.
    - If the context is insufficient, say so.
    - Cite the source and page for your answer.
    - Answer in the same language as the question.
    """
                ),
                (
                    "human",
                    """Context:
    {context}

    Question:
    {question}
    """
                )
            ])


    def format_docs(self, docs):
        return "\n\n".join(
            f"Source: {doc.metadata.get('source', 'Unknown')}\n"
            f"Page: {doc.metadata.get('page', 'Unknown')}\n"
            f"Content: {doc.page_content}"
            for doc in docs
        )
    def extract_sources(self, docs):

        sources = []

        for rank, doc in enumerate(docs, start=1):

            sources.append({
                "rank": rank,
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "content": doc.page_content
            })

        return sources
    def create_response(
        self,
        answer,
        sources=None,
        success=True
    ):

        return {
            "success": success,
            "answer": answer,
            "sources": sources if sources is not None else []
        }
    def handle_error(self, exception):

        error = exception

        while error is not None:

            if isinstance(error, APIError):

                if error.code == 400:
                    return "Invalid API request."

                if error.code in (401, 403):
                    return "API authentication or access error."

                if error.code == 404:
                    return "The Gemini model is unavailable."

                if error.code == 429:
                    return "API quota or rate limit reached."

                if error.code in (500, 502, 503, 504):
                    return "Gemini service is temporarily unavailable."

            error = error.__cause__

        logger.error(
            "RAG error: %s",
            type(exception).__name__
        )

        return "An error occurred. Please try again later."
    def safe_rag_answer(self, question):

        # 1. Question validation
        if not isinstance(question, str) or not question.strip():

            return self.create_response(
                answer="Please enter a valid question.",
                success=False
            )

        question = question.strip()

        try:

            # 2. Retrieval
            docs = self.retriever.invoke(question)

            if not docs:

                return self.create_response(
                    answer="No documents were found.",
                    success=False
                )

            # 3. Context validation
            docs = [
                doc for doc in docs
                if doc.page_content.strip()
            ]

            if not docs:

                return self.create_response(
                    answer="The retrieved context is empty.",
                    success=False
                )

            # 4. Context construction
            context = self.format_docs(docs)

            # 5. Generation
            answer = self.generation_chain.invoke({
                "context": context,
                "question": question
            })

            # 6. Answer validation
            if not answer.strip():

                return self.create_response(
                    answer="No answer could be generated.",
                    success=False
                )

            # 7. Extract retrieved sources
            sources = self.extract_sources(docs)

            # 8. Return structured response
            return self.create_response(
                answer=answer,
                sources=sources,
                success=True
            )

        except Exception as e:

            return self.create_response(
                answer=self.handle_error(e),
                success=False
            )

    def get_statistics(self):

        metadata = self.collection.get(
            include=["metadatas"]
        )["metadatas"]

        sources = {
            item["source"]
            for item in metadata
            if item and "source" in item
        }

        return {
            "documents": len(sources),
            "chunks": self.collection.count(),
            "top_k": TOP_K,
            "embedding_model": EMBEDDING_MODEL,
            "generation_model": GEMINI_MODEL
        }
