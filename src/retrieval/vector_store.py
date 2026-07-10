"""Thin wrapper around the vector database.

Everything outside this file talks to `VectorStore`, never to Chroma
directly. That boundary is what makes it easy to swap in Pinecone/Qdrant/
Weaviate later (e.g. if this ever needs to run as a shared microservice)
without touching the agent or ingestion code.
"""
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.retrieval.embeddings import get_embeddings_model

PERSIST_DIR = "data/chroma_db"
COLLECTION_NAME = "research_agent"


class VectorStore:
    def __init__(self, persist_directory: str = PERSIST_DIR):
        self._embeddings = get_embeddings_model()
        self._store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self._embeddings,
            persist_directory=persist_directory,
        )

    def add_documents(self, docs: List[Document]) -> None:
        self._store.add_documents(docs)

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        return self._store.similarity_search(query, k=k)

    def as_retriever(self, k: int = 4):
        return self._store.as_retriever(search_kwargs={"k": k})
