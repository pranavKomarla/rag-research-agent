"""Single place that decides which embeddings model is used.

Ingestion and retrieval both import from here, so swapping providers
(e.g. to a local sentence-transformers model to avoid API cost) is a
one-function change rather than a project-wide refactor.
"""
import os

from langchain_openai import OpenAIEmbeddings


def get_embeddings_model() -> OpenAIEmbeddings:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in."
        )
    return OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
