"""Build (or rebuild) the vector index from data/papers.

Usage:
    python -m scripts.ingest
"""
from dotenv import load_dotenv

load_dotenv()

from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import chunk_documents
from src.retrieval.vector_store import VectorStore


def main():
    print("Loading PDFs from data/papers ...")
    docs = load_pdfs()
    print(f"Loaded {len(docs)} pages.")

    chunks = chunk_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    store = VectorStore()
    store.add_documents(chunks)
    print("Ingestion complete. Index persisted to data/chroma_db/.")


if __name__ == "__main__":
    main()
