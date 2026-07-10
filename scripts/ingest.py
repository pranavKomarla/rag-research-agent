"""Build (or rebuild) the vector index from data/papers.

Rebuilds from scratch every run: since load_pdfs() reads every PDF
currently in data/papers, running this again after adding a new PDF would
otherwise re-add chunks for PDFs that were already ingested, duplicating
them in the store. Wiping the persisted index first keeps this script
idempotent - it always reflects exactly what's in data/papers right now.

Usage:
    python -m scripts.ingest
"""
import shutil
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src.ingestion.loader import load_pdfs
from src.ingestion.chunker import chunk_documents
from src.retrieval.vector_store import PERSIST_DIR, VectorStore


def main():
    if Path(PERSIST_DIR).exists():
        shutil.rmtree(PERSIST_DIR)
        print(f"Cleared existing index at {PERSIST_DIR}.")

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
