"""Split loaded documents into overlapping chunks sized for embedding."""
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    docs: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    """Split documents into chunks.

    chunk_size/overlap are in characters, not tokens - 800/120 is a
    reasonable default for prose-heavy PDFs. Tune these and note in the
    interview that chunk size is a real precision/recall tradeoff: smaller
    chunks -> more precise retrieval but less context per chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)
