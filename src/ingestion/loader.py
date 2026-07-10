"""Load raw PDFs into LangChain Document objects, one per page."""
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdfs(data_dir: str = "data/papers") -> List[Document]:
    """Load every PDF in `data_dir` into a list of per-page Documents.

    Each Document's metadata["source"] is set to the filename, which is
    what the agent later cites back to the user.
    """
    docs: List[Document] = []
    pdf_paths = sorted(Path(data_dir).glob("*.pdf"))

    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDFs found in '{data_dir}'. Drop a few papers there first "
            "(see data/papers/README.md)."
        )

    for path in pdf_paths:
        loader = PyPDFLoader(str(path))
        pages = loader.load()
        for page in pages:
            page.metadata["source"] = path.name
        docs.extend(pages)

    return docs
