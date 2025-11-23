from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    DirectoryLoader, TextLoader, PyPDFLoader, BSHTMLLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_documents(data_dir: str) -> List:
    p = Path(data_dir)
    if not p.exists():
        raise FileNotFoundError(f"DATA_DIR not found: {data_dir}")

    loaders = [
        DirectoryLoader(str(p), glob="**/*.txt", loader_cls=TextLoader, show_progress=True),
        DirectoryLoader(str(p), glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True),
        DirectoryLoader(str(p), glob="**/*.htm*", loader_cls=BSHTMLLoader, show_progress=True),
    ]

    docs = []
    for loader in loaders:
        docs.extend(loader.load())
    return docs


def chunk_documents(docs: List, chunk_size: int, chunk_overlap: int) -> List:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # add a simple chunk_index for traceability
    for i, c in enumerate(chunks):
        c.metadata["chunk_index"] = i

    return chunks
