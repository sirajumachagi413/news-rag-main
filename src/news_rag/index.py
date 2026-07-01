"""FAISS vector index: build, persist, load, and add documents."""

from __future__ import annotations

from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

_INDEX_NAME = "news"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Local HuggingFace sentence-transformers embeddings (cached, loaded once)."""
    return HuggingFaceEmbeddings(
        model_name=settings.embed_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def _split(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(docs)


def index_exists() -> bool:
    return (settings.store_dir / f"{_INDEX_NAME}.faiss").exists()


def load_index() -> FAISS | None:
    """Load the persisted FAISS index, or None if it doesn't exist yet."""
    if not index_exists():
        return None
    return FAISS.load_local(
        str(settings.store_dir),
        get_embeddings(),
        index_name=_INDEX_NAME,
        allow_dangerous_deserialization=True,
    )


def add_documents(docs: list[Document]) -> int:
    """Split, embed, and add documents to the index (creating it if needed).

    Returns the number of chunks added.
    """
    chunks = _split(docs)
    if not chunks:
        return 0

    store = load_index()
    if store is None:
        store = FAISS.from_documents(chunks, get_embeddings())
    else:
        store.add_documents(chunks)

    settings.store_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(settings.store_dir), index_name=_INDEX_NAME)
    return len(chunks)
