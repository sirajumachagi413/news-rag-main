"""Retrieval + grounded answer generation with citations (Ollama)."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from .config import settings
from .index import load_index

_SYSTEM = (
    "You are a precise research assistant. Answer the user's question using ONLY "
    "the numbered sources provided. Cite every claim with bracketed numbers like "
    "[1] or [2][3] that refer to those sources. If the sources do not contain the "
    "answer, say you don't know. Be concise and do not invent information."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        ("human", "Sources:\n{context}\n\nQuestion: {question}\n\nAnswer with citations:"),
    ]
)


@dataclass
class Citation:
    n: int
    title: str
    url: str


@dataclass
class Answer:
    text: str
    citations: list[Citation]


def _llm() -> ChatOllama:
    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.0,
    )


def _build_context(chunks: list[Document]) -> tuple[str, list[Citation]]:
    """Number sources by unique URL and render a context block the LLM can cite."""
    order: dict[str, int] = {}
    citations: list[Citation] = []
    blocks: list[str] = []

    for chunk in chunks:
        url = chunk.metadata.get("source", "unknown")
        if url not in order:
            order[url] = len(order) + 1
            citations.append(
                Citation(
                    n=order[url],
                    title=chunk.metadata.get("title", url),
                    url=url,
                )
            )
        n = order[url]
        blocks.append(f"[{n}] {chunk.metadata.get('title', url)}\n{chunk.page_content}")

    return "\n\n".join(blocks), citations


def ask(question: str, top_k: int | None = None) -> Answer:
    """Retrieve relevant chunks and generate a cited answer. Raises if no index."""
    store = load_index()
    if store is None:
        raise RuntimeError("No index found. Ingest some articles first.")

    k = top_k or settings.top_k
    chunks = store.similarity_search(question, k=k)
    if not chunks:
        return Answer(text="I don't know — no relevant sources were found.", citations=[])

    context, citations = _build_context(chunks)
    chain = _PROMPT | _llm()
    response = chain.invoke({"context": context, "question": question})

    return Answer(text=response.content.strip(), citations=citations)
