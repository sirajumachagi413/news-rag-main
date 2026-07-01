"""Fetch web pages and extract clean article text as LangChain Documents."""

from __future__ import annotations

import httpx
import trafilatura
from langchain_core.documents import Document

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}


def _download(url: str) -> str | None:
    """Return raw HTML for a URL, or None on failure."""
    try:
        resp = httpx.get(url, headers=_HEADERS, timeout=30.0, follow_redirects=True)
        resp.raise_for_status()
        return resp.text
    except httpx.HTTPError:
        return None


def fetch_article(url: str) -> Document | None:
    """Fetch a URL and return a Document with clean text + {source, title} metadata.

    Returns None if the page can't be fetched or no article text is found.
    """
    html = _download(url)
    if html is None:
        return None

    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=False,
        favor_precision=True,
    )
    if not text or not text.strip():
        return None

    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else url).strip()

    return Document(page_content=text.strip(), metadata={"source": url, "title": title})


def fetch_articles(urls: list[str]) -> tuple[list[Document], list[str]]:
    """Fetch many URLs. Returns (documents, failed_urls)."""
    docs: list[Document] = []
    failed: list[str] = []
    for url in urls:
        doc = fetch_article(url)
        if doc is None:
            failed.append(url)
        else:
            docs.append(doc)
    return docs, failed
