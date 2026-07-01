"""Command-line interface: ingest / ask / stats / reset."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from .config import settings
from .fetch import fetch_articles
from .index import add_documents, index_exists, load_index
from .rag import ask


def _read_url_file(path: str) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def cmd_ingest(args: argparse.Namespace) -> int:
    urls = list(args.urls)
    if args.file:
        urls.extend(_read_url_file(args.file))
    if not urls:
        print("No URLs provided. Pass URLs or --file <path>.", file=sys.stderr)
        return 1

    print(f"Fetching {len(urls)} URL(s)...")
    docs, failed = fetch_articles(urls)
    for doc in docs:
        print(f"  ✓ {doc.metadata['title']}  ({len(doc.page_content)} chars)")
    for url in failed:
        print(f"  ✗ failed: {url}", file=sys.stderr)

    if not docs:
        print("Nothing to index.", file=sys.stderr)
        return 1

    n_chunks = add_documents(docs)
    print(f"Indexed {len(docs)} article(s) -> {n_chunks} chunks at {settings.store_dir}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    question = " ".join(args.question).strip()
    if not question:
        print("Provide a question.", file=sys.stderr)
        return 1

    try:
        answer = ask(question, top_k=args.k)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"\n{answer.text}\n")
    if answer.citations:
        print("Sources:")
        for c in answer.citations:
            print(f"  [{c.n}] {c.title}\n      {c.url}")
    return 0


def cmd_stats(_: argparse.Namespace) -> int:
    if not index_exists():
        print("No index yet. Run `news-rag ingest <url>` first.")
        return 0
    store = load_index()
    n = store.index.ntotal if store else 0
    sources = {
        d.metadata.get("source")
        for d in store.docstore._dict.values()  # type: ignore[attr-defined]
    }
    print(f"Index: {settings.store_dir}")
    print(f"  chunks: {n}")
    print(f"  unique sources: {len(sources)}")
    return 0


def cmd_reset(_: argparse.Namespace) -> int:
    if settings.store_dir.exists():
        shutil.rmtree(settings.store_dir)
        print(f"Removed {settings.store_dir}")
    else:
        print("Nothing to remove.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="news-rag",
        description="Local multi-document news RAG with citations.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Fetch and index article URLs")
    p_ingest.add_argument("urls", nargs="*", help="One or more article URLs")
    p_ingest.add_argument("--file", help="File with one URL per line")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question across indexed articles")
    p_ask.add_argument("question", nargs="+", help="Your question")
    p_ask.add_argument("-k", type=int, default=None, help="Chunks to retrieve")
    p_ask.set_defaults(func=cmd_ask)

    p_stats = sub.add_parser("stats", help="Show index statistics")
    p_stats.set_defaults(func=cmd_stats)

    p_reset = sub.add_parser("reset", help="Delete the index")
    p_reset.set_defaults(func=cmd_reset)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
