"""Interactive & command-line client for testing the RAG pipeline directly.

Usage:
    python -m scripts.cli ingest data/sample_knowledge_base.md
    python -m scripts.cli search "How does chunk overlap work?"
    python -m scripts.cli ask "What is the remote work policy?"
    python -m scripts.cli chat
    python -m scripts.cli stats
    python -m scripts.cli reset
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.container import ServiceContainer


async def cmd_ingest(container: ServiceContainer, target: str) -> None:
    path = Path(target)
    if not path.exists():
        print(f"Error: path not found: {path}", file=sys.stderr)
        sys.exit(1)

    files = (
        sorted(
            p
            for p in path.rglob("*")
            if p.is_file() and p.suffix.lower() in {".txt", ".md", ".markdown", ".pdf"}
        )
        if path.is_dir()
        else [path]
    )

    if not files:
        print(f"No supported files (.txt, .md, .pdf) found in {path}")
        return

    for file_path in files:
        content = file_path.read_bytes()
        result = await container.ingestion.ingest_file(
            filename=file_path.name,
            content=content,
            metadata={"path": str(file_path)},
        )
        print(
            f"[INGESTED] {file_path.name} -> document_id={result.document_id} "
            f"({result.chunks_created} chunks stored in '{result.collection_name}')"
        )


async def cmd_search(
    container: ServiceContainer, query: str, top_k: int | None, threshold: float | None
) -> None:
    results = await container.retrieval.retrieve(
        query=query,
        top_k=top_k,
        score_threshold=threshold,
    )
    if not results:
        print("No matching chunks found.")
        return

    print(f"\nTop {len(results)} semantic matches for: {query!r}\n")
    for idx, chunk in enumerate(results, start=1):
        print(
            f"--- [{idx}] score={chunk.score:.4f} | source={chunk.source} "
            f"(chunk {chunk.chunk_index + 1}/{chunk.total_chunks}) ---"
        )
        print(chunk.text)
        print()


async def cmd_ask(
    container: ServiceContainer,
    question: str,
    top_k: int | None,
    threshold: float | None,
    stream: bool,
) -> None:
    if stream:
        sources, token_stream = await container.rag.ask_stream(
            question=question,
            top_k=top_k,
            score_threshold=threshold,
        )
        print("\nAnswer:\n", end="", flush=True)
        async for token in token_stream:
            print(token, end="", flush=True)
        print("\n")
        _print_sources(sources)
    else:
        result = await container.rag.ask(
            question=question,
            top_k=top_k,
            score_threshold=threshold,
        )
        print(f"\nAnswer ({result.model}):\n{result.answer}\n")
        _print_sources(result.sources)


def _print_sources(sources) -> None:
    if not sources:
        print("Sources: (none retrieved)")
        return
    print("Sources:")
    for idx, src in enumerate(sources, start=1):
        preview = src.text.replace("\n", " ")[:120]
        print(
            f"  [Source {idx}] {src.source} (chunk {src.chunk_index + 1}/{src.total_chunks}, "
            f"score={src.score:.3f}): {preview}..."
        )


async def cmd_chat(container: ServiceContainer, top_k: int | None, threshold: float | None) -> None:
    print("Interactive RAG Chat (type 'exit' or 'quit' to stop)\n")
    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        await cmd_ask(container, question, top_k=top_k, threshold=threshold, stream=True)
        print()


async def main() -> None:
    parser = argparse.ArgumentParser(description="RAG From Scratch CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest a file or directory (.txt, .md, .pdf)")
    p_ingest.add_argument("path", help="File or directory path")

    p_search = sub.add_parser("search", help="Run pure semantic search in Qdrant")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--top-k", type=int, default=None)
    p_search.add_argument("--threshold", type=float, default=None)

    p_ask = sub.add_parser("ask", help="Ask a question using full RAG (Qdrant + Ollama)")
    p_ask.add_argument("question", help="User question")
    p_ask.add_argument("--top-k", type=int, default=None)
    p_ask.add_argument("--threshold", type=float, default=None)
    p_ask.add_argument("--no-stream", action="store_true", help="Disable token streaming")

    p_chat = sub.add_parser("chat", help="Interactive terminal chat with your knowledge base")
    p_chat.add_argument("--top-k", type=int, default=None)
    p_chat.add_argument("--threshold", type=float, default=None)

    sub.add_parser("stats", help="Show Qdrant collection statistics")
    sub.add_parser("reset", help="Clear and recreate the Qdrant collection")

    args = parser.parse_args()
    settings = get_settings()
    container = ServiceContainer.from_settings(settings)

    try:
        if args.command == "ingest":
            await cmd_ingest(container, args.path)
        elif args.command == "search":
            await cmd_search(container, args.query, args.top_k, args.threshold)
        elif args.command == "ask":
            await cmd_ask(container, args.question, args.top_k, args.threshold, not args.no_stream)
        elif args.command == "chat":
            await cmd_chat(container, args.top_k, args.threshold)
        elif args.command == "stats":
            print(await container.vector_store.get_collection_stats())
        elif args.command == "reset":
            await container.vector_store.reset_collection()
            print(f"Reset collection '{settings.qdrant_collection_name}'.")
    finally:
        await container.close()


if __name__ == "__main__":
    asyncio.run(main())
