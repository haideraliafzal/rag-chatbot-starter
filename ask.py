"""
ask.py
------
Command-line interface for the RAG assistant.

Usage:
    python ask.py                  # interactive Q&A loop
    python ask.py "your question"  # single-shot question, then exit

Run `python ingest.py` first to build the vector store.
"""

from __future__ import annotations

import os
import sys

from rag import PERSIST_DIR, answer_question


def _preflight() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit(
            "ERROR: OPENAI_API_KEY is not set. Copy .env.example to .env and "
            "add your key."
        )
    if not os.path.isdir(PERSIST_DIR):
        sys.exit(
            f"ERROR: no vector store found at '{PERSIST_DIR}/'. "
            "Run `python ingest.py` first."
        )


def _print_answer(question: str) -> None:
    result = answer_question(question)
    print(f"\nAnswer: {result['answer']}")
    if result["sources"]:
        print("\nSources:")
        for src in result["sources"]:
            print(f"  - {src}")
    print()


def main() -> None:
    _preflight()

    # Single-shot mode.
    if len(sys.argv) > 1:
        _print_answer(" ".join(sys.argv[1:]))
        return

    print("RAG assistant ready. Ask a question ('exit' or 'quit' to stop).\n")
    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue
        _print_answer(question)


if __name__ == "__main__":
    main()
