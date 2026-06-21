"""
ingest.py
---------
Build the local vector store from the documents in `data/`.

Steps:
  1. Load every .md / .txt file in the data directory.
  2. Split each document into overlapping chunks.
  3. Embed the chunks with OpenAI.
  4. Store them in a local, persistent Chroma collection (no paid DB needed).

Run this once before querying:
    python ingest.py
Re-running rebuilds the collection from scratch.
"""

from __future__ import annotations

import os
import shutil
import sys

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import (
    COLLECTION_NAME,
    DATA_DIR,
    PERSIST_DIR,
    get_embeddings,
)
from langchain_chroma import Chroma

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
SUPPORTED_EXTENSIONS = (".md", ".txt")


def load_documents(data_dir: str) -> list[Document]:
    """Read all supported files in `data_dir` into LangChain Documents."""
    if not os.path.isdir(data_dir):
        sys.exit(f"ERROR: data directory '{data_dir}' does not exist.")

    documents: list[Document] = []
    for filename in sorted(os.listdir(data_dir)):
        if not filename.lower().endswith(SUPPORTED_EXTENSIONS):
            continue
        path = os.path.join(data_dir, filename)
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
        # Store the file name as metadata so answers can cite their source.
        documents.append(Document(page_content=text, metadata={"source": filename}))

    if not documents:
        sys.exit(f"ERROR: no .md or .txt files found in '{data_dir}'.")
    return documents


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def main() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit(
            "ERROR: OPENAI_API_KEY is not set. Copy .env.example to .env and "
            "add your key (embeddings require an API call)."
        )

    print(f"Loading documents from '{DATA_DIR}/' ...")
    documents = load_documents(DATA_DIR)
    print(f"  loaded {len(documents)} document(s)")

    chunks = chunk_documents(documents)
    print(f"  split into {len(chunks)} chunk(s)")

    # Rebuild from scratch so re-ingesting never creates duplicates.
    if os.path.isdir(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)

    print("Creating embeddings and writing to Chroma ...")
    Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )
    print(f"Done. Vector store saved to '{PERSIST_DIR}/'.")
    print("You can now run:  python ask.py   or   uvicorn app:app --reload")


if __name__ == "__main__":
    main()
