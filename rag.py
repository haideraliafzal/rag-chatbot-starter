"""
rag.py
------
Core retrieval-augmented generation logic, shared by the CLI (`ask.py`) and
the API (`app.py`).

Responsibilities:
  * central configuration (paths, model names, top-k),
  * connecting to the local Chroma vector store,
  * retrieving the most relevant chunks for a question, and
  * answering with the LLM, returning **source citations** and a safe
    "I don't know" fallback when nothing relevant is found.

The vector store is built separately by `ingest.py`.
"""

from __future__ import annotations

import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

# --- Configuration (override via environment variables) ---------------------
DATA_DIR = os.getenv("DATA_DIR", "data")
PERSIST_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION_NAME = "documents"
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TOP_K = int(os.getenv("TOP_K", "4"))

# If the best match is *less* similar than this, we treat the question as
# unanswerable and return the "I don't know" fallback. Chroma returns a
# distance (lower = closer); this threshold is deliberately permissive and
# can be tuned for your data.
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "1.5"))

_FALLBACK = (
    "I don't have enough information in my documents to answer that. "
    "Try rephrasing, or check the source material directly."
)

_ANSWER_PROMPT = """You are a helpful assistant. Answer the user's question \
using ONLY the context below. If the context does not contain the answer, \
say you don't know — do not make anything up.

Context:
{context}

Question: {question}

Answer:"""


class Answer(TypedDict):
    answer: str
    sources: list[str]


def get_embeddings() -> OpenAIEmbeddings:
    """Embedding model used for both ingestion and querying (must match)."""
    return OpenAIEmbeddings(model=EMBED_MODEL)


def get_vectorstore() -> Chroma:
    """Connect to the persisted Chroma collection on disk."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=PERSIST_DIR,
    )


def _format_context(docs: list[Document]) -> str:
    """Render retrieved chunks into a numbered context block for the prompt."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        blocks.append(f"[{i}] (source: {source})\n{doc.page_content}")
    return "\n\n".join(blocks)


def answer_question(question: str) -> Answer:
    """Retrieve relevant chunks and answer, with citations and a fallback.

    Returns a dict with the answer text and a de-duplicated list of source
    file names that were used as context.
    """
    question = (question or "").strip()
    if not question:
        return {"answer": "Please ask a question.", "sources": []}

    store = get_vectorstore()

    # Retrieve top-k chunks with similarity scores so we can apply a threshold.
    results = store.similarity_search_with_score(question, k=TOP_K)

    # Fallback: nothing indexed, or nothing close enough to be relevant.
    if not results or results[0][1] > MAX_DISTANCE:
        return {"answer": _FALLBACK, "sources": []}

    docs = [doc for doc, _score in results]
    context = _format_context(docs)

    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0)
    prompt = _ANSWER_PROMPT.format(context=context, question=question)
    response = llm.invoke(prompt)

    # De-duplicate source file names while preserving retrieval order.
    sources: list[str] = []
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        if src not in sources:
            sources.append(src)

    return {"answer": response.content, "sources": sources}
