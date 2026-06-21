"""
app.py
------
Minimal FastAPI service exposing the RAG assistant over HTTP.

Run it:
    uvicorn app:app --reload

Then POST to /chat:
    curl -X POST http://127.0.0.1:8000/chat \
         -H "Content-Type: application/json" \
         -d '{"question": "What are the pricing plans?"}'

Interactive docs are auto-generated at http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import PERSIST_DIR, answer_question

app = FastAPI(
    title="RAG Chatbot API",
    description="Answers questions from your own documents, with citations.",
    version="1.0.0",
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/health")
def health() -> dict:
    """Simple liveness/readiness check."""
    return {"status": "ok", "vector_store_present": os.path.isdir(PERSIST_DIR)}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Answer a question using retrieval-augmented generation."""
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not set.")
    if not os.path.isdir(PERSIST_DIR):
        raise HTTPException(
            status_code=503,
            detail="Vector store not found. Run `python ingest.py` first.",
        )

    result = answer_question(request.question)
    return ChatResponse(**result)
