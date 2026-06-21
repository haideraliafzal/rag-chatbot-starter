# rag-chatbot-starter

> A retrieval-augmented generation (RAG) assistant that answers questions from **your own documents** — with source citations and a safe "I don't know" fallback. Runs fully locally with a free, on-disk vector store; no paid vector database required.

Point it at a folder of `.md`/`.txt` files, run one ingest command, and ask questions over your content from a CLI or a REST API. Built to be the honest kind of RAG: it cites where each answer came from and refuses to make things up when the documents don't cover the question.

## What it does

1. **Ingest** — loads documents from `data/`, splits them into overlapping chunks, embeds them with OpenAI, and stores the vectors in a local **Chroma** database on disk.
2. **Retrieve** — for each question, finds the top-k most similar chunks.
3. **Answer** — passes only those chunks to the LLM as grounding context, returns the answer **plus the source files** it used. If nothing relevant is found (distance over a threshold), it returns a clear "I don't know" instead of hallucinating.

Three sample documents are included in `data/` so it works out of the box.

## Architecture / flow

```mermaid
flowchart LR
    subgraph Ingestion ["python ingest.py (run once)"]
        D[data/*.md, *.txt] --> C[chunk] --> E[embed] --> V[(Chroma<br/>vector store)]
    end
    subgraph Query ["ask.py / app.py"]
        Q[question] --> R[retrieve top-k] --> V
        V --> CTX[relevant chunks]
        CTX --> L[LLM answers<br/>from context only]
        L --> A[answer + citations]
    end
```

- **Grounding** — the prompt instructs the model to answer *only* from retrieved context.
- **Citations** — every answer lists the source file names it drew from.
- **Fallback** — a similarity-distance threshold (`MAX_DISTANCE`) triggers a safe "I don't know" when the question is out of scope.

## Project structure

| File | Purpose |
|------|---------|
| `ingest.py` | Load → chunk → embed → store documents in Chroma |
| `rag.py` | Core retrieval + answer logic (shared config, citations, fallback) |
| `ask.py` | Command-line Q&A (interactive or single-shot) |
| `app.py` | FastAPI service exposing `POST /chat` and `GET /health` |
| `data/` | Sample documents (handbook, product FAQ, support runbook) |

## Setup & run

Requires **Python 3.9+** and an OpenAI API key.

```bash
# 1. Clone and enter
git clone https://github.com/haideraliafzal/rag-chatbot-starter.git
cd rag-chatbot-starter

# 2. Create a virtual environment and install
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Add your API key
cp .env.example .env
# open .env and set OPENAI_API_KEY=sk-...

# 4. Build the vector store from the sample docs
python ingest.py

# 5a. Ask from the CLI
python ask.py "What are the pricing plans?"
python ask.py                      # interactive loop

# 5b. ...or run the API
uvicorn app:app --reload
```

### Querying the API

```bash
curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"question": "How much vacation do employees get?"}'
```

```json
{
  "answer": "Full-time employees accrue 20 days of paid vacation per year, plus local public holidays, with up to 5 unused days rolling over.",
  "sources": ["company_handbook.md"]
}
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### Using your own documents

Drop your own `.md` or `.txt` files into `data/` (remove the samples if you like) and re-run `python ingest.py`. Each answer will cite the file it came from.

## Tech stack

- **Python 3.9+**
- **[LangChain](https://python.langchain.com/)** — splitting, embeddings, LLM glue
- **[Chroma](https://www.trychroma.com/)** — local, persistent vector store (no paid DB)
- **OpenAI** — `text-embedding-3-small` embeddings + `gpt-4o-mini` chat
- **[FastAPI](https://fastapi.tiangolo.com/)** + **Uvicorn** — REST API
- **python-dotenv** — configuration

---

Built by Haider Ali Afzal — https://www.haideraliafzal.com
