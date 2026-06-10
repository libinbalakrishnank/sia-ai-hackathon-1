# NL → SQL Chatbot — Architecture

**Mermaid diagram**

```mermaid
flowchart TD
  Browser[Browser UI (static/index.html)] -->|POST /chat| API[FastAPI app (`app.py`)]
  API -->|retrieve schema| Vector[Vector Store (`vector_store.py`) - FAISS / TF-IDF]
  Vector -->|context snippets| API
  API -->|prompt + schema| LLM[LLM Layer (`llm.py`)]
  LLM -->|generate SQL| API
  API -->|return SQL| Browser
  DB[SQLite sample.db (`db_setup.py`)] -->|schema extraction| Vector
  subgraph LocalModel
    LlamaPkg[llama-cpp-python (optional)]
    LlamaPkg -->|loads ggml model| GGML[Local model files (C:\Models\...)]
    LLM --> LlamaPkg
  end
  subgraph ModelServer
    Ollama[Ollama / Local HTTP model server]
    LLM -->|HTTP POST| Ollama
  end
  subgraph Alternatives
    RemoteAPI[Remote LLM APIs (OpenAI, HF, Anthropic)]
    DockerServer[Docker/WSL LLM Server (TGI, webui)]
    LLM --> RemoteAPI
    LLM --> DockerServer
  end
  note right of LlamaPkg: Optional — requires native toolchain or WSL/Docker
```

## High-level stages & components

- **Browser UI** (`static/index.html`, `static/main.js`, `static/style.css`)
  - Role: collect natural-language query from user and display generated SQL.
  - Calls: `POST /chat` on the FastAPI server.

- **API / Orchestrator** (`app.py`)
  - Receives `/chat` requests.
  - Steps: retrieve relevant schema snippets from vector store → build prompt → call `llm.py` to generate SQL → return the SQL JSON to UI.
  - Also serves the static UI at `/`.

- **Vector Store / Retriever** (`vector_store.py`)
  - Primary: `sentence-transformers` to compute embeddings + FAISS (`faiss-cpu`) for efficient nearest-neighbor retrieval.
  - Fallback: TF-IDF (`sklearn`) when HF models or internet access are unavailable. `db_setup.py` populates the texts.
  - Purpose: supply schema/context snippets to the prompt (RAG pattern).

- **Schema extraction & sample DB** (`db_setup.py`, `sample.db`)
  - Creates example `customers` and `orders` tables and extracts human-readable schema snippets (table/column lists) to index in the vector store.

- **LLM Layer / Model Client** (`llm.py`)
  - Abstracts model invocation. Current behavior:
    - Try configured `MODEL_SERVER_URL` (non-streaming POST) first.
    - If that fails, fallback to streaming assembly from Ollama `/api/generate` (server running locally).
    - Assembles streaming fragments, cleans Markdown/code fences, extracts SQL, ensures trailing semicolon.
  - Configuration via `.env`: `MODEL_PATH` (path to ggml files) and `MODEL_SERVER_URL` (HTTP endpoint of model server). `OLLAMA_URL` can override Ollama host.

## Where `llama-cpp-python` fits

- `llama-cpp-python` is a Python binding to run `llama.cpp` (ggml) models locally. It is used when you host a local model server or run the model in-process.
- In this repo we removed direct dependency and instead call a model server over HTTP. The server can be:
  - A small FastAPI/Flask wrapper that uses `llama-cpp-python` to load ggml files, or
  - Ollama (recommended if you already have it), or
  - text-generation-inference / text-generation-webui in Docker/WSL.
- Install/usage notes:
  - On Windows, installing `llama-cpp-python` often requires Visual Studio Build Tools + CMake or running in WSL to avoid long-path/build issues.
  - If you want purely local inference without remote services, run a model server in WSL/Docker that has `llama-cpp-python` installed and set `MODEL_SERVER_URL` to its HTTP endpoint (e.g., `http://localhost:11434/api/generate`).

## Data flow (detailed)

1. User types a natural-language query into the UI and presses Generate.
2. Browser POSTs to `POST /chat` with JSON `{question: "..."}`.
3. `app.py` receives request and calls `vector_store.query(question, k=3)` to fetch top-k schema snippets relevant to the question.
4. `app.py` formats the prompt template including the returned schema snippets and the question.
5. `app.py` calls `LlamaWrapper.generate(prompt, max_tokens, temperature)`.
   - `LlamaWrapper` will POST to `MODEL_SERVER_URL` with `{model_path, prompt, max_tokens, temperature}`.
   - If the configured server fails, `LlamaWrapper` tries the Ollama streaming endpoint (`/api/generate`), assembles fragments, cleans them, and returns SQL.
6. `app.py` returns JSON `{sql: "..."}` to the browser.
7. Browser displays the SQL. (Optional: execute SQL against `sample.db` if enabled.)

## Configuration & environment

- `.env` keys used:
  - `MODEL_PATH` — path to ggml model directory (used by model server). Example: `C:\Models\llama-3.2-3b-it`.
  - `MODEL_SERVER_URL` — HTTP endpoint the app posts prompts to (default now: `http://localhost:11434/api/generate`).
  - `EMBEDDING_MODEL` — `sentence-transformers` model for embeddings (default `all-MiniLM-L6-v2`).

## Deployment options

- Local development (current):
  - Run `python db_setup.py` to build sample DB + vector store.
  - Start `uvicorn app:app --reload --port 8000`.
  - Run Ollama (or another model server) locally and ensure `MODEL_SERVER_URL` points to its `/api/generate` endpoint.

- Production / self-hosted model server:
  - Host a model server in Docker or on Linux (text-generation-inference, Ollama, or custom FastAPI + `llama-cpp-python`).
  - Ensure adequate RAM/CPU or GPU depending on model size.
  - Use HTTPS and authentication between API and model server if exposed on a network.

- Cloud remote LLMs:
  - Replace `llm.py` to call OpenAI/HF/Anthropic if you prefer managed inference. This removes local model management but incurs cost and data leaving premises.

## Security & safety notes

- Never expose the model server endpoint without authentication if it runs on a public network.
- When adding SQL execution, implement SQL sandboxing / read-only mode and restrict potentially dangerous statements (DROP, DELETE without WHERE, etc.).

## Testing & verification

- End-to-end test: POST to `/chat` with example questions and verify SQL output.
- Unit tests: mock `VectorStore.query()` to return controlled snippets and assert `llm.py` prompt composition.
- Integration with Ollama: test GET `http://localhost:11434/` (health) and POST to `/api/generate` to verify streaming shape.

## Files (quick reference)

- `app.py` — API routes and static UI serving.
- `llm.py` — model client (HTTP + Ollama streaming fallback).
- `vector_store.py` — embeddings + FAISS or TF-IDF fallback.
- `db_setup.py` — sample DB and schema extraction.
- `static/*` — front-end UI files.
- `requirements.txt` — Python dependencies (now uses `httpx` instead of `llama-cpp-python` for client calls).

## Next recommendations

- If you need fully local inference without Ollama, run a model-server inside WSL or Docker and install `llama-cpp-python` there.
- Add an optional `Execute SQL` UI with read-only safeguards to validate generated SQL against `sample.db`.
- Add streaming output to the browser for better user feedback during long generations.

---
Generated on: 2026-06-10
