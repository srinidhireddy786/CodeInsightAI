# CodeInsight AI — Intelligent Code Assistant using RAG, Transformer Models & GitHub Repository Analysis

CodeInsight AI is a full-stack AI-powered developer workspace combining **Retrieval-Augmented Generation (RAG)**, **Hugging Face Sentence Transformers**, **FAISS Vector Search**, **LangChain**, **Code-Oriented Transformer LLMs** (`Qwen2.5-Coder`, `DeepSeek-Coder`, `Code Llama`), and an isolated **GitHub Repository Analyzer**.

---

## Key Features

### 1. Core AI Coding Assistant
- **Code Generation**: Natural-language problem descriptions to multi-language code with explanations and assumptions.
- **Code Explanation**: Execution flow, algorithms/patterns, variables, dry runs, and time/space complexity.
- **Code Debugging**: Identifies syntax and logical bugs, explains root causes, and proposes fixes without fabricating execution results.
- **Code Optimization**: Algorithmic/data-structure improvements, readability upgrades, and complexity comparisons.
- **Code Documentation**: Docstrings, parameter/return specs, and README-style usage documentation.
- **Multi-Conversation History**: Persistent conversation threads stored locally with supporting source citations.

### 2. GitHub Repository Analyzer (Isolated Per-Repo RAG)
- Connect public GitHub repositories (`https://github.com/owner/repo`) or private repositories via optional runtime GitHub token.
- Secure tarball extraction with path-traversal protection, binary/media filtering, secret exclusion (`.env`, `.pem`, `.key`, lockfiles), and file/size limits.
- **Code-Aware Chunking**: Python AST chunking (extracting functions, classes, and line ranges) plus language-aware splitting for JS, TS, Java, C/C++, Go, Rust, SQL, HTML, CSS, JSON, and Markdown.
- **Isolated FAISS Vector Indexes**: Each repository gets its own dedicated FAISS namespace under `backend/app/storage/repositories/<repo_id>/`.
- **Interactive Workspace**: File Explorer, File Content Viewer, "Ask AI about this file", branch/commit update detection, re-indexing, and one-click repository analyses (Architecture, Folder Structure, Entry Point, Execution Flow, Tech Stack, Bugs, Performance, Duplicates, README Generation, How to Run, New Module).

### 3. Knowledge-Base Management
- Upload and index `.pdf`, `.md`, `.txt`, and source-code documents.
- Pipeline: `Document -> Text Extraction -> Cleaning -> Chunking -> Hugging Face Embeddings -> FAISS -> Semantic Retrieval + Reranking`.
- Persistent FAISS index with document status, chunk counts, deletion, and full re-indexing.

### 4. Practical Transformer Model Strategy
- Evaluates hardware (RAM, CPU, Apple MPS, NVIDIA CUDA) and supports:
  - **Qwen2.5-Coder** (`0.5B`, `1.5B`, `7B`)
  - **DeepSeek-Coder** (`1.3B`, `6.7B`)
  - **Code Llama** (`7B`)
- **Local Hugging Face Transformers (`local_hf`)**: Runs compact models (`Qwen2.5-Coder-0.5B-Instruct`, `1.5B`, `deepseek-coder-1.3b-instruct`) directly via PyTorch (`mps`/`cuda`/`cpu`).
- **External API Inference (`hf_inference` / `openai_compatible`)**: Optional configurable providers for larger 7B+ models via Hugging Face Inference API or OpenAI-compatible servers (Ollama, vLLM) without hardcoding keys.

---

## Project Structure

```text
CodeInsightAI/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app & static frontend mount
│   │   ├── config.py            # Environment-based Pydantic Settings
│   │   ├── api/                 # REST routers (assistant, knowledge, github, system)
│   │   ├── core/                # Embeddings, FAISS, retrieval, prompts, model manager, RAG pipeline
│   │   ├── services/            # Document, Assistant, GitHub, Indexing, Repository services
│   │   ├── models/              # Pydantic request/response schemas
│   │   ├── utils/               # Security guards, AST code chunker, file extraction, validators
│   │   └── storage/             # Persisted KB, isolated repo indexes, and JSON metadata
│   └── requirements.txt
├── frontend/
│   ├── index.html               # Dark developer workspace UI
│   ├── css/style.css
│   └── js/                      # app.js, assistant.js, github.js, knowledge.js
├── tests/
│   ├── test_api.py
│   ├── test_rag.py
│   ├── test_retrieval.py
│   ├── test_github.py
│   └── evaluate.py              # Recall@k, MRR, latency, RAG vs No-RAG & Pass@1 benchmark
├── .env.example
├── .gitignore
├── pytest.ini
└── README.md
```

---

## Setup & Running Locally

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env as needed (e.g., set HF_API_TOKEN or GITHUB_TOKEN if using private repos / API inference)
```

### 3. Start the FastAPI Backend & Web Workspace
```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Then open:
- **Web Application**: http://127.0.0.1:8000
- **Swagger API Docs**: http://127.0.0.1:8000/docs

> **macOS Note**: `backend/app/__init__.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` before importing PyTorch and `faiss-cpu` to prevent dual OpenMP runtime aborts on macOS Apple Silicon.

---

## Testing & Evaluation

Run the automated test suite:
```bash
.venv/bin/python -m pytest -v
```

Run the retrieval & repository evaluation benchmark:
```bash
.venv/bin/python -m tests.evaluate
```

Run full evaluation including live local Transformer LLM (`RAG vs No-RAG` and `CodeGen Pass@1`):
```bash
.venv/bin/python -m tests.evaluate --with-llm
```
