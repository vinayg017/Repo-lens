---
title: RepoLens
emoji: 🔍
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
---

# RepoLens — AI Codebase Assistant

RepoLens lets developers paste any public GitHub repository URL and ask questions to understand architecture, trace bugs, and plan new features—grounded in actual source files with clickable `file:line` citations.

## Architecture

```text
[Flow 1: Repo Indexing]
Browser UI ──POST /api/repos──► FastAPI Background Job ──► ingest.py (git clone --depth 1)
   ▲                                                              │
   └──── polls /api/jobs/{id} ◄──── search.py ◄──── chunker.py (tree-sitter AST)
                                  (BM25 + Vectors)

[Flow 2: Query & Verification]
Browser UI ──POST /api/chat──► agent.py (Gemini Tool Loop) ◄──► search_code / read_file / list_files
   ▲                                │
   ├──── answer + file:line ────────┘
   └──── click citation ──► GET /api/file ──► highlighted source code
```

## Key Components

* **`ingest.py`** — Shallow-clones repositories (`git clone --depth 1`) and prunes noise (`.git`, `node_modules`, lockfiles, oversized files).
* **`chunker.py`** — Uses `tree-sitter` (Python, JavaScript, TypeScript) to split code along function/class boundaries with exact line numbers, with overlapping line windows for docs and configs.
* **`search.py`** — Hybrid retrieval combining `rank-bm25` keyword matching and local ONNX embeddings (`fastembed` with `BAAI/bge-small-en-v1.5`) merged via weighted Reciprocal Rank Fusion (RRF).
* **`agent.py`** — Multi-turn Gemini agent (`gemini-3.5-flash-lite`) equipped with `list_files`, `search_code`, and `read_file` tools, path-traversal protection (`is_relative_to`), step limits, and `429`/`503` retry handling.
* **`eval.py`** — Automated retrieval evaluation (`Recall@5` & `MRR`) and live citation verification harness.
* **`server.py` + `static/index.html`** — FastAPI backend with background indexing jobs, clickable citation proof viewer, repo file explorer, and feedback logging (`data/feedback.jsonl`).

## Retrieval Benchmark (`eval.py` on `pallets/markupsafe`)

Evaluated across 8 golden developer questions (78 chunks, `top_k=5`):

| Mode | Recall@5 | MRR |
|---|---:|---:|
| `bm25` (keywords only) | 87.5% | 0.619 |
| `vector` (embeddings only) | 100.0% | 0.875 |
| `hybrid` (weighted RRF, `k=10`) | 100.0% | 0.698 |

## Run Locally

1. **Create and activate a virtual environment:**
   ```bat
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```
2. **Install dependencies:**
   ```bat
   pip install -r requirements.txt
   ```
3. **Add your free Gemini API key in `.env`:**
   ```env
   GEMINI_API_KEY=your_key_here
   ```
4. **Launch the web app:**
   ```bat
   uvicorn server:app --reload
   ```
   Open **http://127.0.0.1:8000** in your browser (or visit `/docs` for interactive FastAPI docs).

## Run Evaluation

```bat
python eval.py
```
To also run live LLM citation checks:
```bat
python eval.py --with-agent
```
