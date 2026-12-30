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
* **`search.py`** — Hybrid retrieval combining `rank-bm25` keyword matching and Gemini embeddings (`gemini-embedding-001`, 768 dims) merged via weighted Reciprocal Rank Fusion (RRF).
* **`agent.py`** — Multi-turn Gemini agent (`gemini-3.5-flash-lite`) equipped with `list_files`, `search_code`, and `read_file` tools, reads restricted to indexed paths, step limits, and `429`/`503` retry handling.
* **`eval.py`** — Automated retrieval evaluation (`Recall@5` & `MRR`) and live citation verification harness.
* **`server.py` + `static/index.html`** — FastAPI backend with background indexing jobs, clickable citation proof viewer, repo file explorer, and feedback logging (`data/feedback.jsonl`).

## Retrieval Benchmark (`eval.py` on `pallets/markupsafe`)

Evaluated across 8 golden developer questions (78 chunks, `top_k=5`):

| Mode | Recall@5 | MRR |
|---|---:|---:|
| `bm25` (keywords only) | 87.5% | 0.619 |
| `vector` (`gemini-embedding-001`) | 100.0% | 0.629 |
| `hybrid` (weighted RRF, `k=10`) | **100.0%** | **1.000** |

## Run Locally

**Prerequisites:** Python 3.12 (the deployment pins 3.12.10), Git on your PATH, and a Gemini API key.

1. **Create and activate a virtual environment:**
   ```bat
   python -m venv .venv
   .venv\Scripts\activate.bat
   ```
   On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1`; on macOS/Linux, use `source .venv/bin/activate` after creating the environment.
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

## Quick Start: Ask Your First Question

1. Open the local web app and enter `https://github.com/pallets/markupsafe` as the repository URL.
2. Wait until indexing completes, then ask: "Where is HTML escaping implemented?"
3. Open a file citation in the answer to compare the explanation with the source code.
4. If indexing fails, check the repository URL, Git availability and Gemini API configuration before retrying.

## Known Limitations

- Only public GitHub repository URLs are supported, using `https://github.com/owner/repo` (an optional `.git` suffix is accepted).
- Repositories are cached by owner and repository name. Repeated requests may reuse an existing clone or index rather than fetching the latest upstream changes.
- The index skips symlinks, ignored folders, lockfiles, unsupported extensions, and files larger than 200,000 bytes.
- The citation viewer and the agent can read only files listed in **Repo Files**. Both recheck the size limit on each read. If a citation is unavailable, use the file browser to check the indexed path.
- Retrieval metrics above are from eight questions on one repository; they are not a general accuracy estimate. Citation answers should be checked against the referenced source.
- Embedding and chat calls require Gemini API access and may be limited by service quotas.

## Run Offline Regression Tests

```bash
python -m unittest discover -v
```

Install the dependencies first. The tests cover ingestion, file access, and citation highlighting. They run without a Gemini key, a live API call, or a network clone.

## Run Evaluation

```bat
python eval.py
```
To also run live LLM citation checks:
```bat
python eval.py --with-agent
```
