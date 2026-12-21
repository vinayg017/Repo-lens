from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import RepoAgent
from chunker import chunk_repo
from ingest import clone_repo, read_code_files
from search import HybridIndex

app = FastAPI(title="GitHub Repo Assistant", version="1.0.0")

STATIC_DIR = Path(__file__).parent / "static"
DATA_DIR = Path("data")
REPOS_BASE = Path("repos")

# In-memory registries for indexed repos, background indexing jobs, and chat sessions
REPOS: dict[str, dict] = {}
JOBS: dict[str, dict] = {}
SESSIONS: dict[tuple[str, str], RepoAgent] = {}
LOCK = threading.Lock()


class RepoRequest(BaseModel):
    repo_url: str


class ChatRequest(BaseModel):
    repo_id: str
    session_id: str
    question: str


class FeedbackRequest(BaseModel):
    repo_id: str
    question: str
    rating: str  # "up" or "down"


def _index_repo_job(job_id: str, repo_url: str) -> None:
    """Clone, chunk, and index a GitHub repository in a background thread."""
    try:
        JOBS[job_id]["status"] = "cloning"
        JOBS[job_id]["message"] = "Cloning repository..."
        repo_dir = clone_repo(repo_url, base_dir=REPOS_BASE)
        repo_id = repo_dir.name

        JOBS[job_id]["status"] = "chunking"
        JOBS[job_id]["message"] = "Parsing AST & splitting code into chunks..."
        files = read_code_files(repo_dir)
        chunks = chunk_repo(files)
        if not chunks:
            raise RuntimeError("No readable code or documentation files found in this repo.")

        JOBS[job_id]["status"] = "indexing"
        JOBS[job_id]["message"] = f"Building hybrid search index ({len(chunks)} chunks)..."
        index = HybridIndex(chunks)

        with LOCK:
            REPOS[repo_id] = {
                "repo_id": repo_id,
                "repo_url": repo_url,
                "repo_dir": repo_dir,
                "index": index,
                "file_count": len(files),
                "chunk_count": len(chunks),
            }

        JOBS[job_id].update(
            {
                "status": "ready",
                "repo_id": repo_id,
                "file_count": len(files),
                "chunk_count": len(chunks),
                "message": f"Ready! Indexed {len(files)} files into {len(chunks)} chunks.",
            }
        )
    except Exception as exc:
        JOBS[job_id].update({"status": "error", "message": str(exc)})


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/repos")
def submit_repo(body: RepoRequest) -> dict:
    """Start indexing a GitHub repo asynchronously and return a job_id."""
    url = body.repo_url.strip().rstrip("/")
    if not url.startswith(("https://", "http://")):
        raise HTTPException(status_code=400, detail="Please enter a valid http(s) GitHub URL.")

    repo_id = url.removesuffix(".git").split("/")[-1]
    if not repo_id:
        raise HTTPException(status_code=400, detail="Could not extract repository name from URL.")

    with LOCK:
        existing = REPOS.get(repo_id)

    if existing:
        job_id = str(uuid.uuid4())[:8]
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "ready",
            "repo_id": repo_id,
            "file_count": existing["file_count"],
            "chunk_count": existing["chunk_count"],
            "message": f"Loaded cached index ({existing['file_count']} files, {existing['chunk_count']} chunks).",
        }
        return JOBS[job_id]

    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "repo_id": repo_id,
        "file_count": 0,
        "chunk_count": 0,
        "message": "Queued for indexing...",
    }
    thread = threading.Thread(target=_index_repo_job, args=(job_id, url), daemon=True)
    thread.start()
    return JOBS[job_id]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.post("/api/chat")
def chat(body: ChatRequest) -> dict:
    """Run the RepoAgent on a user question and return the answer + tool trace."""
    repo_entry = REPOS.get(body.repo_id)
    if not repo_entry:
        raise HTTPException(status_code=404, detail="Repository not indexed yet.")

    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    session_key = (body.repo_id, body.session_id)
    with LOCK:
        agent = SESSIONS.get(session_key)
        if agent is None:
            agent = RepoAgent(repo_dir=repo_entry["repo_dir"], index=repo_entry["index"])
            SESSIONS[session_key] = agent

    result = agent.ask_with_trace(question)
    return result


@app.get("/api/files")
def list_repo_files(repo_id: str) -> dict:
    """Return sorted list of indexed file paths for the UI file browser."""
    repo_entry = REPOS.get(repo_id)
    if not repo_entry:
        raise HTTPException(status_code=404, detail="Repository not found.")
    paths = sorted({c["file_path"] for c in repo_entry["index"].chunks})
    return {"repo_id": repo_id, "files": paths}


@app.get("/api/file")
def read_cited_file(repo_id: str, path: str, start: int = 1, end: int = 60) -> dict:
    """Return lines from a cited repo file so the UI can display clickable proof."""
    repo_entry = REPOS.get(repo_id)
    if not repo_entry:
        raise HTTPException(status_code=404, detail="Repository not found.")

    repo_root = repo_entry["repo_dir"].resolve()
    target = (repo_root / path.strip().replace("\\", "/")).resolve()
    if not target.is_relative_to(repo_root) or not target.is_file():
        raise HTTPException(status_code=404, detail="Cited file not found inside repository.")

    all_lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
    view_start = max(1, start - 8)
    view_end = min(len(all_lines), max(end + 8, view_start + 30))

    lines_out = [
        {
            "num": i,
            "text": all_lines[i - 1],
            "highlighted": start <= i <= end,
        }
        for i in range(view_start, view_end + 1)
    ]
    return {
        "path": path,
        "highlight_start": start,
        "highlight_end": end,
        "lines": lines_out,
    }


@app.post("/api/feedback")
def save_feedback(body: FeedbackRequest) -> dict:
    """Store user thumbs-up/down feedback in data/feedback.jsonl."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "repo_id": body.repo_id,
        "question": body.question,
        "rating": body.rating,
    }
    with (DATA_DIR / "feedback.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return {"saved": True}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
