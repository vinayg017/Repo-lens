import os
from pathlib import Path
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from chunker import chunk_repo
from ingest import clone_repo, read_code_files
from search import HybridIndex

SYSTEM_PROMPT = """You are a senior software engineer helping a developer understand, debug, and extend a codebase.
Always use your tools (`list_files`, `search_code`, `read_file`) to inspect the actual repository before answering.
Rules:
1. Never invent file paths, function names, or line numbers. Only cite code you actually observed via tools.
2. Back up every key claim with exact citations in the format `file_path:start_line-end_line`.
3. If the user asks how to add a feature or fix a bug, explain which existing files/functions to modify and provide concrete code changes matching the repo's style.
4. Be efficient: once you have read the relevant code, stop calling tools and write your final answer."""


class RepoAgent:
    """Tool-calling Gemini agent grounded in a cloned GitHub repository."""

    def __init__(self, repo_dir: Path, index: HybridIndex) -> None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Check your .env file.")

        self.repo_root = repo_dir.resolve()
        self.index = index
        self.all_paths = sorted({c["file_path"] for c in index.chunks})
        self.tool_trace: list[str] = []
        self.client = genai.Client(api_key=api_key)
        self.chat = self.client.chats.create(
            model="gemini-3.5-flash-lite",
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=self._build_tools(),
                temperature=0.1,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=12
                ),
            ),
        )

    def _build_tools(self):
        repo_root = self.repo_root
        index = self.index
        all_paths = self.all_paths

        def list_files(folder: str = "") -> str:
            """List indexed file paths in the repository, optionally filtered by a folder prefix."""
            step = f"list_files(folder={folder!r})"
            print(f"  [Tool] {step}")
            self.tool_trace.append(step)
            prefix = folder.strip().strip("/")
            matches = [p for p in all_paths if not prefix or p.startswith(prefix)]
            if not matches:
                return f"No files found under '{folder}'."
            return "\n".join(matches[:80])

        def search_code(query: str) -> str:
            """Search the codebase using hybrid keyword + semantic search."""
            step = f"search_code(query={query!r})"
            print(f"  [Tool] {step}")
            self.tool_trace.append(step)
            hits = index.search(query, top_k=5)
            parts = []
            for h in hits:
                header = f"--- {h['file_path']}:{h['start_line']}-{h['end_line']} [{h['symbol']}] ---"
                parts.append(f"{header}\n{h['content']}")
            return "\n\n".join(parts)

        def read_file(file_path: str, start_line: int = 1, end_line: int = 120) -> str:
            """Read lines from a file inside the repository (up to 150 lines per call)."""
            step = f"read_file(file_path={file_path!r}, start_line={start_line}, end_line={end_line})"
            print(f"  [Tool] {step}")
            self.tool_trace.append(step)
            target = (repo_root / file_path.strip()).resolve()

            # Security guard: prevent escaping outside the cloned repository folder
            if not target.is_relative_to(repo_root) or not target.is_file():
                return f"Error: file '{file_path}' not found inside repository."

            lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
            start = max(1, start_line)
            end = min(len(lines), max(start, min(end_line, start + 149)))
            numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
            return "\n".join(numbered)

        return [list_files, search_code, read_file]

    def ask_with_trace(self, question: str) -> dict:
        """Answer a question and also return the list of tool calls executed."""
        self.tool_trace = []
        answer = self.ask(question)
        return {"answer": answer, "tools_used": list(self.tool_trace)}

    def ask(self, question: str) -> str:
        """Answer a developer's question about the repo using tool calls."""
        for attempt in range(2):
            try:
                response = self.chat.send_message(question)
                return response.text or "(No response text returned.)"
            except errors.APIError as exc:
                # Retry once on temporary server overload (503) or rate limit (429)
                if exc.code in {429, 503} and attempt == 0:
                    print("  [Retry] Gemini server is busy—retrying in 3 seconds...")
                    time.sleep(3)
                    continue
                return f"API temporarily unavailable ({exc.code}). Please try asking again in a moment."


if __name__ == "__main__":
    default_url = "https://github.com/pallets/markupsafe"
    url = input(f"GitHub Repo URL [Enter for {default_url}]: ").strip() or default_url

    repo_dir = clone_repo(url, base_dir=Path("repos"))
    files = read_code_files(repo_dir)
    chunks = chunk_repo(files)
    print(f"Indexing {len(chunks)} chunks from {len(files)} files...")
    index = HybridIndex(chunks)

    agent = RepoAgent(repo_dir=repo_dir, index=index)
    print("\nReady! Ask anything about this repo (type 'exit' to quit).")

    while True:
        q = input("\nYou: ").strip()
        if not q or q.lower() in {"exit", "quit"}:
            break
        print("\nAgent thinking...")
        answer = agent.ask(q)
        print(f"\nAssistant:\n{answer}")
