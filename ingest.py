from collections.abc import Set
from pathlib import Path, PurePosixPath
import os
import re
import subprocess

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    ".next",
}

SKIP_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
}

ALLOWED_EXTENSIONS = {
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".md",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
}

MAX_FILE_BYTES = 200_000  # Skip abnormally huge files (>200 KB)


def github_repo_identity(repo_url: str) -> tuple[str, str]:
    """Return a canonical HTTPS clone URL and case-insensitive owner/repo ID."""
    match = re.fullmatch(
        r"https?://github\.com/([a-zA-Z0-9-]+)/([a-zA-Z0-9_.-]+)/?",
        repo_url.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError("Enter a GitHub repository URL, e.g. https://github.com/owner/repo.")

    owner, name = (part.lower() for part in match.groups())
    name = name.removesuffix(".git")
    if name in {"", ".", ".."}:
        raise ValueError("Invalid GitHub repository name.")
    repo_id = f"{owner}/{name}"
    return f"https://github.com/{repo_id}.git", repo_id


def clone_repo(repo_url: str, base_dir: Path = Path("repos")) -> Path:
    """Shallow-clone a public GitHub repo into base_dir/.github-cache/owner/repo."""
    cleaned_url, repo_id = github_repo_identity(repo_url)
    target_dir = base_dir / ".github-cache" / repo_id

    if target_dir.exists():
        print(f"[ingest] Repo already exists locally at: {target_dir}")
        return target_dir

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ingest] Cloning {cleaned_url} into {target_dir} ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", cleaned_url, str(target_dir)],
        check=True,
    )
    return target_dir


def _read_source(path: Path) -> str | None:
    """Read at most the ingestion limit plus one byte to detect oversized files."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_FILE_BYTES:
            return None
        with path.open("rb") as file:
            data = file.read(MAX_FILE_BYTES + 1)
    except OSError:
        return None
    if len(data) > MAX_FILE_BYTES:
        return None
    return data.decode("utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")


def read_indexed_lines(repo_dir: Path, path: str, indexed_paths: Set[str]) -> list[str] | None:
    """Read only a file listed by this index, rejecting redirected or missing paths."""
    # Preserve exact filenames first, then accept ./ prefixes and Windows separators.
    if path not in indexed_paths:
        path = PurePosixPath(path.strip().replace("\\", "/")).as_posix()
        if path not in indexed_paths:
            return None
    try:
        root = repo_dir.resolve(strict=True)
        target = (root / path).resolve(strict=True)
        # A symlink can redirect an indexed path even within the same repository.
        if target.relative_to(root).as_posix() != path:
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    content = _read_source(target)
    return None if content is None else content.splitlines()


def read_code_files(repo_path: Path) -> list[dict]:
    """Walk repo_path, skip noise, and collect readable source files."""
    collected: list[dict] = []

    for root, dirs, files in os.walk(repo_path):
        # Prune ignored folders in-place so os.walk never descends into them
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not (Path(root) / d).is_symlink()]

        for filename in files:
            if filename in SKIP_FILES:
                continue

            file_path = Path(root) / filename
            if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
                continue

            content = _read_source(file_path)
            if content is None:
                continue
            rel_path = file_path.relative_to(repo_path).as_posix()
            line_count = len(content.splitlines())

            collected.append(
                {
                    "path": rel_path,
                    "lines": line_count,
                    "content": content,
                }
            )

    return collected


if __name__ == "__main__":
    sample_url = "https://github.com/pallets/markupsafe"
    repo_dir = clone_repo(sample_url, base_dir=Path("repos"))
    files = read_code_files(repo_dir)

    total_lines = sum(f["lines"] for f in files)
    print(f"\nFound {len(files)} code/doc files ({total_lines} total lines):")
    for item in files[:8]:
        print(f"  - {item['path']} ({item['lines']} lines)")
