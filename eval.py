from pathlib import Path
import re
import sys

from chunker import chunk_repo
from ingest import clone_repo, read_code_files
from search import HybridIndex

# Golden evaluation dataset for pallets/markupsafe:
# Each entry maps a realistic developer question to the exact file + line where the answer lives.
GOLDEN_SET = [
    {
        "question": "How does Markup escape HTML characters?",
        "expected_file": "src/markupsafe/__init__.py",
        "expected_line": 39,  # escape()
    },
    {
        "question": "What happens when None is passed to escape_silent?",
        "expected_file": "src/markupsafe/__init__.py",
        "expected_line": 58,  # escape_silent()
    },
    {
        "question": "How does soft_str avoid double-escaping an existing Markup object?",
        "expected_file": "src/markupsafe/__init__.py",
        "expected_line": 78,  # soft_str()
    },
    {
        "question": "Where are HTML tags stripped from markup and whitespace normalized?",
        "expected_file": "src/markupsafe/__init__.py",
        "expected_line": 199,  # Markup.striptags()
    },
    {
        "question": "How are HTML entities converted back into normal text?",
        "expected_file": "src/markupsafe/__init__.py",
        "expected_line": 188,  # Markup.unescape()
    },
    {
        "question": "How does string formatting escape interpolated fields?",
        "expected_file": "src/markupsafe/__init__.py",
        "expected_line": 349,  # EscapeFormatter.format_field()
    },
    {
        "question": "Which pure-Python fallback replaces &, >, <, ', and \"?",
        "expected_file": "src/markupsafe/_native.py",
        "expected_line": 1,  # _escape_inner()
    },
    {
        "question": "How does setup.py handle C extension compilation failures gracefully?",
        "expected_file": "setup.py",
        "expected_line": 28,  # ve_build_ext.build_extension()
    },
]

CITATION_RE = re.compile(r"([a-zA-Z0-9_./\\-]+\.[a-zA-Z0-9]+):(\d+)(?:-(\d+))?")


def is_hit(chunk: dict, expected_file: str, expected_line: int) -> bool:
    """True when the chunk covers the expected file and line number."""
    return (
        chunk["file_path"] == expected_file
        and chunk["start_line"] <= expected_line <= chunk["end_line"]
    )


def evaluate_search(index: HybridIndex, mode: str, top_k: int = 5) -> dict:
    """Compute Recall@K and MRR for a given search mode."""
    hits = 0
    rr_sum = 0.0
    per_question = []

    for item in GOLDEN_SET:
        results = index.search(item["question"], top_k=top_k, mode=mode)
        matched_rank = None
        for rank, chunk in enumerate(results, start=1):
            if is_hit(chunk, item["expected_file"], item["expected_line"]):
                matched_rank = rank
                break

        if matched_rank is not None:
            hits += 1
            rr_sum += 1.0 / matched_rank

        per_question.append(
            {
                "question": item["question"],
                "rank": matched_rank,
            }
        )

    n = len(GOLDEN_SET)
    return {
        "mode": mode,
        "recall_at_k": hits / n,
        "mrr": rr_sum / n,
        "details": per_question,
    }


def evaluate_agent_citations(repo_dir: Path, index: HybridIndex) -> None:
    """Run live agent on 2 questions and verify every file:line citation exists."""
    from agent import RepoAgent

    agent = RepoAgent(repo_dir=repo_dir, index=index)
    sample_questions = [
        GOLDEN_SET[0]["question"],
        GOLDEN_SET[7]["question"],
    ]

    print("\n--- Live Agent Citation Check ---")
    for q in sample_questions:
        answer = agent.ask(q)
        citations = CITATION_RE.findall(answer)
        valid = 0
        for rel_path, s_str, e_str in citations:
            norm_path = rel_path.replace("\\", "/")
            full_path = (repo_dir / norm_path).resolve()
            if not full_path.is_file():
                continue
            total_lines = len(full_path.read_text(encoding="utf-8", errors="ignore").splitlines())
            start = int(s_str)
            end = int(e_str) if e_str else start
            if 1 <= start <= end <= total_lines:
                valid += 1

        total = len(citations)
        print(f"Q: {q}")
        print(f"   Citations found: {total}, Valid file+line citations: {valid}")


if __name__ == "__main__":
    repo_dir = clone_repo("https://github.com/pallets/markupsafe", base_dir=Path("repos"))
    files = read_code_files(repo_dir)
    chunks = chunk_repo(files)
    index = HybridIndex(chunks)

    print(f"\nEvaluating {len(GOLDEN_SET)} questions across {len(chunks)} chunks (top_k=5):\n")
    print(f"{'Mode':<10} | {'Recall@5':<10} | {'MRR':<10}")
    print("-" * 36)

    hybrid_report = None
    for mode in ("bm25", "vector", "hybrid"):
        report = evaluate_search(index, mode=mode, top_k=5)
        if mode == "hybrid":
            hybrid_report = report
        print(f"{mode:<10} | {report['recall_at_k']*100:>6.1f}%   | {report['mrr']:.3f}")

    print("\nPer-question rank in 'hybrid' mode:")
    for row in hybrid_report["details"]:
        rank_label = f"#{row['rank']}" if row["rank"] else "MISS"
        print(f"  [{rank_label:<4}] {row['question']}")

    if "--with-agent" in sys.argv:
        evaluate_agent_citations(repo_dir, index)
    else:
        print("\nTip: run 'python eval.py --with-agent' to also test live LLM citation accuracy.")
