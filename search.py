from pathlib import Path
import re

import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from chunker import chunk_repo
from ingest import clone_repo, read_code_files


def tokenize_code(text: str) -> list[str]:
    """Split code into lowercase words/identifiers (ignoring punctuation)."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class HybridIndex:
    """Searches code chunks using both BM25 keywords and vector embeddings (RRF)."""

    def __init__(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        # Include file path and symbol name so searches match paths + function names too
        self.docs = [
            f"{c['file_path']} :: {c['symbol']}\n{c['content']}"
            for c in chunks
        ]

        # 1. Build keyword index (BM25)
        tokenized_docs = [tokenize_code(doc) for doc in self.docs]
        self.bm25 = BM25Okapi(tokenized_docs)

        # 2. Build vector embedding index locally on CPU (cached inside data/)
        self.embedder = TextEmbedding(
            model_name="BAAI/bge-small-en-v1.5",
            cache_dir="data/fastembed_cache",
        )
        raw_vecs = np.vstack(list(self.embedder.embed(self.docs)))
        norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True) + 1e-12
        self.vectors = raw_vecs / norms

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[dict]:
        """Return the top_k most relevant chunks using 'hybrid' (RRF), 'bm25', or 'vector'."""
        if mode not in {"hybrid", "bm25", "vector"}:
            raise ValueError(f"Unsupported search mode: {mode}")

        # --- Vector ranking ---
        q_vec = next(self.embedder.embed([query]))
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)
        vec_scores = self.vectors @ q_vec
        vec_order = np.argsort(-vec_scores)

        # --- BM25 keyword ranking ---
        q_tokens = tokenize_code(query)
        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.chunks))
        bm25_order = np.argsort(-bm25_scores)

        if mode == "vector":
            best_indices = vec_order[:top_k]
            scores = vec_scores
        elif mode == "bm25":
            best_indices = bm25_order[:top_k]
            scores = bm25_scores
        else:
            # --- Combine both rankings with weighted RRF (Reciprocal Rank Fusion) ---
            rrf_scores = np.zeros(len(self.chunks), dtype=float)
            k = 10  # Smaller k gives top ranks (#1-#5) stronger separation on codebases
            for rank, idx in enumerate(vec_order):
                rrf_scores[idx] += 1.6 / (k + rank + 1)
            for rank, idx in enumerate(bm25_order[:15]):
                if bm25_scores[idx] > 0:
                    rrf_scores[idx] += 1.0 / (k + rank + 1)
            best_indices = np.argsort(-rrf_scores)[:top_k]
            scores = rrf_scores

        results = []
        for idx in best_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    **chunk,
                    "score": round(float(scores[int(idx)]), 5),
                }
            )
        return results


if __name__ == "__main__":
    repo_dir = clone_repo("https://github.com/pallets/markupsafe", base_dir=Path("repos"))
    files = read_code_files(repo_dir)
    chunks = chunk_repo(files)

    print(f"Building hybrid search index for {len(chunks)} chunks...")
    index = HybridIndex(chunks)

    query = "How does Markup escape HTML characters?"
    print(f"\nQuery: {query}\nTop 3 matches:")
    for i, hit in enumerate(index.search(query, top_k=3), start=1):
        print(f"{i}. {hit['file_path']}:{hit['start_line']}-{hit['end_line']} [{hit['symbol']}] (score={hit['score']})")
