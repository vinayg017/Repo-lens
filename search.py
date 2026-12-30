import os
from pathlib import Path
import re
import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
import numpy as np
from rank_bm25 import BM25Okapi

from chunker import chunk_repo
from ingest import clone_repo, read_code_files

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMS = 768
EMBED_BATCH_SIZE = 50


def tokenize_code(text: str) -> list[str]:
    """Split code into lowercase words/identifiers (ignoring punctuation)."""
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


class HybridIndex:
    """Searches code chunks using both BM25 keywords and Gemini embeddings (RRF)."""

    def __init__(self, chunks: list[dict]) -> None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Check your .env file.")

        self.client = genai.Client(api_key=api_key)
        self.chunks = chunks
        self.file_paths = frozenset(chunk["file_path"] for chunk in chunks)
        # Include file path and symbol name so searches match paths + function names too
        self.docs = [
            f"{c['file_path']} :: {c['symbol']}\n{c['content']}"[:6000]
            for c in chunks
        ]

        # 1. Build keyword index (BM25)
        tokenized_docs = [tokenize_code(doc) for doc in self.docs]
        self.bm25 = BM25Okapi(tokenized_docs)

        # 2. Build vector embedding index via Gemini API (batched, low-RAM)
        raw_vecs = self._embed_texts(self.docs)
        norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True) + 1e-12
        self.vectors = raw_vecs / norms

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a list of texts in batches with retry on transient API errors."""
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            for attempt in range(3):
                try:
                    resp = self.client.models.embed_content(
                        model=EMBED_MODEL,
                        contents=batch,
                        config=types.EmbedContentConfig(output_dimensionality=EMBED_DIMS),
                    )
                    all_vectors.extend([e.values for e in resp.embeddings])
                    break
                except errors.APIError as exc:
                    if exc.code in {429, 503} and attempt < 2:
                        time.sleep(2 * (attempt + 1))
                        continue
                    raise
        return np.array(all_vectors, dtype=np.float32)

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[dict]:
        """Return the top_k most relevant chunks using 'hybrid' (RRF), 'bm25', or 'vector'."""
        if mode not in {"hybrid", "bm25", "vector"}:
            raise ValueError(f"Unsupported search mode: {mode}")

        # --- Vector ranking ---
        q_vec = self._embed_texts([query])[0]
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
