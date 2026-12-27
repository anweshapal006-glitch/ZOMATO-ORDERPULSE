"""FAISS IndexFlatIP + BM25Okapi hybrid index with persistence."""

import json
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import numpy.typing as npt
from rank_bm25 import BM25Okapi

from orderpulse.rag.chunker import PolicyClause, load_policy_corpus
from orderpulse.rag.embedder import EmbedderProtocol, l2_normalize


def tokenize(text: str) -> list[str]:
    """Simple lowercase whitespace/punctuation tokenizer for BM25."""
    return [tok for tok in text.lower().replace(",", " ").replace(".", " ").split() if tok]


class PolicyIndex:
    """Persistent FAISS IndexFlatIP + BM25Okapi index over PolicyClause objects."""

    def __init__(
        self,
        clauses: list[PolicyClause],
        faiss_index: faiss.Index,
        bm25: BM25Okapi,
    ) -> None:
        self.clauses = clauses
        self.faiss_index = faiss_index
        self.bm25 = bm25

    @classmethod
    def build(cls, policies_dir: Path, embedder: EmbedderProtocol) -> "PolicyIndex":
        """Build FAISS and BM25 indices from Markdown files in ``policies_dir``."""
        clauses = load_policy_corpus(policies_dir)
        texts = [f"{c.clause_id} {c.heading}\n{c.text}" for c in clauses]
        embs = l2_normalize(embedder.encode(texts))
        dim = embs.shape[1]
        faiss_index = faiss.IndexFlatIP(dim)
        faiss_index.add(embs)
        tokenized = [tokenize(t) for t in texts]
        bm25 = BM25Okapi(tokenized)
        return cls(clauses=clauses, faiss_index=faiss_index, bm25=bm25)

    def save(self, index_dir: Path) -> None:
        """Persist FAISS index, BM25 pickle, and clause metadata to ``index_dir``."""
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.faiss_index, str(index_dir / "faiss.index"))
        with (index_dir / "bm25.pkl").open("wb") as f:
            pickle.dump(self.bm25, f)
        with (index_dir / "clauses.json").open("w", encoding="utf-8") as f:
            json.dump([asdict(c) for c in self.clauses], f, indent=2)

    @classmethod
    def load(cls, index_dir: Path) -> "PolicyIndex":
        """Load persisted FAISS index, BM25, and clause metadata from ``index_dir``."""
        faiss_index = faiss.read_index(str(index_dir / "faiss.index"))
        with (index_dir / "bm25.pkl").open("rb") as f:
            bm25: BM25Okapi = pickle.load(f)
        with (index_dir / "clauses.json").open("r", encoding="utf-8") as f:
            raw_clauses: list[dict[str, Any]] = json.load(f)
        clauses = [PolicyClause(**c) for c in raw_clauses]
        return cls(clauses=clauses, faiss_index=faiss_index, bm25=bm25)

    def search_semantic(self, query_emb: npt.NDArray[np.float32], k: int) -> dict[int, float]:
        """Return ``{clause_idx: cosine_similarity}`` from FAISS IndexFlatIP."""
        q = l2_normalize(query_emb.reshape(1, -1))
        scores, indices = self.faiss_index.search(q, min(k, len(self.clauses)))
        return {int(idx): float(sc) for idx, sc in zip(indices[0], scores[0], strict=False) if idx >= 0}

    def search_bm25(self, query: str) -> npt.NDArray[np.float64]:
        """Return min-max normalized BM25 scores in [0, 1] across all clauses."""
        tokens = tokenize(query)
        if not tokens:
            return np.zeros(len(self.clauses), dtype=np.float64)
        raw = np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)
        lo, hi = float(np.min(raw)), float(np.max(raw))
        if hi - lo < 1e-12:
            return np.zeros_like(raw)
        return (raw - lo) / (hi - lo)
