"""Unit tests for Phase 4 Hybrid Policy RAG."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from orderpulse.rag.chunker import load_policy_corpus
from orderpulse.rag.embedder import l2_normalize
from orderpulse.rag.evaluator import evaluate_retriever
from orderpulse.rag.index import PolicyIndex
from orderpulse.rag.retriever import HybridRetriever


class FakeEmbedder:
    """Deterministic hash-based embedder for fast offline unit tests."""

    def encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        vecs = np.zeros((len(texts), 16), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                vecs[i, ord(ch) % 16] += 1.0
        return l2_normalize(vecs)


def test_mock_policies_are_labelled_and_parsed() -> None:
    clauses = load_policy_corpus(Path("data/mock_policies"))
    assert len(clauses) >= 6
    assert all(c.is_mock for c in clauses)
    ids = {c.clause_id for c in clauses}
    assert {"CX-REF-2.3", "GOLD-1.4", "FRAUD-3.1"}.issubset(ids)


def test_missing_policy_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_policy_corpus(tmp_path / "nonexistent")


def test_index_build_save_load_and_hybrid_search(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    idx = PolicyIndex.build(Path("data/mock_policies"), embedder)
    idx.save(tmp_path / "index")
    loaded = PolicyIndex.load(tmp_path / "index")

    retriever = HybridRetriever(loaded, embedder, alpha=0.7)
    res = retriever.search("Zomato Gold member delay compensation", top_k=3)
    assert len(res) == 3
    assert any(r.clause_id == "GOLD-1.4" for r in res)

    # Empty query returns []
    assert retriever.search("   ", top_k=3) == []

    # Metadata filtering
    gold_only = retriever.search("compensation", top_k=5, filters={"section": "gold"})
    assert all(r.section == "gold" for r in gold_only)


def test_evaluator_alpha_sweep() -> None:
    embedder = FakeEmbedder()
    idx = PolicyIndex.build(Path("data/mock_policies"), embedder)
    retriever = HybridRetriever(idx, embedder, alpha=0.7)
    report = evaluate_retriever(retriever)
    assert set(report.keys()) == {0.0, 0.5, 0.7, 1.0}
    assert "recall@3" in report[0.7]
    assert "mrr" in report[0.7]
