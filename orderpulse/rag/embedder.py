"""Multilingual MiniLM embedder with L2 normalization and caching."""

from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

DEFAULT_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class EmbedderProtocol(Protocol):
    """Protocol for document and query embedders."""

    def encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        """Encode texts into L2-normalized float32 embeddings."""
        ...


def l2_normalize(vectors: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """L2-normalize rows of a 2D float32 array."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return np.asarray(vectors / norms, dtype=np.float32)


class PolicyEmbedder:
    """SentenceTransformer wrapper using ``paraphrase-multilingual-MiniLM-L12-v2`` on CPU."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str = "cpu",
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.local_files_only = local_files_only
        self._model: Any = None
        self._query_cache: dict[str, npt.NDArray[np.float32]] = {}

    def _get_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                local_files_only=self.local_files_only,
            )
        return self._model

    def encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        """Batch-encode and L2-normalize a list of texts."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        model = self._get_model()
        raw = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return l2_normalize(np.asarray(raw, dtype=np.float32))

    def encode_query(self, query: str) -> npt.NDArray[np.float32]:
        """Encode a single query with in-memory caching."""
        if query in self._query_cache:
            return self._query_cache[query]
        emb: npt.NDArray[np.float32] = self.encode([query])[0]
        self._query_cache[query] = emb
        return emb
