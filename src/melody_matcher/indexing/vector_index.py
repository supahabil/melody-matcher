"""FAISS inner-product vector index wrapper with persistence and NumPy fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class VectorIndex:
    """Fast cosine/inner-product nearest-neighbor index over contour windows.

    Uses `faiss` (`IndexFlatIP` or `IndexHNSWFlat`) whenever available, with an
    exact NumPy matrix-multiply fallback for minimal environments.
    """

    def __init__(self, dim: int, *, index_type: str = "flat") -> None:
        self.dim = int(dim)
        self.index_type = index_type.lower()
        self._faiss = self._import_faiss()
        self._index: object | None = None

        # Fallback storage when faiss is unavailable
        self._np_vectors: np.ndarray = np.zeros((0, self.dim), dtype=np.float32)
        self._np_ids: np.ndarray = np.zeros(0, dtype=np.int64)

        if self._faiss is not None:
            self._index = self._build_faiss_index()

    @staticmethod
    def _import_faiss() -> object | None:
        try:
            import faiss

            return faiss
        except ImportError:
            return None

    def _build_faiss_index(self) -> object:
        faiss = self._faiss
        assert faiss is not None
        if self.index_type == "hnsw":
            base = faiss.IndexHNSWFlat(self.dim, 32, faiss.METRIC_INNER_PRODUCT)
            base.hnsw.efConstruction = 80
            base.hnsw.efSearch = 64
            return faiss.IndexIDMap2(base)
        # Default: exact inner-product search wrapped with explicit ID mapping
        base = faiss.IndexFlatIP(self.dim)
        return faiss.IndexIDMap2(base)

    @property
    def backend_name(self) -> str:
        return "faiss" if self._faiss is not None else "numpy"

    @property
    def size(self) -> int:
        if self._faiss is not None and self._index is not None:
            return int(self._index.ntotal)  # type: ignore[attr-defined]
        return len(self._np_ids)

    def add(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        """Add L2-normalized float32 vectors with explicit integer IDs."""
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        id_arr = np.ascontiguousarray(ids, dtype=np.int64)
        if vecs.size == 0:
            return
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of shape (N, {self.dim}), got {vecs.shape}")
        if len(id_arr) != len(vecs):
            raise ValueError("Length of ids must match number of vectors")

        if self._faiss is not None and self._index is not None:
            self._index.add_with_ids(vecs, id_arr)  # type: ignore[attr-defined]
        else:
            self._np_vectors = (
                np.vstack([self._np_vectors, vecs]) if self._np_vectors.size > 0 else vecs.copy()
            )
            self._np_ids = (
                np.concatenate([self._np_ids, id_arr]) if self._np_ids.size > 0 else id_arr.copy()
            )

    def search(self, queries: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(scores, ids)` of shape `(Q, K)` for inner-product nearest neighbors."""
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if q.shape[0] == 0 or self.size == 0:
            return (
                np.full((q.shape[0], 0), -1.0, dtype=np.float32),
                np.full((q.shape[0], 0), -1, dtype=np.int64),
            )

        k = min(int(top_k), self.size)

        if self._faiss is not None and self._index is not None:
            scores, ids = self._index.search(q, k)  # type: ignore[attr-defined]
            return scores.astype(np.float32), ids.astype(np.int64)

        # Exact NumPy fallback
        sims = q @ self._np_vectors.T  # shape (Q, N)
        if k < sims.shape[1]:
            top_idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
            row_idx = np.arange(sims.shape[0])[:, None]
            top_scores = sims[row_idx, top_idx]
            order = np.argsort(-top_scores, axis=1)
            sorted_idx = top_idx[row_idx, order]
            sorted_scores = top_scores[row_idx, order]
        else:
            sorted_idx = np.argsort(-sims, axis=1)
            row_idx = np.arange(sims.shape[0])[:, None]
            sorted_scores = sims[row_idx, sorted_idx]

        return sorted_scores.astype(np.float32), self._np_ids[sorted_idx].astype(np.int64)

    def save(self, path: str | Path) -> None:
        """Persist index to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if self._faiss is not None and self._index is not None:
            self._faiss.write_index(self._index, str(target))  # type: ignore[attr-defined]
        else:
            np.savez_compressed(
                target.with_suffix(".npz"),
                vectors=self._np_vectors,
                ids=self._np_ids,
                dim=np.array([self.dim], dtype=np.int64),
            )

    @classmethod
    def load(cls, path: str | Path, *, dim: int, index_type: str = "flat") -> VectorIndex:
        """Load persisted index from disk, or return an empty index if not present."""
        target = Path(path)
        wrapper = cls(dim=dim, index_type=index_type)

        if wrapper._faiss is not None and target.exists():
            wrapper._index = wrapper._faiss.read_index(str(target))  # type: ignore[attr-defined]
            return wrapper

        npz_path = target.with_suffix(".npz")
        if npz_path.exists():
            with np.load(npz_path) as data:
                vecs = data["vectors"].astype(np.float32)
                ids = data["ids"].astype(np.int64)
            if vecs.size > 0:
                wrapper.add(vecs, ids)
        return wrapper
