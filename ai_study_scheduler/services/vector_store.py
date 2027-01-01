"""Local FAISS vector store for RAG over uploaded study materials."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import faiss
import numpy as np

from config.settings import settings
from services.pdf_processor import DocumentChunk


class LocalEmbedder:
    """Sentence-transformers embedder with deterministic hash fallback when offline."""

    def __init__(self, model_name: str | None = None, dim: int = 384) -> None:
        self.model_name = model_name or settings.embedding_model
        self.dim = dim
        self._model = None
        self._use_fallback = False

    def _load(self) -> None:
        if self._model is not None or self._use_fallback:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, local_files_only=False)
            sample = self._model.encode(["test"], normalize_embeddings=True)
            self.dim = int(sample.shape[1])
        except Exception:
            self._use_fallback = True

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        self._load()
        if not self._use_fallback and self._model is not None:
            vecs = self._model.encode(texts, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)
        return self._hash_encode(texts)

    def _hash_encode(self, texts: list[str]) -> np.ndarray:
        """Deterministic bag-of-words hashing projection for offline/test environments."""
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                mat[row_idx, bucket] += sign
            norm = np.linalg.norm(mat[row_idx])
            if norm > 0:
                mat[row_idx] /= norm
        return mat


class LocalVectorStore:
    """Persistent FAISS IndexFlatIP + JSONL metadata store."""

    def __init__(
        self, vector_dir: Path | None = None, embedder: LocalEmbedder | None = None
    ) -> None:
        self.vector_dir = vector_dir or settings.vector_dir
        self.vector_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.vector_dir / "study_materials.faiss"
        self.meta_path = self.vector_dir / "study_chunks.jsonl"
        self.embedder = embedder or LocalEmbedder()
        self.metadata: list[dict] = []
        self.index: faiss.IndexFlatIP | None = None
        self._load()

    def _load(self) -> None:
        if self.meta_path.exists():
            lines = self.meta_path.read_text(encoding="utf-8").splitlines()
            self.metadata = [json.loads(line) for line in lines if line.strip()]
        else:
            self.metadata = []

        if self.index_path.exists() and self.metadata:
            self.index = faiss.read_index(str(self.index_path))
        else:
            self.index = None

    def _persist(self) -> None:
        with open(self.meta_path, "w", encoding="utf-8") as fh:
            for item in self.metadata:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
        elif self.index_path.exists():
            self.index_path.unlink()

    def add_chunks(self, chunks: list[DocumentChunk]) -> int:
        """Index new DocumentChunks and persist to disk."""
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(texts)
        if self.index is None or self.index.d != embeddings.shape[1]:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])
            if self.metadata:
                # Re-embed existing metadata if dimension changed
                old_vecs = self.embedder.encode([m["text"] for m in self.metadata])
                if len(old_vecs) > 0:
                    self.index.add(old_vecs)

        self.index.add(embeddings)
        for c in chunks:
            self.metadata.append(
                {
                    "chunk_id": c.chunk_id,
                    "material_id": c.material_id,
                    "subject_id": c.subject_id,
                    "filename": c.filename,
                    "page_number": c.page_number,
                    "text": c.text,
                }
            )
        self._persist()
        return len(chunks)

    def delete_material(self, material_id: str) -> None:
        """Remove all chunks belonging to a material and rebuild the FAISS index."""
        self.delete_materials({material_id})

    def delete_materials(self, material_ids: set[str]) -> None:
        """Remove chunks for several materials with one index rebuild."""
        if not material_ids:
            return
        remaining = [m for m in self.metadata if m["material_id"] not in material_ids]
        if len(remaining) == len(self.metadata):
            return
        self.metadata = remaining
        if not remaining:
            self.index = None
            self._persist()
            return
        vecs = self.embedder.encode([m["text"] for m in remaining])
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self._persist()

    def search(
        self, query: str, top_k: int = 5, material_ids: set[str] | None = None
    ) -> list[dict]:
        """Return top-k matching chunks with similarity scores."""
        if self.index is None or not self.metadata:
            return []
        q_vec = self.embedder.encode([query])
        if q_vec.shape[1] != self.index.d:
            return []
        fetch_k = min(len(self.metadata), max(top_k * 3, top_k))
        scores, indices = self.index.search(q_vec, fetch_k)
        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.metadata):
                continue
            item = self.metadata[idx]
            if material_ids and item["material_id"] not in material_ids:
                continue
            results.append({"score": float(score), **item})
            if len(results) >= top_k:
                break
        return results
