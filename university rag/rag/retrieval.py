"""Role-scoped retrieval over the prebuilt PAF-IAST FAISS index.

Loads index + metadata once; filters chunks by the caller's allowed
categories so RBAC is enforced at the data level (not just the prompt).
"""
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from . import config

_index = None
_metas = None
_model = None
_all_vectors: np.ndarray | None = None


def _load():
    global _index, _metas, _model, _all_vectors
    if _index is None:
        _index = faiss.read_index(config.INDEX_PATH)
        _metas = [json.loads(l) for l in open(config.META_PATH, encoding="utf-8")]
        try:
            _model = SentenceTransformer(config.EMBEDDING_MODEL)
        except Exception as e:
            raise RuntimeError(
                f"Could not load embedding model '{config.EMBEDDING_MODEL}': {str(e)[:200]} "
                "Check RAG_EMBEDDING_MODEL in .env (it must be a valid Sentence-Transformers model)."
            ) from e
        # guard: embedding model must match the dimension the index was built with
        idx_dim = getattr(_index, "d", getattr(_index, "dim", None))
        emb_dim = _model.get_embedding_dimension()
        if idx_dim and emb_dim != idx_dim:
            raise RuntimeError(
                f"Embedding/model mismatch: '{config.EMBEDDING_MODEL}' produces {emb_dim}-d "
                f"vectors but the FAISS index was built with {idx_dim}-d vectors. "
                "Set RAG_EMBEDDING_MODEL in .env to the model used when the index was built "
                "(check pafiast_vector_db/pafiast_vector_db_manifest.json), or rebuild the "
                "index on Kaggle with the new embedding model."
            )
        # keep corpus vectors on disk so we only encode once — cache is
        # model-aware: switching RAG_EMBEDDING_MODEL in .env re-encodes cleanly
        _cache = os.path.join(config.DB_DIR, f"_embed_cache_{emb_dim}.npz")
        if os.path.exists(_cache):
            data = np.load(_cache, allow_pickle=False)
            if data["model"] == config.EMBEDDING_MODEL:
                _all_vectors = data["vectors"]
        if _all_vectors is None:
            texts = [m["text"] for m in _metas]
            _all_vectors = _model.encode(texts, batch_size=64,
                                         normalize_embeddings=True).astype("float32")
            np.savez(_cache, vectors=_all_vectors, model=config.EMBEDDING_MODEL)
    return _index, _metas, _model, _all_vectors


def embed(query: str) -> np.ndarray:
    _, _, model, _ = _load()
    return model.encode([query], normalize_embeddings=True).astype("float32").reshape(1, -1)


def retrieve(query: str, k: int | None = None, allowed: set[str] | None = None) -> list[dict]:
    """Top-k chunks for query, restricted to `allowed` categories (None = all).

    Returns a list of {chunk, score} sorted by cosine similarity.
    """
    _, metas, _, vectors = _load()
    k = k or config.TOP_K
    if allowed is None:
        idx = np.arange(len(metas))
    else:
        idx = np.array([i for i, m in enumerate(metas) if m["category"] in allowed])
    if len(idx) == 0:
        return []
    q = embed(query)
    sims = vectors[idx] @ q[0]                      # L2-normalized -> cosine
    top = np.argsort(sims)[::-1][: k * 2]          # fetch 2x then filter by score
    out = []
    for rank in top:
        s = float(sims[rank])
        if s < config.MIN_SCORE:
            break
        out.append({"chunk": metas[idx[rank]], "score": s})
        if len(out) == k:
            break
    return out
