"""Persistent in-memory wrapper for the PAF-IAST University RAG system."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

from backend_config import UNIVERSITY_RAG_DIR


class UniversityRagService:
    """Preloads FAISS index, metadata, SentenceTransformer, and embed cache at startup."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.loaded = False
        self.load_time_ms: float = 0.0
        self._rag_pkg: dict[str, Any] = {}

    def load(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            t0 = time.perf_counter()
            rag_dir_str = str(UNIVERSITY_RAG_DIR)
            if rag_dir_str not in sys.path:
                sys.path.insert(0, rag_dir_str)

            from rag import auth, config, observability, rag_graph, retrieval

            # Preload FAISS index, metadata, SentenceTransformer, and _embed_cache_384.npz
            retrieval._load()
            self._rag_pkg = {
                "auth": auth,
                "config": config,
                "observability": observability,
                "rag_graph": rag_graph,
                "retrieval": retrieval,
            }
            self.load_time_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.loaded = True

    def ask(self, query: str) -> dict[str, Any]:
        if not self.loaded:
            self.load()
        t0 = time.perf_counter()
        rag_graph = self._rag_pkg["rag_graph"]
        config = self._rag_pkg["config"]
        observability = self._rag_pkg["observability"]

        out = rag_graph.run(query, role="shared")
        observability.log_event(
            {
                "query": query[:160],
                "cached": out.get("cached", False),
                "refused": out.get("reason") is not None
                or config.REFUSAL_MESSAGE in out.get("answer", ""),
                "reason": out.get("reason"),
                "n_chunks": len(out.get("chunks", [])),
                "usage": out.get("usage", {}),
                "timings": out.get("timings", {}),
            }
        )
        chunks = [
            {
                "filename": c.get("filename", ""),
                "pages": c.get("pages", ""),
                "category": c.get("category", ""),
                "source_url": c.get("source_url", ""),
                "text": c.get("text", "")[:260],
            }
            for c in (out.get("chunks") or [])
        ]
        return {
            "query": query,
            "answer": (out.get("answer") or "").strip(),
            "cached": bool(out.get("cached", False)),
            "reason": out.get("reason"),
            "chunks": chunks,
            "usage": out.get("usage", {}),
            "timings": out.get("timings", {}),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def issue_token(self, user_id: str = "local-user", role: str = "student") -> str:
        if not self.loaded:
            self.load()
        return self._rag_pkg["auth"].issue_token(user_id, role)

    def stats(self) -> dict[str, Any]:
        if not self.loaded:
            self.load()
        return self._rag_pkg["observability"].summarize()


university_rag_service = UniversityRagService()
