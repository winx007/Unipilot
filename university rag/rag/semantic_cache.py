"""Semantic answer cache — the cheapest layer in the pipeline.

Near-duplicate queries (cosine >= CACHE_THRESHOLD, same role, within TTL)
return the cached answer without any retrieval or LLM cost.
Persistent (JSONL) so the cache survives across CLI runs.
"""
import json
import os
import time

from . import config
from .retrieval import embed

CACHE_FILE = os.path.join(config.LOG_DIR, "semantic_cache.jsonl")


class SemanticCache:
    def __init__(self):
        self.entries: list[dict] = []
        self.hits = 0
        if os.path.exists(CACHE_FILE):
            for line in open(CACHE_FILE, encoding="utf-8"):
                try:
                    rec = json.loads(line)
                    # model-aware: discard entries cached under a different
                    # embedding model (switching RAG_EMBEDDING_MODEL in .env)
                    if rec.get("model") not in (None, config.EMBEDDING_MODEL):
                        continue
                    import numpy as np
                    rec["vec"] = np.asarray(rec["vec"], dtype="float32")
                    self.entries.append(rec)
                except Exception:
                    pass

    def get(self, query: str, role: str) -> str | None:
        q = embed(query)[0]
        now = time.time()
        best = (0.0, None)
        for e in self.entries:
            if e["role"] != role or now - e["ts"] > config.CACHE_TTL_SECONDS:
                continue
            s = float(e["vec"] @ q)
            if s > best[0]:
                best = (s, e)
        if best[1] is not None and best[0] >= config.CACHE_THRESHOLD:
            self.hits += 1
            return best[1]["answer"]
        return None

    def put(self, query: str, role: str, answer: str):
        import numpy as np
        rec = {"vec": np.asarray(embed(query)[0], dtype="float32").tolist(),
               "role": role, "answer": answer, "ts": time.time(),
               "model": config.EMBEDDING_MODEL}
        self.entries.append(rec)
        if len(self.entries) > config.CACHE_MAX_ENTRIES:
            self.entries = self.entries[-config.CACHE_MAX_ENTRIES:]
        os.makedirs(config.LOG_DIR, exist_ok=True)
        with open(CACHE_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def stats(self) -> dict:
        return {"entries": len(self.entries), "hits": self.hits}

    def reset(self):
        """Clear the persistent cache (used by evals for clean pipeline runs)."""
        self.entries = []
        self.hits = 0
        if os.path.exists(CACHE_FILE):
            os.remove(CACHE_FILE)


cache = SemanticCache()
