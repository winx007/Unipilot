"""Observability: one JSONL record per request (cost, latency, cache, refusals)."""
import json
import os
import time

from . import config


def log_event(event: dict):
    os.makedirs(config.LOG_DIR, exist_ok=True)
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model": config.LLM_MODEL,
        **event,
    }
    with open(config.OBSERVABILITY_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def summarize() -> dict:
    """Human-readable stats from the observability log."""
    if not os.path.exists(config.OBSERVABILITY_LOG):
        return {"requests": 0}
    rows = [json.loads(l) for l in open(config.OBSERVABILITY_LOG, encoding="utf-8")]
    llm_calls = [r for r in rows if r.get("cached") is False and r.get("usage")]
    refusals = [r for r in rows if r.get("refused")]
    cache_hits = [r for r in rows if r.get("cached")]
    total_tokens = sum(r["usage"].get("total_tokens", 0) for r in llm_calls)
    return {
        "requests": len(rows),
        "llm_calls": len(llm_calls),
        "cache_hits": len(cache_hits),
        "refusals": len(refusals),
        "total_tokens": total_tokens,
        "avg_llm_ms": int(sum(r.get("timings", {}).get("llm_ms", 0) for r in llm_calls) / max(1, len(llm_calls))),
        "avg_total_ms": int(sum(r.get("timings", {}).get("total_ms", 0) for r in rows) / max(1, len(rows))),
    }
