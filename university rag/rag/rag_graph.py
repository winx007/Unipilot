"""LangGraph RAG workflow:
    start -> guard -> cache -> retrieve -> (refuse | answer) -> verify -> end

One embedding model powers retrieval AND the semantic cache (cheap + fast).
The LLM is called only when the cache misses AND retrieval has signal.
"""
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import auth, config, guardrails, llm, retrieval
from .semantic_cache import cache


class State(TypedDict, total=False):
    query: str
    role: str
    token: str
    started: float
    chunks: list
    chunks_allowed: set
    top_score: float
    cached: bool
    answer: str
    reason: str
    usage: dict
    timings: dict


def n_guard(state: State):
    """Reject injection / PII / role-violation queries before anything else."""
    allowed = (set().union(*config.ROLE_ALLOWED.values()) if state["role"] == "shared"
               else auth.allowed_categories(state["role"]))
    reason = guardrails.check_input(state["query"], state["role"])
    t = {"guard_ms": int((time.time() - state["started"]) * 1000)}
    if reason:
        state.update(reason=reason, answer=config.REFUSAL_MESSAGE, cached=False,
                     chunks=[], usage={}, timings=t)
        return state
    state.update(chunks_allowed=allowed, timings=t)
    return state


def route_guard(state: State):
    return "refuse" if state.get("reason") else "cache"


def n_cache(state: State):
    hit = cache.get(state["query"], state["role"])
    state["cached"] = hit is not None
    if hit is not None:
        state["answer"] = hit
        state.setdefault("timings", {})["cache_ms"] = 0
        return state
    state.setdefault("timings", {})["cache_ms"] = int((time.time() - state["started"]) * 1000)
    return state


def route_cache(state: State):
    return "done" if state["cached"] else "retrieve"


def n_retrieve(state: State):
    allowed = state.get("chunks_allowed")
    hits = retrieval.retrieve(state["query"], k=config.TOP_K, allowed=allowed)
    state["chunks"] = [h["chunk"] for h in hits]
    state["top_score"] = hits[0]["score"] if hits else 0.0
    state.setdefault("timings", {})["retrieve_ms"] = int((time.time() - state["started"]) * 1000)
    return state


def route_retrieve(state: State):
    # grounded only if we actually retrieved something above the noise floor
    return "answer" if state.get("top_score", 0.0) >= config.MIN_SCORE else "refuse"


def n_refuse(state: State):
    state["answer"] = config.REFUSAL_MESSAGE
    state["reason"] = state.get("reason") or "no relevant context (retrieval gate)"
    return state


def n_answer(state: State):
    sysp = guardrails.build_system_prompt(state["chunks"])
    text, usage = llm.ask([
        {"role": "system", "content": sysp},
        {"role": "user", "content": state["query"]},
    ])
    # deterministic citation block: appended from the retrieved chunks so
    # answers are always traceable to their source URLs
    seen, srcs = set(), []
    for c in state["chunks"]:
        key = f"{c['filename']} ({c['source_url']})"
        if key not in seen:
            seen.add(key)
            srcs.append(key)
    full = text.strip()
    if config.REFUSAL_MESSAGE in full or "Sources:" in full:
        state["answer"] = full
    elif srcs:
        state["answer"] = full + "\n\nSources:\n" + "\n".join(f"- {s}" for s in srcs)
    else:
        state["answer"] = full
    state["usage"] = usage
    state.setdefault("timings", {})["llm_ms"] = int((time.time() - state["started"]) * 1000)
    return state


def n_verify(state: State):
    """Output guardrail: force the refusal line if the model drifted."""
    reason = guardrails.check_output(state["answer"])
    state["answer"] = guardrails.finalize(state["answer"], reason)
    if reason:
        state["reason"] = f"output guardrail: {reason}"
    if not state["cached"]:
        # cache only grounded, cited answers (not refusals)
        if config.REFUSAL_MESSAGE not in state["answer"] and "Sources:" in state["answer"]:
            cache.put(state["query"], state["role"], state["answer"])
    return state


def build_graph():
    g = StateGraph(State)
    g.add_node("guard", n_guard)
    g.add_node("cache", n_cache)
    g.add_node("retrieve", n_retrieve)
    g.add_node("refuse", n_refuse)
    g.add_node("answer", n_answer)
    g.add_node("verify", n_verify)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", route_guard, {"refuse": "refuse", "cache": "cache"})
    g.add_conditional_edges("cache", route_cache, {"done": END, "retrieve": "retrieve"})
    g.add_conditional_edges("retrieve", route_retrieve, {"answer": "answer", "refuse": "refuse"})
    g.add_edge("refuse", END)
    g.add_edge("answer", "verify")
    g.add_edge("verify", END)
    return g.compile()


GRAPH = build_graph()


def run(query: str, role: str = config.DEFAULT_ROLE, token: str | None = None) -> dict:
    """Execute the pipeline; return {answer, chunks, reason, cached, usage, timings}."""
    if token:
        claims = auth.verify_token(token)
        role = claims["role"]
    started = time.time()
    out = GRAPH.invoke({"query": query, "role": role, "token": token, "started": started})
    out.setdefault("timings", {})["total_ms"] = int((time.time() - started) * 1000)
    out.pop("chunks_allowed", None)
    out.pop("top_score", None)
    out["role"] = role
    out["query"] = query
    return out
