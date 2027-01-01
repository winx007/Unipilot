"""Tests for local FAISS RAG indexing and cited Q&A."""

from __future__ import annotations

from pathlib import Path

from services.pdf_processor import DocumentChunk
from services.rag_service import RagService
from services.vector_store import LocalEmbedder, LocalVectorStore


class MockRagLLM:
    def invoke_text(self, system_prompt: str, user_prompt: str) -> str:
        return "Dijkstra's algorithm finds shortest paths [graphs.pdf, p. 3]."


def test_vector_store_and_rag_citations(tmp_path: Path) -> None:
    embedder = LocalEmbedder()
    embedder._use_fallback = True  # Keep unit test fast and offline-safe
    vs = LocalVectorStore(vector_dir=tmp_path / "vec", embedder=embedder)

    chunks = [
        DocumentChunk(
            chunk_id="c1",
            material_id="mat_1",
            subject_id="subj_1",
            filename="graphs.pdf",
            page_number=3,
            text="Dijkstra's algorithm computes shortest paths in graphs with non-negative weights.",
        ),
        DocumentChunk(
            chunk_id="c2",
            material_id="mat_1",
            subject_id="subj_1",
            filename="graphs.pdf",
            page_number=5,
            text="Breadth-first search explores vertices layer by layer.",
        ),
    ]
    assert vs.add_chunks(chunks) == 2

    rag = RagService(vector_store=vs, llm_client=MockRagLLM())
    res = rag.answer_question("What does Dijkstra's algorithm do?")
    assert "Dijkstra" in res["answer"]
    assert res["used_llm"] is True
    assert len(res["sources"]) >= 1
    assert res["sources"][0]["filename"] == "graphs.pdf"

    vs.delete_material("mat_1")
    assert vs.search("Dijkstra") == []
