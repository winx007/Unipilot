"""RAG service for plain-language Q&A over uploaded student study materials."""

from __future__ import annotations

import re
import unicodedata

from services.llm_client import LLMClient, default_llm_client
from services.vector_store import LocalVectorStore


def _clean_passage(text: str, filename: str = "") -> str:
    """Turn extracted PDF line fragments into readable text without page furniture."""
    normalized = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    lines = [" ".join(line.split()).strip() for line in normalized.splitlines()]
    lines = [line for line in lines if line]
    title = re.sub(r"[_\s]+", " ", filename.rsplit(".", 1)[0]).strip().casefold()
    if lines and title and lines[0].casefold() == title:
        lines.pop(0)
    if len(lines) > 1 and re.fullmatch(r"\d+", lines[1]) and len(lines[0]) <= 80:
        lines = lines[2:]

    cleaned: list[str] = []
    for line in lines:
        if re.fullmatch(r"(?:page\s*)?\d+(?:\s*/\s*\d+)?", line, re.IGNORECASE):
            continue
        if re.match(r"^figure\s+\d+\s*[.:]", line, re.IGNORECASE):
            continue
        line = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", line)
        if title and line.casefold() == title:
            continue
        cleaned.append(line)

    paragraphs: list[str] = []
    current: list[str] = []
    for line in cleaned:
        bullet = re.match(r"^(?:[•●▪*-])\s*(.*)$", line)
        words = re.findall(r"[A-Za-z][A-Za-z'-]*", line)
        title_case = sum(word[0].isupper() for word in words) / len(words) if words else 0
        heading = (
            len(line) <= 90
            and len(words) <= 10
            and not line.endswith((".", "?", "!", ";", ","))
            and (line.isupper() or title_case >= 0.55)
        )
        if heading:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            paragraphs.append(line)
        elif bullet:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            paragraphs.append(f"• {bullet.group(1).strip()}")
        else:
            if current and current[-1].endswith("-") and line[:1].islower():
                current[-1] = current[-1][:-1] + line
            else:
                current.append(line)
    if current:
        paragraphs.append(" ".join(current))
    return "\n\n".join(paragraph for paragraph in paragraphs if paragraph.strip())


def _deduplicate_context(hits: list[dict]) -> str:
    blocks: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        passage = _clean_passage(hit.get("text", ""), hit.get("filename", ""))
        unique_lines = []
        for line in passage.splitlines():
            key = " ".join(line.casefold().split())
            if key and key not in seen:
                seen.add(key)
                unique_lines.append(line)
        if unique_lines:
            blocks.append("\n".join(unique_lines))
    return "\n\n".join(blocks)


class RagService:
    """Retrieves relevant chunks from FAISS and explains them without page citations."""

    def __init__(
        self,
        vector_store: LocalVectorStore | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.vector_store = vector_store or LocalVectorStore()
        self.llm_client = llm_client or default_llm_client

    def answer_question(
        self,
        question: str,
        top_k: int = 5,
        material_ids: set[str] | None = None,
    ) -> dict:
        hits = self.vector_store.search(question, top_k=top_k, material_ids=material_ids)
        if not hits:
            return {
                "answer": (
                    "I could not find any indexed study material matching your question. "
                    "Please upload and process a PDF in Study Materials first."
                ),
                "sources": [],
                "used_llm": False,
            }

        context = _deduplicate_context(hits)
        system_prompt = (
            "You are a patient AI Study Assistant. Use the uploaded study material to identify "
            "the course topic, scope, terminology, and level the student is learning. You may use "
            "your general knowledge to explain that material clearly, define prerequisites, add "
            "simple analogies, and give helpful examples. Make clear when a useful explanation or "
            "example is extra background rather than a claim made by the uploaded material. Do not "
            "contradict the material silently or invent document-specific facts. Explain in simple, "
            "direct wording, address every part of the question, and explain steps or formulas when "
            "relevant. Do not include page, slide, filename, citation, or source-location references. "
            "If the question asks what the document specifically says and the excerpts do not show it, "
            "say so."
        )
        user_prompt = f"Course material for topic and teaching context:\n{context}\n\nStudent Question: {question}"

        used_llm = False
        try:
            answer = self.llm_client.invoke_text(system_prompt, user_prompt)
            used_llm = True
        except Exception:
            # Keep the relevant material readable even when the configured answer model is offline.
            answer = _clean_passage(hits[0].get("text", ""), hits[0].get("filename", ""))
            if not answer:
                answer = "I couldn’t find readable text in the matching study material."

        seen: set[tuple[str, int]] = set()
        sources: list[dict] = []
        for h in hits:
            key = (h["filename"], int(h["page_number"]))
            if key not in seen:
                seen.add(key)
                sources.append(
                    {
                        "filename": h["filename"],
                        "page_number": int(h["page_number"]),
                        "score": round(h["score"], 3),
                        "snippet": h["text"][:220] + ("..." if len(h["text"]) > 220 else ""),
                    }
                )
        return {"answer": answer, "sources": sources, "used_llm": used_llm}
