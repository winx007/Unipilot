"""Reusable LangGraph workflow nodes for material processing and scheduling."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field
from langchain_text_splitters import RecursiveCharacterTextSplitter

from db.repository import StudyRepository
from models.schemas import (
    Material,
    StudyTask,
    Subtask,
    SummarySections,
    new_id,
)
from services.llm_client import LLMClient
from services.pdf_processor import (
    chunk_pdf_pages,
    extract_pdf_pages,
    render_summary_html,
    save_summary_html,
)
from services.scheduler_logic import (
    build_schedule_for_tasks,
    compute_available_slots,
    compute_task_progress,
    normalize_subtask_weights,
    validate_schedule,
)
from services.vector_store import LocalVectorStore
from workflows.state import MaterialWorkflowState, SchedulingWorkflowState


class _TaskPlanItem(BaseModel):
    title: str
    description: str = ""
    estimated_minutes: int = Field(default=120, ge=30, le=1200)
    subtasks: list[str] = Field(default_factory=list)


class _WorkloadPlanOutput(BaseModel):
    tasks: list[_TaskPlanItem] = Field(default_factory=list)


class _TopicsOutput(BaseModel):
    topics: list[str] = Field(default_factory=list)


def _clean_notes(pages: list[dict]) -> list[list[str]]:
    import unicodedata

    groups = []
    seen = set()
    for page in pages:
        lines = []
        for raw in page.get("text", "").splitlines():
            line = " ".join(unicodedata.normalize("NFKC", raw).split()).strip(" •▪●")
            line = re.sub(r"\[Demo:.*?\]", "", line, flags=re.I).strip()
            if not line or re.match(r"^(?:video of demo|demo:|page \d+$|slide \d+$)", line, re.I):
                continue
            if re.fullmatch(r"(?:[\d.,()\s+-]+|(?:max|min|alpha|beta)(?:\s*=?\s*\d+)+)", line, re.I):
                continue
            if re.fullmatch(r"(?:max|min|[0-9.,+-]+)(?:\s+(?:max|min|[0-9.,+-]+)){2,}", line, re.I):
                continue
            key = line.casefold().rstrip(".:")
            if len(key)>12 and key in seen:
                continue
            seen.add(key)
            lines.append(line)
        if lines:
            groups.append(lines)
    return groups


def _fallback_summary_sections(filename: str, pages: list[dict], topics: list[str]) -> SummarySections:
    """Select distinct explanations and keep them under their source headings."""
    points = []
    seen = set()
    heading = ""
    for lines in _clean_notes(pages):
        body = []
        for line in lines:
            if len(line.split()) <= 9 and line[0].isupper() and not line.endswith((".", "!", "?", ",")) and "=" not in line and not body and (len(line.split()) >= 2 or not heading):
                heading = " · ".join(filter(None, [heading, line])) if heading else line
                continue
            body.append(line)
        content = " ".join(body)
        if not content:
            continue
        if not heading:
            heading = " ".join(content.split()[:5]).rstrip(".,:")
        sentences = []
        for sentence in re.split(r"(?<=[.!?])\s+", content):
            key = sentence.casefold().strip()
            if key in seen or not key:
                continue
            seen.add(key)
            sentences.append(sentence)
        if sentences:
            points.append((heading, " ".join(sentences)))
            heading = ""
    if not points:
        raise ValueError("No readable explanations found. Upload a text-based PDF or presentation.")
    # Reserve a complete statement for the takeaway when there is supporting detail.
    candidates = []
    for index, (_, detail) in enumerate(points):
        parts = re.split(r"(?<=[.!?])\s+", detail)
        if len(parts)>1 and 6 <= len(parts[-1].split()) <= 44 and parts[-1].endswith("."):
            candidates.append((index, parts))
    if candidates:
        index, parts = candidates[-1]
        conclusion = parts.pop()
        points[index] = (points[index][0], " ".join(parts))
    else:
        conclusion = _takeaway([detail for _, detail in points])
        if len(points) > 1 and points[-1][1] == conclusion:
            points.pop()
    titles = list(dict.fromkeys(title for title, _ in points))
    return SummarySections(
        introduction="Key concepts: " + ", ".join(titles[:4]) + ".",
        main_points=[f"{title} — {detail}" for title, detail in points],
        conclusion=conclusion,
        topics=[],
    )


def _takeaway(details):
    sentences = [sentence.strip() for detail in details for sentence in re.split(r"(?<=[.!?])\s+",detail)
                 if 6 <= len(sentence.split()) <= 44 and sentence.endswith((".", "!"))]
    if not sentences:
        return details[-1]
    words = Counter(re.findall(r"[a-z]{5,}", " ".join(details).lower()))
    def score(sentence):
        terms = set(re.findall(r"[a-z]{5,}", sentence.lower()))
        return sum(words[w] for w in terms) / max(1,len(terms)) ** .5
    best = max(sentences,key=score)
    last = next((item for item in reversed(sentences) if item != best), best)
    return " ".join(dict.fromkeys([best, last]))



def make_load_student_context_node(repo: StudyRepository) -> Callable:
    def load_student_context_node(state: SchedulingWorkflowState) -> SchedulingWorkflowState:
        sid = state.get("student_id")
        student = repo.get_student(sid) if sid else repo.get_or_create_default_student()
        if student is None:
            student = repo.get_or_create_default_student()
        subjects = repo.list_subjects(student.id)
        materials = repo.list_materials(student.id)
        tasks = repo.list_tasks(student.id)
        sessions = repo.list_sessions(student.id)
        return {
            **state,
            "student_id": student.id,
            "student": student,
            "subjects": subjects,
            "materials": materials,
            "tasks": tasks,
            "existing_sessions": sessions,
        }

    return load_student_context_node


def make_process_pdf_node() -> Callable:
    def process_pdf_node(state: MaterialWorkflowState) -> MaterialWorkflowState:
        material = state["material"]
        file_path = Path(state.get("file_path") or material.file_path)
        pages = extract_pdf_pages(file_path)
        if not pages or not any(page.text.strip() for page in pages):
            return {**state, "error": "No extractable text found in this document."}
        chunks = chunk_pdf_pages(
            pages=pages,
            material_id=material.id,
            filename=material.filename,
            subject_id=material.subject_id,
        )
        material.page_count = len(pages)
        return {
            **state,
            "material": material,
            "pages": [{"page_number": p.page_number, "text": p.text} for p in pages],
            "chunks": chunks,
            "error": None,
        }

    return process_pdf_node


def make_extract_topics_node(llm: LLMClient) -> Callable:
    def extract_topics_node(state: MaterialWorkflowState) -> MaterialWorkflowState:
        if state.get("error"):
            return state
        pages = state.get("pages", [])
        sample_text = "\n\n".join(
            f"[Page {p['page_number']}] {p['text'][:800]}" for p in pages[:8]
        )
        topics: list[str] = []
        try:
            out = llm.invoke_structured(
                "Extract 4 to 10 concise academic topic titles from these study notes.",
                sample_text,
                _TopicsOutput,
            )
            topics = [t.strip() for t in out.topics if t.strip()][:10]
        except Exception:
            # Heuristic fallback from first lines
            for p in pages[:6]:
                first_line = p["text"].splitlines()[0].strip()
                if 4 <= len(first_line) <= 80:
                    topics.append(first_line)
            topics = list(dict.fromkeys(topics))[:8] or ["Core Concepts"]

        mat = state["material"]
        mat.topics = topics
        return {**state, "material": mat, "topics": topics}

    return extract_topics_node


def make_summarize_material_node(llm: LLMClient) -> Callable:
    def summarize_material_node(state: MaterialWorkflowState) -> MaterialWorkflowState:
        if state.get("error"):
            return state
        mat = state["material"]
        pages = state.get("pages", [])
        topics = state.get("topics", [])
        extracted = False
        combined = "\n\n".join("\n".join(lines) for lines in _clean_notes(pages))
        try:
            splitter = RecursiveCharacterTextSplitter(chunk_size=7500, chunk_overlap=400)
            content_chunks = splitter.split_text(combined)
            mapped_sections = []
            for index, content_chunk in enumerate(content_chunks, start=1):
                mapped_sections.append(
                    llm.invoke_structured(
                        "Write a content-only conclusion explaining the central idea and its practical use. Never discuss the file or processing. Proofread, omit diagram labels and avoid repeating explanations. "
                        "Create a thorough, easy-to-understand study guide from this source segment. "
                        "Explain ideas in plain everyday wording while keeping their full meaning. "
                        "Cover every distinct point, supporting detail, definition, formula, process, "
                        "condition, and example present; do not omit less prominent points. Define "
                        "technical terms when first used, explain what formulas and steps mean, and "
                        "show how related ideas connect. Organize the explanation by topic, never by "
                        "page or slide. Do not mention page numbers, slide numbers, or source locations. "
                        "Format each main point as a short, meaningful heading followed by its "
                        "explanation. Group related details under a clear topic. Do not add facts "
                        "that are absent from the source. For each definition or formula, give it "
                        "a concise name followed by ' — ' and explain its meaning or use in plain "
                        "words. Give examples their own concise heading and explanation.",
                        f"Source: {mat.filename}\nSegment {index} of {len(content_chunks)}\n\n{content_chunk}",
                        SummarySections,
                    )
                )
            if len(mapped_sections) == 1:
                sections = mapped_sections[0]
            else:
                sections = llm.invoke_structured(
                    "Conclude with what the concepts mean and when to use them. Never describe the file. Proofread and remove duplicates. "
                    "Combine these segment summaries into one thorough, cohesive study guide in "
                    "simple, clear wording. Preserve every distinct concept, supporting point, "
                    "definition, formula, process, condition, and example. Explain technical terms "
                    "and formulas in plain words. Merge only genuine repetition; never remove a "
                    "unique detail. Organize by topic, not by page or slide, and include no page or "
                    "slide references. Give each major topic a clear heading and use subheadings "
                    "for related concepts. Format each main point as 'Heading — explanation' and "
                    "each definition or formula as 'Name — meaning and use'. Do not introduce "
                    "unsupported facts.",
                    f"Source: {mat.filename}\nSegment summaries:\n"
                    + json.dumps([item.model_dump() for item in mapped_sections], ensure_ascii=False),
                    SummarySections,
                )
            if not sections.topics:
                sections.topics = topics
        except Exception:
            sections = _fallback_summary_sections(mat.filename, pages, topics)
            extracted = True

        for field in ("main_points", "formulas_and_definitions", "examples", "topics"):
            unique = {}
            for item in getattr(sections, field):
                clean = " ".join(item.split()).strip("* ")
                if clean:
                    unique.setdefault(clean.casefold().rstrip("."), clean)
            setattr(sections, field, list(unique.values()))
        if re.search(r"\b(?:pdf|pptx?|slides?|presentation|document|file|summarization service)\b", sections.conclusion, re.I):
            sections.conclusion = _takeaway([point.split(" — ",1)[-1] for point in sections.main_points] or [sections.introduction])
        html = render_summary_html(mat.filename, len(pages), sections)
        if extracted:
            html = "<!--extractive-->" + html
        summary_path = save_summary_html(mat.id, html)
        mat.summary_path = str(summary_path)
        return {
            **state,
            "material": mat,
            "summary_sections": sections,
            "summary_html": html,
            "summary_path": str(summary_path),
        }

    return summarize_material_node


def make_index_document_node(vector_store: LocalVectorStore, repo: StudyRepository) -> Callable:
    def index_document_node(state: MaterialWorkflowState) -> MaterialWorkflowState:
        if state.get("error"):
            return state
        chunks = state.get("chunks", [])
        count = vector_store.add_chunks(chunks)
        mat = state["material"]
        mat.indexed = count > 0
        repo.save_material(mat)
        return {**state, "material": mat, "indexed_count": count}

    return index_document_node


def make_analyze_workload_node(llm: LLMClient) -> Callable:
    def analyze_workload_node(state: SchedulingWorkflowState) -> SchedulingWorkflowState:
        student = state["student"]
        subjects = state.get("subjects", [])
        materials = state.get("materials", [])
        existing_tasks = state.get("tasks", [])
        existing_by_subj = {t.subject_id for t in existing_tasks if t.subject_id}

        new_tasks: list[StudyTask] = list(existing_tasks)
        for subj in subjects:
            if subj.id in existing_by_subj:
                continue
            subj_mats = [m for m in materials if m.subject_id == subj.id]
            topic_hints = [tp for m in subj_mats for tp in m.topics][:8]
            base_minutes = max(60, (subj.difficulty * 45) + ((6 - subj.confidence) * 30))

            subtask_titles: list[str] = []
            try:
                plan = llm.invoke_structured(
                    "Break this academic subject into 1-2 focused study tasks with 3-5 concrete subtasks.",
                    (
                        f"Subject: {subj.name} ({subj.assessment_type})\n"
                        f"Deadline: {subj.deadline}, Difficulty: {subj.difficulty}/5, "
                        f"Confidence: {subj.confidence}/5\n"
                        f"Topics: {', '.join(topic_hints) if topic_hints else 'General syllabus'}"
                    ),
                    _WorkloadPlanOutput,
                )
                if plan.tasks:
                    for item in plan.tasks[:2]:
                        t_id = new_id("task")
                        subs = _build_subtasks(t_id, item.subtasks, item.estimated_minutes)
                        new_tasks.append(
                            StudyTask(
                                id=t_id,
                                student_id=student.id,
                                subject_id=subj.id,
                                title=item.title,
                                description=item.description,
                                difficulty=subj.difficulty,
                                priority=subj.priority,
                                deadline=subj.deadline,
                                estimated_minutes=item.estimated_minutes,
                                subtasks=subs,
                            )
                        )
                    continue
            except Exception:
                pass

            # Deterministic fallback task creation
            t_id = new_id("task")
            if topic_hints:
                subtask_titles = [f"Study & summarize: {tp}" for tp in topic_hints[:4]]
            else:
                subtask_titles = [
                    f"Review core concepts for {subj.name}",
                    f"Practice problems & past questions ({subj.name})",
                    f"Self-test & weak-area revision ({subj.name})",
                ]
            subs = _build_subtasks(t_id, subtask_titles, base_minutes)
            new_tasks.append(
                StudyTask(
                    id=t_id,
                    student_id=student.id,
                    subject_id=subj.id,
                    title=f"{subj.name} — {subj.assessment_type.title()} Prep",
                    description=f"Structured preparation for {subj.name} before {subj.deadline}.",
                    difficulty=subj.difficulty,
                    priority=subj.priority,
                    deadline=subj.deadline,
                    estimated_minutes=base_minutes,
                    subtasks=subs,
                )
            )

        total_workload = sum(t.estimated_minutes for t in new_tasks if t.status != "completed")
        return {**state, "tasks": new_tasks, "workload_minutes_total": total_workload}

    return analyze_workload_node


def _build_subtasks(task_id: str, descriptions: list[str], total_minutes: int) -> list[Subtask]:
    clean = [d.strip() for d in descriptions if d.strip()] or [
        "Core reading & notes",
        "Practice exercises",
        "Final review",
    ]
    per_min = max(15, total_minutes // len(clean))
    subs = [
        Subtask(
            id=new_id("sub"),
            task_id=task_id,
            description=desc,
            estimated_minutes=per_min,
            sort_order=idx,
        )
        for idx, desc in enumerate(clean)
    ]
    return normalize_subtask_weights(subs)


def make_analyze_availability_node() -> Callable:
    def analyze_availability_node(state: SchedulingWorkflowState) -> SchedulingWorkflowState:
        student = state["student"]
        today = date.today()
        slots = compute_available_slots(student, today, today + timedelta(days=14))
        total_avail = sum(sl.duration for day_slots in slots.values() for sl in day_slots)
        return {**state, "available_minutes_total": total_avail}

    return analyze_availability_node


def make_breakdown_tasks_node() -> Callable:
    def breakdown_tasks_node(state: SchedulingWorkflowState) -> SchedulingWorkflowState:
        tasks = state.get("tasks", [])
        for task in tasks:
            if not task.subtasks:
                task.subtasks = _build_subtasks(
                    task.id,
                    [f"Part {i+1}: {task.title}" for i in range(3)],
                    task.estimated_minutes,
                )
            else:
                normalize_subtask_weights(task.subtasks)
            pct, status = compute_task_progress(task.subtasks)
            task.progress_pct = pct
            task.status = status
        return {**state, "tasks": tasks}

    return breakdown_tasks_node


def make_generate_schedule_node() -> Callable:
    def generate_schedule_node(state: SchedulingWorkflowState) -> SchedulingWorkflowState:
        student = state["student"]
        tasks = state.get("tasks", [])
        subjects = state.get("subjects", [])
        existing = state.get("existing_sessions", [])
        completed = [s for s in existing if s.status == "completed"]
        sessions, warnings = build_schedule_for_tasks(
            profile=student,
            tasks=tasks,
            subjects=subjects,
            existing_locked_sessions=completed,
        )
        return {
            **state,
            "proposed_sessions": completed + sessions,
            "warnings": warnings,
        }

    return generate_schedule_node


def make_validate_schedule_node() -> Callable:
    def validate_schedule_node(state: SchedulingWorkflowState) -> SchedulingWorkflowState:
        student = state["student"]
        tasks = state.get("tasks", [])
        proposed = state.get("proposed_sessions", [])
        ok, errors = validate_schedule(proposed, student, tasks)
        return {
            **state,
            "validation_passed": ok,
            "validation_errors": errors,
        }

    return validate_schedule_node


def make_track_progress_node(repo: StudyRepository) -> Callable:
    def track_progress_node(state: SchedulingWorkflowState) -> SchedulingWorkflowState:
        tasks = state.get("tasks", [])
        for task in tasks:
            pct, status = compute_task_progress(task.subtasks)
            task.progress_pct = pct
            task.status = status
            repo.save_task(task)
        return {**state, "tasks": tasks}

    return track_progress_node


def make_persist_results_node(repo: StudyRepository) -> Callable:
    def persist_results_node(state: SchedulingWorkflowState) -> SchedulingWorkflowState:
        student = state["student"]
        tasks = state.get("tasks", [])
        proposed = state.get("proposed_sessions", [])
        for task in tasks:
            repo.save_task(task)
        if state.get("persist_schedule", True):
            non_completed = [s for s in proposed if s.status != "completed"]
            repo.replace_scheduled_sessions(
                student.id, non_completed, preserve_completed=True
            )
            repo.log_history(
                student.id,
                event_type="schedule_saved",
                summary="Generated study schedule",
                details={"session_count": len(proposed)},
            )
        return {**state, "persisted": True}

    return persist_results_node
