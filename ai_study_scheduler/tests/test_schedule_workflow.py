"""Tests for the schedule generation workflow with a mocked LLM."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from db.repository import StudyRepository
from models.schemas import StudentProfile, Subject
from workflows.graphs import build_scheduling_graph


class MockLLMClient:
    """Mocked LLM client to avoid external network calls in tests."""

    def invoke_structured(self, system_prompt, user_prompt, schema):
        raise RuntimeError("Force deterministic fallback in unit test")

    def invoke_text(self, system_prompt, user_prompt):
        return "Mocked LLM response [notes.pdf, p. 1]."


def test_langgraph_schedule_workflow(tmp_path: Path) -> None:
    repo = StudyRepository(db_path=tmp_path / "wf.db")
    student = repo.save_student(StudentProfile(id="stu_wf", name="Bob"))
    dl = (date.today() + timedelta(days=6)).isoformat()
    repo.save_subject(
        Subject(id="subj_wf", student_id=student.id, name="Databases", deadline=dl, priority=4)
    )

    sched_graph = build_scheduling_graph(repo=repo, llm_client=MockLLMClient())
    res = sched_graph.invoke({"student_id": student.id, "persist_schedule": True})
    assert res["validation_passed"] is True
    assert res["persisted"] is True
    assert len(repo.list_tasks(student.id)) >= 1
    sessions = repo.list_sessions(student.id)
    assert len(sessions) >= 1
