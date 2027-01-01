"""Typed LangGraph workflow states."""

from __future__ import annotations

from typing import Any, TypedDict

from models.schemas import (
    Material,
    StudentProfile,
    StudySession,
    StudyTask,
    Subject,
    SummarySections,
)


class MaterialWorkflowState(TypedDict, total=False):
    student_id: str
    material: Material
    file_path: str
    pages: list[dict[str, Any]]
    chunks: list[Any]
    topics: list[str]
    summary_sections: SummarySections
    summary_markdown: str
    summary_html: str
    summary_path: str
    indexed_count: int
    error: str | None


class SchedulingWorkflowState(TypedDict, total=False):
    student_id: str
    student: StudentProfile
    subjects: list[Subject]
    materials: list[Material]
    tasks: list[StudyTask]
    existing_sessions: list[StudySession]
    available_minutes_total: int
    workload_minutes_total: int
    proposed_sessions: list[StudySession]
    validation_passed: bool
    validation_errors: list[str]
    warnings: list[str]
    persist_schedule: bool
    persisted: bool
    error: str | None
