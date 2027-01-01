"""Core Pydantic domain models for the AI Study Scheduler."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def new_id(prefix: str = "") -> str:
    short = uuid4().hex[:12]
    return f"{prefix}_{short}" if prefix else short


class TimeWindow(BaseModel):
    start: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    end: str = Field(..., pattern=r"^\d{2}:\d{2}$")

    @field_validator("start", "end")
    @classmethod
    def _validate_clock_time(cls, value: str) -> str:
        hour, minute = map(int, value.split(":"))
        if hour > 23 or minute > 59:
            raise ValueError("Time must be between 00:00 and 23:59.")
        return value

    @field_validator("end")
    @classmethod
    def _validate_time_order(cls, value: str, info) -> str:
        start = info.data.get("start")
        if start and value <= start:
            raise ValueError("Availability end time must be later than its start time.")
        return value


class OneTimeWindow(BaseModel):
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    start: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    end: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    label: str = ""


class AcademicCommitment(BaseModel):
    title: str
    day_of_week: Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ]
    start: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    end: str = Field(..., pattern=r"^\d{2}:\d{2}$")


DEFAULT_WEEKLY_AVAILABILITY: dict[str, list[dict[str, str]]] = {
    "Monday": [{"start": "16:00", "end": "20:00"}],
    "Tuesday": [{"start": "16:00", "end": "20:00"}],
    "Wednesday": [{"start": "16:00", "end": "20:00"}],
    "Thursday": [{"start": "16:00", "end": "20:00"}],
    "Friday": [{"start": "15:00", "end": "19:00"}],
    "Saturday": [{"start": "10:00", "end": "16:00"}],
    "Sunday": [{"start": "10:00", "end": "15:00"}],
}


class StudentProfile(BaseModel):
    id: str = Field(default_factory=lambda: new_id("stu"))
    name: str = "Student"
    profile_image_path: str | None = None
    preferred_session_minutes: int = Field(default=50, ge=15, le=180)
    break_minutes: int = Field(default=10, ge=0, le=60)
    weekday_daily_hours: float = Field(default=3.0, ge=0.0, le=16.0)
    weekend_daily_hours: float = Field(default=5.0, ge=0.0, le=16.0)
    weekly_availability: dict[str, list[TimeWindow]] = Field(
        default_factory=lambda: {
            day: [TimeWindow(**w) for w in windows]
            for day, windows in DEFAULT_WEEKLY_AVAILABILITY.items()
        }
    )
    one_time_available: list[OneTimeWindow] = Field(default_factory=list)
    one_time_unavailable: list[OneTimeWindow] = Field(default_factory=list)
    commitments: list[AcademicCommitment] = Field(default_factory=list)
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class Subject(BaseModel):
    id: str = Field(default_factory=lambda: new_id("subj"))
    student_id: str
    name: str
    assessment_type: Literal["exam", "quiz", "assignment", "project", "general"] = "exam"
    deadline: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    difficulty: int = Field(default=3, ge=1, le=5)
    priority: int = Field(default=3, ge=1, le=5)
    confidence: int = Field(default=3, ge=1, le=5)
    notes: str = ""


class Material(BaseModel):
    id: str = Field(default_factory=lambda: new_id("mat"))
    student_id: str
    subject_id: str | None = None
    filename: str
    file_path: str
    summary_path: str | None = None
    page_count: int = 0
    topics: list[str] = Field(default_factory=list)
    indexed: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


class Subtask(BaseModel):
    id: str = Field(default_factory=lambda: new_id("sub"))
    task_id: str
    description: str
    estimated_minutes: int = Field(default=30, ge=5, le=300)
    weight_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    completed: bool = False
    sort_order: int = 0


class StudyTask(BaseModel):
    id: str = Field(default_factory=lambda: new_id("task"))
    student_id: str
    subject_id: str | None = None
    title: str
    description: str = ""
    difficulty: int = Field(default=3, ge=1, le=5)
    priority: int = Field(default=3, ge=1, le=5)
    deadline: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    estimated_minutes: int = Field(default=60, ge=15, le=2000)
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    status: Literal["pending", "in_progress", "completed"] = "pending"
    subtasks: list[Subtask] = Field(default_factory=list)


class StudySession(BaseModel):
    id: str = Field(default_factory=lambda: new_id("sess"))
    student_id: str
    task_id: str
    subject_id: str | None = None
    title: str
    session_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    start_time: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    end_time: str = Field(..., pattern=r"^\d{2}:\d{2}$")
    duration_minutes: int = Field(..., ge=5, le=360)
    priority: int = Field(default=3, ge=1, le=5)
    status: Literal["scheduled", "completed", "missed", "skipped"] = "scheduled"
    notes: str = ""

    @field_validator("end_time")
    @classmethod
    def _validate_time_order(cls, v: str, info) -> str:
        start = info.data.get("start_time")
        if start and v <= start:
            raise ValueError(f"end_time ({v}) must be after start_time ({start})")
        return v


class SummarySections(BaseModel):
    introduction: str
    main_points: list[str]
    formulas_and_definitions: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)
    conclusion: str
    topics: list[str] = Field(default_factory=list)
