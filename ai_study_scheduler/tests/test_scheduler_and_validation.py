"""Tests for availability calculation, schedule generation, overlaps, and deadlines."""

from __future__ import annotations

from datetime import date, timedelta

from models.schemas import (
    AcademicCommitment,
    OneTimeWindow,
    StudentProfile,
    StudySession,
    StudyTask,
    Subject,
    TimeWindow,
)
from services.scheduler_logic import (
    build_schedule_for_tasks,
    compute_available_slots,
    validate_schedule,
)


def test_availability_respects_commitments_and_one_time_blocks() -> None:
    target = date(2026, 12, 30)  # Wednesday
    profile = StudentProfile(
        weekly_availability={"Wednesday": [TimeWindow(start="14:00", end="20:00")]},
        commitments=[
            AcademicCommitment(title="Lab", day_of_week="Wednesday", start="15:00", end="17:00")
        ],
        one_time_unavailable=[
            OneTimeWindow(date="2026-12-30", start="18:00", end="19:00", label="Dentist")
        ],
    )
    slots = compute_available_slots(profile, target, target)["2026-12-30"]
    intervals = [(s.start_min, s.end_min) for s in slots]
    assert intervals == [(14 * 60, 15 * 60), (17 * 60, 18 * 60), (19 * 60, 20 * 60)]


def test_schedule_generation_and_validation() -> None:
    start = date(2026, 12, 30)
    dl = (start + timedelta(days=3)).isoformat()
    profile = StudentProfile(
        preferred_session_minutes=60,
        break_minutes=10,
        weekday_daily_hours=3.0,
        weekend_daily_hours=4.0,
    )
    subj = Subject(student_id=profile.id, name="Algorithms", deadline=dl, priority=5, difficulty=4)
    task = StudyTask(
        id="task_1",
        student_id=profile.id,
        subject_id=subj.id,
        title="Graph Algorithms",
        deadline=dl,
        estimated_minutes=180,
        priority=5,
        difficulty=4,
    )

    sessions, warnings = build_schedule_for_tasks(profile, [task], [subj], start_date=start)
    assert not warnings
    assert sum(s.duration_minutes for s in sessions) == 180
    ok, errors = validate_schedule(sessions, profile, [task])
    assert ok, errors


def test_validate_schedule_detects_overlap_and_deadline_violation() -> None:
    start = date(2026, 12, 30)
    profile = StudentProfile(
        weekly_availability={"Wednesday": [TimeWindow(start="16:00", end="20:00")]},
        weekday_daily_hours=4.0,
    )
    task = StudyTask(
        id="task_1",
        student_id=profile.id,
        title="DB Indexing",
        deadline="2026-12-30",
        estimated_minutes=120,
    )
    overlapping = [
        StudySession(
            id="s1",
            student_id=profile.id,
            task_id="task_1",
            title="Part 1",
            session_date="2026-12-30",
            start_time="16:00",
            end_time="17:00",
            duration_minutes=60,
        ),
        StudySession(
            id="s2",
            student_id=profile.id,
            task_id="task_1",
            title="Part 2",
            session_date="2026-12-30",
            start_time="16:30",
            end_time="17:30",
            duration_minutes=60,
        ),
        StudySession(
            id="s3",
            student_id=profile.id,
            task_id="task_1",
            title="Late",
            session_date="2026-12-31",
            start_time="16:00",
            end_time="17:00",
            duration_minutes=60,
        ),
    ]
    ok, errors = validate_schedule(overlapping, profile, [task])
    assert not ok
    assert any("Overlapping" in e for e in errors)
    assert any("deadline" in e for e in errors)
