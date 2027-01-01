"""Tests for subtask weight normalization, progress calculation, and SQLite persistence."""

from __future__ import annotations

from pathlib import Path

from db.repository import StudyRepository
from models.schemas import StudentProfile, StudyTask, Subject, Subtask
from services.scheduler_logic import compute_task_progress, normalize_subtask_weights


def test_subtask_weights_sum_to_100_and_progress_updates() -> None:
    subs = [
        Subtask(id="s1", task_id="t1", description="Read", estimated_minutes=30),
        Subtask(id="s2", task_id="t1", description="Practice", estimated_minutes=60),
        Subtask(id="s3", task_id="t1", description="Review", estimated_minutes=30),
    ]
    normalize_subtask_weights(subs)
    assert round(sum(s.weight_pct for s in subs), 2) == 100.0

    subs[0].completed = True
    pct, status = compute_task_progress(subs)
    assert pct == 25.0
    assert status == "in_progress"

    subs[1].completed = True
    subs[2].completed = True
    pct, status = compute_task_progress(subs)
    assert pct == 100.0
    assert status == "completed"


def test_sqlite_persistence_survives_repo_reinstantiation(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    repo1 = StudyRepository(db_path=db_file)
    student = repo1.save_student(StudentProfile(id="stu_1", name="Alice"))
    subj = repo1.save_subject(
        Subject(id="subj_1", student_id=student.id, name="Linear Algebra", deadline="2027-01-10")
    )
    subs = normalize_subtask_weights(
        [
            Subtask(id="sub_1", task_id="task_1", description="Eigenvalues", estimated_minutes=40),
            Subtask(id="sub_2", task_id="task_1", description="SVD", estimated_minutes=60),
        ]
    )
    repo1.save_task(
        StudyTask(
            id="task_1",
            student_id=student.id,
            subject_id=subj.id,
            title="Matrix Decompositions",
            deadline="2027-01-10",
            estimated_minutes=100,
            subtasks=subs,
        )
    )
    updated = repo1.update_subtask_completion("sub_1", True)
    assert updated is not None
    assert updated.progress_pct == 40.0
    assert updated.status == "in_progress"

    # Simulate app restart with fresh repository instance
    repo2 = StudyRepository(db_path=db_file)
    loaded_student = repo2.get_student("stu_1")
    assert loaded_student is not None and loaded_student.name == "Alice"
    loaded_tasks = repo2.list_tasks("stu_1")
    assert len(loaded_tasks) == 1
    assert loaded_tasks[0].progress_pct == 40.0
    assert loaded_tasks[0].subtasks[0].completed is True
