"""SQLite repository for persistent CRUD across all domain entities."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from db.database import get_connection, init_db
from models.schemas import (
    AcademicCommitment,
    Material,
    OneTimeWindow,
    StudentProfile,
    StudySession,
    StudyTask,
    Subject,
    Subtask,
    TimeWindow,
)


class StudyRepository:
    """Persistence layer backed by SQLite."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = init_db(db_path)

    # ------------------------------------------------------------------
    # Students
    # ------------------------------------------------------------------
    def save_student(self, profile: StudentProfile) -> StudentProfile:
        profile.updated_at = datetime.now().isoformat(timespec="seconds")
        weekly_json = json.dumps(
            {k: [w.model_dump() for w in v] for k, v in profile.weekly_availability.items()}
        )
        one_avail_json = json.dumps([w.model_dump() for w in profile.one_time_available])
        one_unavail_json = json.dumps([w.model_dump() for w in profile.one_time_unavailable])
        commitments_json = json.dumps([c.model_dump() for c in profile.commitments])

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO students (
                    id, name, profile_image_path, preferred_session_minutes, break_minutes,
                    weekday_daily_hours, weekend_daily_hours,
                    weekly_availability_json, one_time_available_json,
                    one_time_unavailable_json, commitments_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    profile_image_path = excluded.profile_image_path,
                    preferred_session_minutes = excluded.preferred_session_minutes,
                    break_minutes = excluded.break_minutes,
                    weekday_daily_hours = excluded.weekday_daily_hours,
                    weekend_daily_hours = excluded.weekend_daily_hours,
                    weekly_availability_json = excluded.weekly_availability_json,
                    one_time_available_json = excluded.one_time_available_json,
                    one_time_unavailable_json = excluded.one_time_unavailable_json,
                    commitments_json = excluded.commitments_json,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.id,
                    profile.name,
                    profile.profile_image_path,
                    profile.preferred_session_minutes,
                    profile.break_minutes,
                    profile.weekday_daily_hours,
                    profile.weekend_daily_hours,
                    weekly_json,
                    one_avail_json,
                    one_unavail_json,
                    commitments_json,
                    profile.updated_at,
                ),
            )
        return profile

    def get_default_student(self) -> StudentProfile | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM students ORDER BY updated_at DESC LIMIT 1").fetchone()
        return self._row_to_student(row) if row else None

    def get_student(self, student_id: str) -> StudentProfile | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
        return self._row_to_student(row) if row else None

    def get_or_create_default_student(self) -> StudentProfile:
        existing = self.get_default_student()
        if existing:
            return existing
        return self.save_student(StudentProfile())

    @staticmethod
    def _row_to_student(row) -> StudentProfile:
        weekly_raw = json.loads(row["weekly_availability_json"])
        return StudentProfile(
            id=row["id"],
            name=row["name"],
            profile_image_path=row["profile_image_path"],
            preferred_session_minutes=row["preferred_session_minutes"],
            break_minutes=row["break_minutes"],
            weekday_daily_hours=row["weekday_daily_hours"],
            weekend_daily_hours=row["weekend_daily_hours"],
            weekly_availability={
                day: [TimeWindow(**w) for w in windows] for day, windows in weekly_raw.items()
            },
            one_time_available=[
                OneTimeWindow(**w) for w in json.loads(row["one_time_available_json"])
            ],
            one_time_unavailable=[
                OneTimeWindow(**w) for w in json.loads(row["one_time_unavailable_json"])
            ],
            commitments=[
                AcademicCommitment(**c) for c in json.loads(row["commitments_json"])
            ],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Subjects
    # ------------------------------------------------------------------
    def save_subject(self, subject: Subject) -> Subject:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO subjects (
                    id, student_id, name, assessment_type, deadline,
                    difficulty, priority, confidence, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name,
                    assessment_type = excluded.assessment_type,
                    deadline = excluded.deadline,
                    difficulty = excluded.difficulty,
                    priority = excluded.priority,
                    confidence = excluded.confidence,
                    notes = excluded.notes
                """,
                (
                    subject.id,
                    subject.student_id,
                    subject.name,
                    subject.assessment_type,
                    subject.deadline,
                    subject.difficulty,
                    subject.priority,
                    subject.confidence,
                    subject.notes,
                ),
            )
        return subject

    def list_subjects(self, student_id: str) -> list[Subject]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM subjects WHERE student_id = ? ORDER BY deadline ASC, priority DESC",
                (student_id,),
            ).fetchall()
        return [Subject(**dict(r)) for r in rows]

    def delete_subject(self, subject_id: str) -> bool:
        with get_connection(self.db_path) as conn:
            exists = conn.execute("SELECT 1 FROM subjects WHERE id = ?", (subject_id,)).fetchone()
            if not exists:
                return False
            conn.execute("DELETE FROM study_sessions WHERE subject_id = ?", (subject_id,))
            conn.execute("DELETE FROM tasks WHERE subject_id = ?", (subject_id,))
            conn.execute("DELETE FROM materials WHERE subject_id = ?", (subject_id,))
            conn.execute("DELETE FROM subjects WHERE id = ?", (subject_id,))
        return True

    # ------------------------------------------------------------------
    # Materials
    # ------------------------------------------------------------------
    def save_material(self, material: Material) -> Material:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO materials (
                    id, student_id, subject_id, filename, file_path,
                    summary_path, page_count, topics_json, indexed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    subject_id = excluded.subject_id,
                    summary_path = excluded.summary_path,
                    page_count = excluded.page_count,
                    topics_json = excluded.topics_json,
                    indexed = excluded.indexed
                """,
                (
                    material.id,
                    material.student_id,
                    material.subject_id,
                    material.filename,
                    material.file_path,
                    material.summary_path,
                    material.page_count,
                    json.dumps(material.topics),
                    int(material.indexed),
                    material.created_at,
                ),
            )
        return material

    def list_materials(self, student_id: str) -> list[Material]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM materials WHERE student_id = ? ORDER BY created_at DESC",
                (student_id,),
            ).fetchall()
        return [self._row_to_material(r) for r in rows]

    def get_material(self, material_id: str) -> Material | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM materials WHERE id = ?", (material_id,)).fetchone()
        return self._row_to_material(row) if row else None

    def delete_material(self, material_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM materials WHERE id = ?", (material_id,))

    @staticmethod
    def _row_to_material(row) -> Material:
        return Material(
            id=row["id"],
            student_id=row["student_id"],
            subject_id=row["subject_id"],
            filename=row["filename"],
            file_path=row["file_path"],
            summary_path=row["summary_path"],
            page_count=row["page_count"],
            topics=json.loads(row["topics_json"] or "[]"),
            indexed=bool(row["indexed"]),
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Tasks & Subtasks
    # ------------------------------------------------------------------
    def save_task(self, task: StudyTask) -> StudyTask:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, student_id, subject_id, title, description,
                    difficulty, priority, deadline, estimated_minutes,
                    progress_pct, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    subject_id = excluded.subject_id,
                    title = excluded.title,
                    description = excluded.description,
                    difficulty = excluded.difficulty,
                    priority = excluded.priority,
                    deadline = excluded.deadline,
                    estimated_minutes = excluded.estimated_minutes,
                    progress_pct = excluded.progress_pct,
                    status = excluded.status
                """,
                (
                    task.id,
                    task.student_id,
                    task.subject_id,
                    task.title,
                    task.description,
                    task.difficulty,
                    task.priority,
                    task.deadline,
                    task.estimated_minutes,
                    task.progress_pct,
                    task.status,
                ),
            )
            conn.execute("DELETE FROM subtasks WHERE task_id = ?", (task.id,))
            for idx, sub in enumerate(task.subtasks):
                sub.task_id = task.id
                sub.sort_order = idx
                conn.execute(
                    """
                    INSERT INTO subtasks (
                        id, task_id, description, estimated_minutes,
                        weight_pct, completed, sort_order
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sub.id,
                        task.id,
                        sub.description,
                        sub.estimated_minutes,
                        sub.weight_pct,
                        int(sub.completed),
                        sub.sort_order,
                    ),
                )
        return task

    def list_tasks(self, student_id: str) -> list[StudyTask]:
        with get_connection(self.db_path) as conn:
            task_rows = conn.execute(
                "SELECT * FROM tasks WHERE student_id = ? ORDER BY deadline ASC, priority DESC",
                (student_id,),
            ).fetchall()
            tasks: list[StudyTask] = []
            for tr in task_rows:
                sub_rows = conn.execute(
                    "SELECT * FROM subtasks WHERE task_id = ? ORDER BY sort_order ASC",
                    (tr["id"],),
                ).fetchall()
                subtasks = [
                    Subtask(
                        id=sr["id"],
                        task_id=sr["task_id"],
                        description=sr["description"],
                        estimated_minutes=sr["estimated_minutes"],
                        weight_pct=sr["weight_pct"],
                        completed=bool(sr["completed"]),
                        sort_order=sr["sort_order"],
                    )
                    for sr in sub_rows
                ]
                tasks.append(
                    StudyTask(
                        id=tr["id"],
                        student_id=tr["student_id"],
                        subject_id=tr["subject_id"],
                        title=tr["title"],
                        description=tr["description"],
                        difficulty=tr["difficulty"],
                        priority=tr["priority"],
                        deadline=tr["deadline"],
                        estimated_minutes=tr["estimated_minutes"],
                        progress_pct=tr["progress_pct"],
                        status=tr["status"],
                        subtasks=subtasks,
                    )
                )
        return tasks

    def update_subtask_completion(self, subtask_id: str, completed: bool) -> StudyTask | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT task_id FROM subtasks WHERE id = ?", (subtask_id,)
            ).fetchone()
            if not row:
                return None
            task_id = row["task_id"]
            conn.execute(
                "UPDATE subtasks SET completed = ? WHERE id = ?",
                (int(completed), subtask_id),
            )
            sub_rows = conn.execute(
                "SELECT weight_pct, completed FROM subtasks WHERE task_id = ?", (task_id,)
            ).fetchall()
            progress = round(
                sum(float(r["weight_pct"]) for r in sub_rows if r["completed"]), 2
            )
            progress = min(100.0, max(0.0, progress))
            if progress >= 99.99:
                status = "completed"
                progress = 100.0
            elif progress > 0.0:
                status = "in_progress"
            else:
                status = "pending"
            conn.execute(
                "UPDATE tasks SET progress_pct = ?, status = ? WHERE id = ?",
                (progress, status, task_id),
            )
        for t in self.list_tasks_by_id(task_id):
            return t
        return None

    def list_tasks_by_id(self, task_id: str) -> list[StudyTask]:
        with get_connection(self.db_path) as conn:
            tr = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not tr:
                return []
            sub_rows = conn.execute(
                "SELECT * FROM subtasks WHERE task_id = ? ORDER BY sort_order ASC", (task_id,)
            ).fetchall()
        subtasks = [
            Subtask(
                id=sr["id"],
                task_id=sr["task_id"],
                description=sr["description"],
                estimated_minutes=sr["estimated_minutes"],
                weight_pct=sr["weight_pct"],
                completed=bool(sr["completed"]),
                sort_order=sr["sort_order"],
            )
            for sr in sub_rows
        ]
        return [
            StudyTask(
                id=tr["id"],
                student_id=tr["student_id"],
                subject_id=tr["subject_id"],
                title=tr["title"],
                description=tr["description"],
                difficulty=tr["difficulty"],
                priority=tr["priority"],
                deadline=tr["deadline"],
                estimated_minutes=tr["estimated_minutes"],
                progress_pct=tr["progress_pct"],
                status=tr["status"],
                subtasks=subtasks,
            )
        ]

    def delete_task(self, task_id: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))

    # ------------------------------------------------------------------
    # Study Sessions
    # ------------------------------------------------------------------
    def save_session(self, session: StudySession) -> StudySession:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO study_sessions (
                    id, student_id, task_id, subject_id, title,
                    session_date, start_time, end_time, duration_minutes,
                    priority, status, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    task_id = excluded.task_id,
                    subject_id = excluded.subject_id,
                    title = excluded.title,
                    session_date = excluded.session_date,
                    start_time = excluded.start_time,
                    end_time = excluded.end_time,
                    duration_minutes = excluded.duration_minutes,
                    priority = excluded.priority,
                    status = excluded.status,
                    notes = excluded.notes
                """,
                (
                    session.id,
                    session.student_id,
                    session.task_id,
                    session.subject_id,
                    session.title,
                    session.session_date,
                    session.start_time,
                    session.end_time,
                    session.duration_minutes,
                    session.priority,
                    session.status,
                    session.notes,
                ),
            )
        return session

    def replace_scheduled_sessions(
        self, student_id: str, new_sessions: list[StudySession], preserve_completed: bool = True
    ) -> None:
        """Replace non-completed sessions (or all if preserve_completed=False) atomically."""
        with get_connection(self.db_path) as conn:
            if preserve_completed:
                conn.execute(
                    "DELETE FROM study_sessions WHERE student_id = ? AND status != 'completed'",
                    (student_id,),
                )
            else:
                conn.execute("DELETE FROM study_sessions WHERE student_id = ?", (student_id,))
            for session in new_sessions:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO study_sessions (
                        id, student_id, task_id, subject_id, title,
                        session_date, start_time, end_time, duration_minutes,
                        priority, status, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session.id,
                        session.student_id,
                        session.task_id,
                        session.subject_id,
                        session.title,
                        session.session_date,
                        session.start_time,
                        session.end_time,
                        session.duration_minutes,
                        session.priority,
                        session.status,
                        session.notes,
                    ),
                )

    def list_sessions(self, student_id: str) -> list[StudySession]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM study_sessions
                WHERE student_id = ?
                ORDER BY session_date ASC, start_time ASC
                """,
                (student_id,),
            ).fetchall()
        return [StudySession(**dict(r)) for r in rows]

    def update_session_status(self, session_id: str, status: str) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE study_sessions SET status = ? WHERE id = ?",
                (status, session_id),
            )

    # ------------------------------------------------------------------
    # Schedule History
    # ------------------------------------------------------------------
    def log_history(
        self, student_id: str, event_type: str, summary: str, details: dict | None = None
    ) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO schedule_history (student_id, event_type, summary, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    student_id,
                    event_type,
                    summary,
                    json.dumps(details or {}),
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )

    def list_history(self, student_id: str, limit: int = 20) -> list[dict]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM schedule_history
                WHERE student_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (student_id, limit),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "event_type": r["event_type"],
                "summary": r["summary"],
                "details": json.loads(r["details_json"] or "{}"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
