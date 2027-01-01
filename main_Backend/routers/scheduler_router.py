"""FastAPI router for the AI Study Scheduler backend & LangGraph workflows."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import sys
from typing import Literal

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend_services.scheduler_service import scheduler_service
from backend_config import AI_STUDY_SCHEDULER_DIR

router = APIRouter(prefix="/api/scheduler", tags=["AI Study Scheduler"])


def _profile_repo():
    sched_dir = str(AI_STUDY_SCHEDULER_DIR)
    if sched_dir not in sys.path:
        sys.path.insert(0, sched_dir)
    if scheduler_service.repo is not None:
        return scheduler_service.repo
    from db.repository import StudyRepository

    return StudyRepository()


def _ensure_loaded():
    if not scheduler_service.loaded:
        scheduler_service.load()
    return scheduler_service


@router.get("/status")
def scheduler_status():
    return {
        "loaded": scheduler_service.loaded,
        "load_time_ms": scheduler_service.load_time_ms,
    }


class SubjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1)
    assessment_type: Literal["exam", "quiz", "assignment", "project", "general"] = "exam"
    deadline: str
    difficulty: int = Field(default=3, ge=1, le=5)
    priority: int = Field(default=3, ge=1, le=5)
    confidence: int = Field(default=3, ge=1, le=5)
    notes: str = ""


class TaskCreateRequest(BaseModel):
    title: str = Field(..., min_length=1)
    subject_id: str | None = None
    description: str = ""
    deadline: str
    estimated_minutes: int = Field(default=120, ge=30, le=1200)
    priority: int = Field(default=3, ge=1, le=5)
    difficulty: int = Field(default=3, ge=1, le=5)
    subtasks: list[str] = Field(default_factory=list)



class SessionStatusRequest(BaseModel):
    status: Literal["scheduled", "completed", "missed", "skipped"]


class SubtaskToggleRequest(BaseModel):
    completed: bool



@router.get("/overview")
def get_overview():
    svc = _ensure_loaded()
    from services.scheduler_logic import compute_available_slots

    student = svc.repo.get_or_create_default_student()
    subjects = svc.repo.list_subjects(student.id)
    tasks = svc.repo.list_tasks(student.id)
    sessions = svc.repo.list_sessions(student.id)
    history = svc.repo.list_history(student.id, limit=10)

    today = date.today()
    today_iso = today.isoformat()
    today_sessions = sorted(
        (s.model_dump() for s in sessions if s.session_date == today_iso),
        key=lambda item: item.get("start_time", ""),
    )
    slots_7d = compute_available_slots(student, today, today + timedelta(days=6))
    avail_7d_hours = round(
        sum(sl.duration for day in slots_7d.values() for sl in day) / 60.0, 1
    )
    overall_pct = round(sum(t.progress_pct for t in tasks) / len(tasks), 1) if tasks else 0.0

    upcoming_deadlines = sorted(
        (subject for subject in subjects if subject.deadline >= today_iso),
        key=lambda subject: subject.deadline,
    )
    return {
        "student": student.model_dump(),
        "overall_progress_pct": overall_pct,
        "tasks_total": len(tasks),
        "tasks_completed": sum(1 for t in tasks if t.status == "completed"),
        "today_sessions": today_sessions,
        "available_7d_hours": avail_7d_hours,
        "upcoming_deadlines": [s.model_dump() for s in upcoming_deadlines[:8]],
        "history": history,
    }


@router.get("/profile")
def get_profile():
    profile = _profile_repo().get_or_create_default_student().model_dump()
    profile["profile_image_url"] = "/api/scheduler/profile/image" if profile.get("profile_image_path") else None
    return profile


@router.put("/profile")
def update_profile(payload: dict):
    repo = _profile_repo()
    from models.schemas import StudentProfile

    current = repo.get_or_create_default_student()
    merged = {**current.model_dump(), **payload, "id": current.id}
    updated = StudentProfile.model_validate(merged)
    repo.save_student(updated)
    result = updated.model_dump()
    result["profile_image_url"] = "/api/scheduler/profile/image" if updated.profile_image_path else None
    return result


@router.post("/profile/image")
async def upload_profile_image(file: UploadFile = File(...)):
    repo = _profile_repo()
    if not file.filename:
        raise HTTPException(status_code=400, detail="Choose an image file.")
    ext = Path(file.filename).suffix.lower()
    media_types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    if ext not in media_types:
        raise HTTPException(status_code=400, detail="Use a PNG, JPG, or WEBP image.")
    content = await file.read(3 * 1024 * 1024 + 1)
    if len(content) > 3 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Profile images must be 3 MB or smaller.")
    signatures = {".png": b"\x89PNG\r\n\x1a\n", ".jpg": b"\xff\xd8\xff", ".jpeg": b"\xff\xd8\xff", ".webp": b"RIFF"}
    if not content.startswith(signatures[ext]) or (ext == ".webp" and content[8:12] != b"WEBP"):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")
    from config.settings import settings

    student = repo.get_or_create_default_student()
    settings.ensure_directories()
    dest = settings.upload_dir / f"profile_{student.id}{ext}"
    dest.write_bytes(content)
    previous = student.profile_image_path
    student.profile_image_path = str(dest)
    repo.save_student(student)
    if previous and Path(previous) != dest:
        Path(previous).unlink(missing_ok=True)
    return {"profile_image_url": "/api/scheduler/profile/image"}


@router.get("/profile/image")
def get_profile_image():
    student = _profile_repo().get_or_create_default_student()
    path = Path(student.profile_image_path) if student.profile_image_path else None
    if not path or not path.is_file():
        raise HTTPException(status_code=404, detail="No profile image has been uploaded.")
    media_type = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type)


@router.delete("/profile/image")
def delete_profile_image():
    repo = _profile_repo()
    student = repo.get_or_create_default_student()
    if student.profile_image_path:
        Path(student.profile_image_path).unlink(missing_ok=True)
        student.profile_image_path = None
        repo.save_student(student)
    return {"deleted": True}


@router.get("/subjects")
def list_subjects():
    svc = _ensure_loaded()
    student = svc.repo.get_or_create_default_student()
    return [s.model_dump() for s in svc.repo.list_subjects(student.id)]


@router.post("/subjects")
def create_subject(req: SubjectCreateRequest):
    svc = _ensure_loaded()
    from models.schemas import Subject

    student = svc.repo.get_or_create_default_student()
    subj = Subject(student_id=student.id, **req.model_dump())
    svc.repo.save_subject(subj)
    return subj.model_dump()


@router.delete("/subjects/{subject_id}")
def delete_subject(subject_id: str):
    svc = _ensure_loaded()
    student = svc.repo.get_or_create_default_student()
    if not any(s.id == subject_id for s in svc.repo.list_subjects(student.id)):
        raise HTTPException(status_code=404, detail="Assessment not found.")
    if not svc.repo.delete_subject(subject_id):
        raise HTTPException(status_code=404, detail="Assessment not found.")
    return {"deleted": subject_id}


@router.get("/schedule")
def get_schedule():
    svc = _ensure_loaded()
    student = svc.repo.get_or_create_default_student()
    return [s.model_dump() for s in svc.repo.list_sessions(student.id)]


@router.post("/schedule/generate")
def generate_schedule():
    svc = _ensure_loaded()
    student = svc.repo.get_or_create_default_student()
    res = svc.scheduling_graph.invoke({"student_id": student.id, "persist_schedule": True})
    return {
        "applied": bool(res.get("persisted")),
        "validation_passed": res.get("validation_passed", False),
        "validation_errors": res.get("validation_errors", []),
        "warnings": res.get("warnings", []),
        "sessions": [s.model_dump() for s in res.get("proposed_sessions", [])],
    }


@router.patch("/sessions/{session_id}/status")
def update_session_status(session_id: str, req: SessionStatusRequest):
    svc = _ensure_loaded()
    svc.repo.update_session_status(session_id, req.status)
    return {"session_id": session_id, "status": req.status}


@router.get("/tasks")
def list_tasks():
    svc = _ensure_loaded()
    student = svc.repo.get_or_create_default_student()
    return [t.model_dump() for t in svc.repo.list_tasks(student.id)]


@router.post("/tasks")
def create_task(req: TaskCreateRequest):
    svc = _ensure_loaded()
    from models.schemas import StudyTask, Subtask, new_id
    from services.scheduler_logic import compute_task_progress, normalize_subtask_weights

    student = svc.repo.get_or_create_default_student()
    task_id = new_id("task")
    lines = [ln.strip() for ln in req.subtasks if ln.strip()] or [req.title.strip()]
    per_m = max(15, req.estimated_minutes // len(lines))
    subs = normalize_subtask_weights(
        [
            Subtask(id=new_id("sub"), task_id=task_id, description=ln, estimated_minutes=per_m)
            for ln in lines
        ]
    )
    pct, status = compute_task_progress(subs)
    task = StudyTask(
        id=task_id,
        student_id=student.id,
        subject_id=req.subject_id,
        title=req.title.strip(),
        description=req.description,
        deadline=req.deadline,
        estimated_minutes=req.estimated_minutes,
        priority=req.priority,
        difficulty=req.difficulty,
        progress_pct=pct,
        status=status,
        subtasks=subs,
    )
    svc.repo.save_task(task)
    return task.model_dump()


@router.delete("/tasks/{task_id}")
def delete_task(task_id: str):
    svc = _ensure_loaded()
    svc.repo.delete_task(task_id)
    return {"deleted": task_id}


@router.patch("/subtasks/{subtask_id}")
def toggle_subtask(subtask_id: str, req: SubtaskToggleRequest):
    svc = _ensure_loaded()
    updated = svc.repo.update_subtask_completion(subtask_id, req.completed)
    if not updated:
        raise HTTPException(status_code=404, detail="Subtask not found.")
    return updated.model_dump()
