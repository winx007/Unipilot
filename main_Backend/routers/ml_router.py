"""FastAPI router for GPA and Well-Being Stress ML model predictions."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend_services.ml_service import (
    GPA_SAMPLE_INPUT,
    WELLBEING_SAMPLE_INPUT,
    ml_registry,
)

router = APIRouter(prefix="/api/ml", tags=["ML Models"])


class GPAPredictRequest(BaseModel):
    gender: Literal["Male", "Female"] = "Female"
    semester: int = Field(default=6, ge=1, le=12)
    family_income_level: Literal["Low", "Medium", "High"] = "Medium"
    residence_type: Literal["Hostel", "Day Scholar", "Rented"] = "Hostel"
    internet_access: Literal["Yes", "No"] = "Yes"
    prev_semester_gpa: float = Field(default=3.2, ge=0.0, le=4.0)
    prior_failed_courses_count: int = Field(default=0, ge=0, le=20)
    credit_hours_load: int = Field(default=16, ge=1, le=30)
    attendance_pct: float = Field(default=85.0, ge=0.0, le=100.0)
    assignment_submission_pct: float = Field(default=88.0, ge=0.0, le=100.0)
    midterm_score_pct: float = Field(default=76.0, ge=0.0, le=100.0)
    study_hours_per_week: float = Field(default=18.0, ge=0.0, le=100.0)
    sleep_hours_per_night: float = Field(default=7.0, ge=0.0, le=16.0)
    part_time_job_hours_per_week: float = Field(default=0.0, ge=0.0, le=80.0)
    extracurricular_hours_per_week: float = Field(default=3.0, ge=0.0, le=60.0)
    scholarship: Literal["Yes", "No"] = "No"


class WellbeingPredictRequest(BaseModel):
    Age: int = Field(default=21, ge=15, le=60)
    Gender: Literal["Male", "Female"] = "Male"
    Study_Hours: float = Field(default=12.0, ge=0.0, le=100.0)
    Class_Attendance: float = Field(default=80.0, ge=0.0, le=100.0)
    Tuition: Literal["Yes", "No"] = "No"
    Exam_Frequency: int = Field(default=5, ge=0, le=20)
    Assignment_Load: int = Field(default=4, ge=0, le=20)
    Sleep_Hours: float = Field(default=6.0, ge=0.0, le=16.0)
    Physical_Exercise: Literal["Yes", "No"] = "Yes"
    Social_Media_Use: float = Field(default=4.0, ge=0.0, le=24.0)
    Screen_Time: float = Field(default=7.0, ge=0.0, le=24.0)
    Family_Income_Level: Literal["Low", "Medium", "High"] = "Medium"
    Peer_Pressure: int = Field(default=5, ge=0, le=10)
    Family_Support: int = Field(default=4, ge=0, le=10)
    Anxiety_Level: int = Field(default=5, ge=0, le=10)
    University_Type: Literal["National University", "Private University", "Public University"] = (
        "National University"
    )


@router.get("/status")
def ml_status():
    return {
        "loaded": ml_registry.loaded,
        "load_time_ms": ml_registry.load_time_ms,
        "gpa_model": ml_registry.gpa_artifact.get("model_name") if ml_registry.gpa_artifact else None,
        "wellbeing_model": (
            ml_registry.wellbeing_artifact.get("model_name")
            if ml_registry.wellbeing_artifact
            else None
        ),
    }


@router.get("/gpa/sample")
def gpa_sample():
    return GPA_SAMPLE_INPUT


@router.post("/gpa/predict")
def predict_gpa(req: GPAPredictRequest):
    try:
        return ml_registry.predict_gpa(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"GPA prediction failed: {exc}") from exc


@router.get("/wellbeing/sample")
def wellbeing_sample():
    return WELLBEING_SAMPLE_INPUT


@router.post("/wellbeing/predict")
def predict_wellbeing(req: WellbeingPredictRequest):
    try:
        return ml_registry.predict_wellbeing(req.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Well-being prediction failed: {exc}") from exc
