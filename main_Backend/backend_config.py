"""Central configuration for main_Backend integrating ML models, University RAG, and AI Study Scheduler."""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

MODEL_TRAININGS_DIR = PROJECT_ROOT / "model_trainings"
GPA_MODEL_PATH = MODEL_TRAININGS_DIR / "gpa model" / "best_gpa_model.pkl"
GPA_DATASET_PATH = MODEL_TRAININGS_DIR / "gpa model" / "student_gpa_dataset.csv"

WELLBEING_MODEL_PATH = MODEL_TRAININGS_DIR / "well-being model" / "best_wellbeing_stress_model.pkl"
WELLBEING_DATASET_PATH = (
    MODEL_TRAININGS_DIR / "well-being model" / "university_student_stress_dataset.csv"
)

UNIVERSITY_RAG_DIR = PROJECT_ROOT / "university rag"
AI_STUDY_SCHEDULER_DIR = PROJECT_ROOT / "ai_study_scheduler"
MAIN_FRONTEND_DIR = PROJECT_ROOT / "main_Frontend"

HOST = os.getenv("BACKEND_HOST", "127.0.0.1")
PORT = int(os.getenv("BACKEND_PORT", "8000"))
