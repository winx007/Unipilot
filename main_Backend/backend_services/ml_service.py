"""API-only GPA and well-being prediction through TabPFN."""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend_config import GPA_DATASET_PATH, WELLBEING_DATASET_PATH


def _load_or_fit_api_model(dataset_path, features: list[str], target: str, model_file: Path):
    """Load a cached Prior Labs API fit, or fit and save it once."""
    from tabpfn_client import TabPFNRegressor

    if model_file.exists():
        try:
            return TabPFNRegressor.load_model(str(model_file))
        except Exception:
            logging.warning("Could not load cached model %s. Refitting.", model_file.name)

    data = pd.read_csv(dataset_path).dropna(subset=[target])
    model = TabPFNRegressor(fit_mode="fit_with_cache")
    model.fit(data[features], data[target])
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_file))
    return model


# ---------------------------------------------------------------------------
# Feature schemas for frontend forms & validation
# ---------------------------------------------------------------------------
GPA_SAMPLE_INPUT = {
    "gender": "Female",
    "semester": 6,
    "family_income_level": "Medium",
    "residence_type": "Hostel",
    "internet_access": "Yes",
    "prev_semester_gpa": 3.20,
    "prior_failed_courses_count": 0,
    "credit_hours_load": 16,
    "attendance_pct": 85.0,
    "assignment_submission_pct": 88.0,
    "midterm_score_pct": 76.0,
    "study_hours_per_week": 18.0,
    "sleep_hours_per_night": 7.0,
    "part_time_job_hours_per_week": 0.0,
    "extracurricular_hours_per_week": 3.0,
    "scholarship": "No",
}

WELLBEING_SAMPLE_INPUT = {
    "Age": 21,
    "Gender": "Male",
    "Study_Hours": 12,
    "Class_Attendance": 80,
    "Tuition": "No",
    "Exam_Frequency": 5,
    "Assignment_Load": 4,
    "Sleep_Hours": 6,
    "Physical_Exercise": "Yes",
    "Social_Media_Use": 4,
    "Screen_Time": 7,
    "Family_Income_Level": "Medium",
    "Peer_Pressure": 5,
    "Family_Support": 4,
    "Anxiety_Level": 5,
    "University_Type": "National University",
}


class _RemotePredictor:
    """Allow one outstanding API call per model with a bounded wait."""

    def __init__(self, dataset, features, target, cache):
        self.args = (dataset, features, target, cache)
        self.model = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.lock = threading.Lock()
        self.pending = None

    def _run(self, frame):
        if self.model is None:
            self.model = _load_or_fit_api_model(*self.args)
        value = float(self.model.predict(frame)[0])
        if not np.isfinite(value):
            raise ValueError("Invalid model output")
        return value

    def predict(self, frame):
        if not os.environ.get("TABPFN_TOKEN", "").strip():
            raise RuntimeError("Set TABPFN_TOKEN in the backend environment and restart the server.")
        with self.lock:
            if self.pending and not self.pending.done():
                raise RuntimeError("A TabPFN request for this model is still running. Try again shortly.")
            self.pending = self.pool.submit(self._run, frame)
            request = self.pending
        try:
            return request.result(timeout=45)
        except TimeoutError as exc:
            raise RuntimeError("TabPFN took too long to respond. Please try again shortly.") from exc
        except Exception as exc:
            logging.warning("TabPFN request failed for %s (%s)", self.args[2], type(exc).__name__)
            raise RuntimeError("Could not get a TabPFN prediction. Check the API token and connection.") from exc


class MLModelRegistry:
    """Singleton holding preloaded GPA & Well-Being models in memory (lifetime=True)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.loaded = False
        self.gpa_artifact: dict[str, Any] | None = None
        self.wellbeing_artifact: dict[str, Any] | None = None
        self.load_time_ms: float = 0.0

    def load_all(self, warmup: bool = True) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            t0 = time.perf_counter()
            model_dir = Path(__file__).resolve().parent.parent / "remote_models"

            def prepare(dataset, sample, target, key):
                features = list(sample)
                return {
                    "features": features,
                    "model_name": "TabPFN API",
                    "model": _RemotePredictor(dataset, features, target, model_dir / f"{key}_tabpfn_api.json"),
                }

            self.gpa_artifact = prepare(GPA_DATASET_PATH, GPA_SAMPLE_INPUT, "current_gpa", "gpa")
            self.wellbeing_artifact = prepare(
                WELLBEING_DATASET_PATH, WELLBEING_SAMPLE_INPUT, "Stress_Score", "wellbeing"
            )

            self.load_time_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.loaded = True

    def predict_gpa(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.gpa_artifact is None:
            self.load_all(warmup=False)
        assert self.gpa_artifact is not None
        t0 = time.perf_counter()
        features = self.gpa_artifact["features"]
        row = {col: payload[col] for col in features}
        df = pd.DataFrame([row], columns=features)
        raw_pred = self.gpa_artifact["model"].predict(df)
        clamped = round(min(4.0, max(0.0, raw_pred)), 3)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "predicted_gpa": clamped,
            "raw_prediction": round(raw_pred, 4),
            "model_name": "TabPFN API",
            "latency_ms": latency_ms,
        }

    def predict_wellbeing(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.wellbeing_artifact is None:
            self.load_all(warmup=False)
        assert self.wellbeing_artifact is not None
        t0 = time.perf_counter()
        features = self.wellbeing_artifact["features"]
        row = {col: payload[col] for col in features}
        df = pd.DataFrame([row], columns=features)
        score = self.wellbeing_artifact["model"].predict(df)
        thresholds = self.wellbeing_artifact.get("thresholds", {"low": 10.0, "high": 20.0})
        if score <= float(thresholds.get("low", 10.0)):
            level = "Low"
        elif score <= float(thresholds.get("high", 20.0)):
            level = "Medium"
        else:
            level = "High"
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "predicted_stress_score": round(score, 2),
            "stress_level": level,
            "thresholds": thresholds,
            "model_name": "TabPFN API",
            "latency_ms": latency_ms,
        }


ml_registry = MLModelRegistry()
