"""Persistent in-memory wrapper for the AI Study Scheduler backend & LangGraph workflows."""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

from backend_config import AI_STUDY_SCHEDULER_DIR


class StudySchedulerService:
    """Preloads the scheduler repository and scheduling workflow."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.loaded = False
        self.load_time_ms: float = 0.0
        self.repo: Any = None
        self.scheduling_graph: Any = None

    def load(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            t0 = time.perf_counter()
            sched_dir_str = str(AI_STUDY_SCHEDULER_DIR)
            if sched_dir_str not in sys.path:
                sys.path.insert(0, sched_dir_str)

            from config.settings import settings
            from db.repository import StudyRepository
            from workflows.graphs import build_scheduling_graph

            settings.ensure_directories()
            self.repo = StudyRepository()
            # Compile the scheduling workflow once.
            self.scheduling_graph = build_scheduling_graph(repo=self.repo)

            self.load_time_ms = round((time.perf_counter() - t0) * 1000, 1)
            self.loaded = True


scheduler_service = StudySchedulerService()
