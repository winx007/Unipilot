# Scheduler engine

This folder contains the scheduler's Pydantic models, SQLite repository, deterministic availability and scheduling logic, and workflow graph. The application interface and FastAPI endpoints are in the root project README and `main_Backend/`.

Weekly availability is stored per weekday. Saturday and Sunday can share the same preference from the UI, and a day can contain multiple separate time windows. Schedule generation subtracts commitments and unavailable periods from those windows, then applies the configured daily study-hour cap.

The scheduler's active interface does not provide PDF upload, summarization, or study-assistant features. Local runtime data is written under `data/` and is excluded from source control.

Run scheduler tests from the project root with `python -m pytest ai_study_scheduler/tests`.
