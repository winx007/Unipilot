"""End-to-end verification script for main_Backend (ML models, University RAG, AI Study Scheduler)."""

from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
from datetime import date, timedelta

from fastapi.testclient import TestClient

from main import app


def main() -> None:
    print("Starting FastAPI TestClient (lazy service loading)...", flush=True)
    t0 = time.perf_counter()
    from backend_config import AI_STUDY_SCHEDULER_DIR
    sys.path.insert(0, str(AI_STUDY_SCHEDULER_DIR))
    from config.settings import settings
    with TemporaryDirectory() as tmp, patch.dict(vars(settings), {
        "db_path": Path(tmp)/"verify.db", "upload_dir": Path(tmp)/"uploads",
        "summary_dir": Path(tmp)/"summaries", "vector_dir": Path(tmp)/"vectors",
    }), TestClient(app) as client:
        assert client.get("/api/health").status_code == 401
        credentials = {"username":"VerifyPilot","pin":"1234"}
        signup = client.post("/api/auth/signup",json={**credentials,"security_question":"Sample question","security_answer":"Sample"})
        assert signup.status_code == 200, signup.text
        login = client.post("/api/auth/login",json=credentials)
        client.headers["Authorization"] = "Bearer " + login.json()["token"]
        print(f"Lifespan startup completed in {time.perf_counter() - t0:.2f}s", flush=True)

        # 1. Health
        r = client.get("/api/health")
        assert r.status_code == 200, r.text
        print("HEALTH:", r.json(), flush=True)

        # 2. ML: GPA & Well-Being
        gpa_sample = client.get("/api/ml/gpa/sample").json()
        r_gpa = client.post("/api/ml/gpa/predict", json=gpa_sample)
        assert r_gpa.status_code == 200, r_gpa.text
        print("GPA PREDICTION:", r_gpa.json(), flush=True)

        wb_sample = client.get("/api/ml/wellbeing/sample").json()
        r_wb = client.post("/api/ml/wellbeing/predict", json=wb_sample)
        assert r_wb.status_code == 200, r_wb.text
        print("WELLBEING PREDICTION:", r_wb.json(), flush=True)

        # 3. University RAG (test retrieval + guardrail/answer)
        r_rag = client.post(
            "/api/rag/ask",
            json={"query": "What are the attendance policy rules?"},
        )
        assert r_rag.status_code == 200, r_rag.text
        rag_data = r_rag.json()
        print(
            f"RAG: chunks={len(rag_data['chunks'])} "
            f"cached={rag_data['cached']} latency={rag_data['latency_ms']}ms",
            flush=True,
        )

        # 4. AI Study Scheduler
        r_ov = client.get("/api/scheduler/overview")
        assert r_ov.status_code == 200, r_ov.text
        print("SCHEDULER OVERVIEW OK:", r_ov.json()["student"]["name"], flush=True)

        dl = (date.today() + timedelta(days=5)).isoformat()
        r_subj = client.post(
            "/api/scheduler/subjects",
            json={"name": "Verify ML", "assessment_type": "exam", "deadline": dl, "priority": 4},
        )
        assert r_subj.status_code == 200, r_subj.text
        subj_id = r_subj.json()["id"]

        r_gen = client.post("/api/scheduler/schedule/generate")
        assert r_gen.status_code == 200, r_gen.text
        print("SCHEDULER GENERATE:", r_gen.json()["validation_passed"], flush=True)

        assert r_gen.json()["validation_passed"] and r_gen.json()["applied"], r_gen.text
        assert client.get("/api/scheduler/schedule").json()
        assert client.delete(f"/api/scheduler/subjects/{subj_id}").is_success
        assert not client.get("/api/scheduler/tasks").json()
        assert not client.get("/api/scheduler/schedule").json()

        print("ALL BACKEND VERIFICATIONS PASSED!", flush=True)


if __name__ == "__main__":
    main()
