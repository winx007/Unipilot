"""Unified FastAPI backend with lifespan preloading (lifetime=True) for all modules."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi import Request
from fastapi.responses import JSONResponse

from backend_config import MAIN_FRONTEND_DIR
from backend_services.ml_service import ml_registry
from backend_services.rag_service import university_rag_service
from backend_services.scheduler_service import scheduler_service
from routers import ml_router, rag_router, scheduler_router
from routers.auth_router import router as auth_router
from auth_service import auth_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start the HTTP app immediately; services initialize on their first API request."""
    yield


app = FastAPI(
    title="UniPilot Unified Backend",
    description="Persistent in-memory backend for GPA/Well-Being ML models, University RAG, and AI Study Scheduler.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ml_router)
app.include_router(rag_router)
app.include_router(scheduler_router)
app.include_router(auth_router)


PUBLIC_AUTH_PATHS = {
    "/api/auth/state",
    "/api/auth/signup",
    "/api/auth/login",
    "/api/auth/recovery-question",
    "/api/auth/recover-pin",
}


@app.middleware("http")
async def require_app_login(request: Request, call_next):
    path = request.url.path
    if request.method != "OPTIONS" and path.startswith("/api/") and path not in PUBLIC_AUTH_PATHS:
        authorization = request.headers.get("authorization", "")
        token = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
        username = auth_service.validate_session(token)
        if not username:
            return JSONResponse({"detail": "Log in to continue."}, status_code=401)
        request.state.username = username
    return await call_next(request)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "ml_loaded": ml_registry.loaded,
        "ml_load_time_ms": ml_registry.load_time_ms,
        "rag_loaded": university_rag_service.loaded,
        "rag_load_time_ms": university_rag_service.load_time_ms,
        "scheduler_loaded": scheduler_service.loaded,
        "scheduler_load_time_ms": scheduler_service.load_time_ms,
    }


if MAIN_FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(MAIN_FRONTEND_DIR), html=True), name="frontend")
