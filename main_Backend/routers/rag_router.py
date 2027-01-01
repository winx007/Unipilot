"""FastAPI router for PAF-IAST University RAG."""

from __future__ import annotations



from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend_services.rag_service import university_rag_service

router = APIRouter(prefix="/api/rag", tags=["University RAG"])


class RagAskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1500)
@router.get("/status")
def rag_status():
    return {
        "loaded": university_rag_service.loaded,
        "load_time_ms": university_rag_service.load_time_ms,
    }


@router.post("/ask")
def ask_university_rag(req: RagAskRequest):
    try:
        return university_rag_service.ask(
            query=req.query
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
