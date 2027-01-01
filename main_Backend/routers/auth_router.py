"""Public account creation, login, and PIN recovery routes."""

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from auth_service import AuthError, auth_service

router = APIRouter(prefix="/api/auth", tags=["App Authentication"])


class SignUpRequest(BaseModel):
    username: str = Field(min_length=2, max_length=40)
    pin: str = Field(pattern=r"^\d{4}$")
    security_question: str = Field(min_length=5, max_length=200)
    security_answer: str = Field(min_length=2, max_length=200)


class LoginRequest(BaseModel):
    username: str = Field(min_length=2, max_length=40)
    pin: str = Field(pattern=r"^\d{4}$")


class RecoveryQuestionRequest(BaseModel):
    username: str = Field(min_length=2, max_length=40)


class RecoverPinRequest(RecoveryQuestionRequest):
    answer: str = Field(min_length=2, max_length=200)
    new_pin: str = Field(pattern=r"^\d{4}$")


def _call(fn, *args):
    try:
        return fn(*args)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/state")
def auth_state():
    return {"registered": auth_service.account_exists()}


@router.post("/signup")
def sign_up(req: SignUpRequest):
    return _call(auth_service.signup, req.username, req.pin, req.security_question, req.security_answer)


@router.post("/login")
def log_in(req: LoginRequest):
    return _call(auth_service.login, req.username, req.pin)


@router.post("/recovery-question")
def recovery_question(req: RecoveryQuestionRequest):
    return {"question": _call(auth_service.recovery_question, req.username)}


@router.post("/recover-pin")
def recover_pin(req: RecoverPinRequest):
    return _call(auth_service.recover_pin, req.username, req.answer, req.new_pin)


@router.get("/session")
def current_session(request: Request):
    return {"username": request.state.username}
