"""Single-account local authentication for the UniPilot application."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import sys
import threading
from datetime import datetime, timedelta
from pathlib import Path
from contextlib import contextmanager

from backend_config import AI_STUDY_SCHEDULER_DIR


class AuthError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class AuthService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[str, datetime]] = {}

    @staticmethod
    def _db_path() -> Path:
        sched_dir = str(AI_STUDY_SCHEDULER_DIR)
        if sched_dir not in sys.path:
            sys.path.insert(0, sched_dir)
        from config.settings import settings

        settings.ensure_directories()
        return settings.db_path

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self._db_path(), timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS app_auth (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                    pin_salt TEXT NOT NULL,
                    pin_hash TEXT NOT NULL,
                    security_question TEXT NOT NULL,
                    answer_salt TEXT NOT NULL,
                    answer_hash TEXT NOT NULL,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until TEXT
                )"""
            )
            yield conn
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _hash(value: str, salt: str) -> str:
        return hashlib.pbkdf2_hmac("sha256", value.encode("utf-8"), bytes.fromhex(salt), 220_000).hex()

    @staticmethod
    def _username(value: str) -> str:
        username = " ".join(value.strip().split())
        if len(username) < 2 or len(username) > 40:
            raise AuthError("Username must be between 2 and 40 characters.", 422)
        return username

    @staticmethod
    def _pin(value: str) -> str:
        if len(value) != 4 or not value.isdigit():
            raise AuthError("PIN must contain exactly four digits.", 422)
        return value

    @staticmethod
    def _answer(value: str) -> str:
        answer = " ".join(value.strip().lower().split())
        if len(answer) < 2 or len(answer) > 200:
            raise AuthError("Answer must be between 2 and 200 characters.", 422)
        return answer

    def _issue_session(self, username: str) -> str:
        token = secrets.token_urlsafe(36)
        self._sessions[token] = (username, datetime.utcnow() + timedelta(hours=12))
        return token

    def account_exists(self) -> bool:
        with self._connect() as conn:
            return conn.execute("SELECT 1 FROM app_auth WHERE id = 1").fetchone() is not None

    def signup(self, username: str, pin: str, question: str, answer: str) -> dict:
        username = self._username(username)
        pin = self._pin(pin)
        question = " ".join(question.strip().split())
        if len(question) < 5 or len(question) > 200:
            raise AuthError("Enter a recovery question between 5 and 200 characters.", 422)
        answer = self._answer(answer)
        pin_salt, answer_salt = secrets.token_hex(16), secrets.token_hex(16)
        with self._lock, self._connect() as conn:
            if conn.execute("SELECT 1 FROM app_auth LIMIT 1").fetchone():
                raise AuthError("An account already exists. Log in with its PIN.", 409)
            conn.execute(
                "INSERT INTO app_auth (id, username, pin_salt, pin_hash, security_question, answer_salt, answer_hash) VALUES (1, ?, ?, ?, ?, ?, ?)",
                (username, pin_salt, self._hash(pin, pin_salt), question, answer_salt, self._hash(answer, answer_salt)),
            )
        return {"username": username, "token": self._issue_session(username)}

    def _check_lock(self, row) -> None:
        if row["locked_until"]:
            until = datetime.fromisoformat(row["locked_until"])
            if until > datetime.utcnow():
                raise AuthError("Too many failed attempts. Try again in a few minutes.", 429)

    def _record_failure(self, conn, row) -> None:
        attempts = int(row["failed_attempts"]) + 1
        locked_until = (datetime.utcnow() + timedelta(minutes=5)).isoformat(timespec="seconds") if attempts >= 5 else None
        conn.execute("UPDATE app_auth SET failed_attempts = ?, locked_until = ? WHERE id = 1", (attempts, locked_until))

    def login(self, username: str, pin: str) -> dict:
        username = self._username(username)
        pin = self._pin(pin)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM app_auth WHERE id = 1").fetchone()
            if not row:
                raise AuthError("No account exists. Create one first.", 404)
            self._check_lock(row)
            valid = hmac.compare_digest(self._hash(pin, row["pin_salt"]), row["pin_hash"])
            if not valid or row["username"].casefold() != username.casefold():
                self._record_failure(conn, row)
                conn.commit()
                raise AuthError("Username or PIN is incorrect.", 401)
            conn.execute("UPDATE app_auth SET failed_attempts = 0, locked_until = NULL WHERE id = 1")
        return {"username": row["username"], "token": self._issue_session(row["username"])}

    def recovery_question(self, username: str) -> str:
        username = self._username(username)
        with self._connect() as conn:
            row = conn.execute("SELECT username, security_question FROM app_auth WHERE id = 1").fetchone()
        if not row or row["username"].casefold() != username.casefold():
            raise AuthError("Account not found.", 404)
        return row["security_question"]

    def recover_pin(self, username: str, answer: str, new_pin: str) -> dict:
        username = self._username(username)
        answer = self._answer(answer)
        new_pin = self._pin(new_pin)
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM app_auth WHERE id = 1").fetchone()
            if not row or row["username"].casefold() != username.casefold():
                raise AuthError("Account not found.", 404)
            self._check_lock(row)
            valid = hmac.compare_digest(self._hash(answer, row["answer_salt"]), row["answer_hash"])
            if not valid:
                self._record_failure(conn, row)
                conn.commit()
                raise AuthError("Recovery answer is incorrect.", 401)
            salt = secrets.token_hex(16)
            conn.execute("UPDATE app_auth SET pin_salt = ?, pin_hash = ?, failed_attempts = 0, locked_until = NULL WHERE id = 1", (salt, self._hash(new_pin, salt)))
        return self.login(username, new_pin)

    def validate_session(self, token: str | None) -> str | None:
        if not token:
            return None
        item = self._sessions.get(token)
        if not item:
            return None
        username, expiry = item
        if expiry <= datetime.utcnow():
            self._sessions.pop(token, None)
            return None
        return username


auth_service = AuthService()
