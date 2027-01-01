"""RBAC + OAuth2 for the RAG service.

Local dev issuer: HMAC-SHA256 signed JWTs (no external IdP, no paid service).
Swap `verify_token`'s issuer checks for a real IdP (e.g. Keycloak) when the
backend is built — the token contract (claims: sub, role, aud, exp, iss) is
the same.
"""
import base64
import hashlib
import hmac
import json
import time
import uuid

from . import config


class AuthError(Exception):
    pass


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def issue_token(sub: str, role: str, ttl: int | None = None) -> str:
    """Mint a signed access token for user `sub` with the given role (JWT, HS256)."""
    if role not in ("student", "faculty", "admin"):
        raise AuthError(f"unknown role: {role}")
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    claims = {
        "iss": config.OAUTH_ISSUER, "aud": config.OAUTH_AUDIENCE,
        "sub": sub, "role": role, "jti": uuid.uuid4().hex,
        "iat": now, "exp": now + (ttl or config.OAUTH_TTL_SECONDS),
    }
    h = _b64url(json.dumps(header).encode())
    p = _b64url(json.dumps(claims).encode())
    signing_input = f"{h}.{p}"
    sig = _b64url(hmac.new(config.OAUTH_SECRET.encode(), signing_input.encode(), hashlib.sha256).digest())
    return f"{h}.{p}.{sig}"


def verify_token(token: str) -> dict:
    """Validate signature, expiry, audience and issuer. Returns the claims."""
    parts = token.split(".")
    if len(parts) != 3:
        raise AuthError("malformed token")
    h, p, sig = parts
    expect = _b64url(hmac.new(config.OAUTH_SECRET.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expect):
        raise AuthError("bad signature")
    claims = json.loads(_b64url_decode(p))
    if claims.get("exp", 0) < time.time():
        raise AuthError("token expired")
    if claims.get("aud") != config.OAUTH_AUDIENCE or claims.get("iss") != config.OAUTH_ISSUER:
        raise AuthError("token not for this service")
    return claims


def allowed_categories(role: str) -> set[str] | None:
    """Return the set of doc categories this role may see; None = unrestricted."""
    if role == "admin":
        return None
    allowed = set(config.ROLE_ALLOWED.get(role, set()))
    # ads and PII notice-board content are never served, even to faculty
    allowed -= {"07_Admission_Ads", "08_Notice_Board"}
    return allowed


def effective_role(role: str, allowed: set[str] | None) -> str:
    """Downgrade any role that cannot see the requested categories."""
    if allowed is None:
        return role
    for r, cats in config.ROLE_ALLOWED.items():
        if r == role:
            return r
    return "student"
