from __future__ import annotations

import hashlib
import hmac
import sqlite3
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class CurrentUser:
    id: str
    username: str


def hash_api_key(raw_key: str, pepper: str) -> str:
    return hmac.new(
        pepper.encode("utf-8"),
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_api_key_user(conn: sqlite3.Connection, raw_key: str, pepper: str) -> CurrentUser | None:
    from eligibility_agent.storage.database import DB_LOCK

    expected_digest = hash_api_key(raw_key, pepper)
    with DB_LOCK:
        row = conn.execute(
            "SELECT id, username, token_hash FROM users WHERE token_hash = ? AND is_active = 1",
            (expected_digest,),
        ).fetchone()
    if row is None:
        return None
    if not hmac.compare_digest(row["token_hash"], expected_digest):
        return None
    return CurrentUser(id=row["id"], username=row["username"])


def get_db_connection(request: Request) -> sqlite3.Connection:
    return request.app.state.db_conn


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    conn: sqlite3.Connection = Depends(get_db_connection),
) -> CurrentUser:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    pepper: str = request.app.state.settings.auth_pepper
    user = verify_api_key_user(conn, credentials.credentials, pepper)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user
