from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from eligibility_agent.config import Settings
from eligibility_agent.security.auth import hash_api_key

DB_LOCK = threading.RLock()

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id          TEXT PRIMARY KEY,
    username    TEXT NOT NULL UNIQUE,
    token_hash  TEXT NOT NULL UNIQUE,
    is_active   INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eligibility_evaluations (
    id                 TEXT PRIMARY KEY,
    owner_id           TEXT NOT NULL,
    job_title          TEXT NOT NULL,
    decision           TEXT NOT NULL CHECK (decision IN ('ELIGIBLE', 'NOT_ELIGIBLE', 'NEEDS_REVIEW')),
    confidence_score   REAL NOT NULL CHECK (confidence_score >= 0.0 AND confidence_score <= 1.0),
    response_json      TEXT NOT NULL,
    created_at         TEXT NOT NULL,
    FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_evals_owner_id ON eligibility_evaluations(owner_id, id);
CREATE INDEX IF NOT EXISTS idx_evals_owner_time ON eligibility_evaluations(owner_id, created_at DESC);

CREATE TABLE IF NOT EXISTS audit_logs (
    id                     TEXT PRIMARY KEY,
    owner_id               TEXT NOT NULL,
    evaluation_id          TEXT,
    event_type             TEXT NOT NULL,
    input_sha256           TEXT NOT NULL,
    redacted_trace_json    TEXT NOT NULL,
    redaction_count        INTEGER NOT NULL DEFAULT 0,
    latency_ms             INTEGER NOT NULL,
    created_at             TEXT NOT NULL,
    FOREIGN KEY (owner_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_audit_owner_eval ON audit_logs(owner_id, evaluation_id);
CREATE INDEX IF NOT EXISTS idx_audit_owner_time ON audit_logs(owner_id, created_at DESC);
"""


def create_connection(db_path: str) -> sqlite3.Connection:
    is_memory = db_path == ":memory:"
    if not is_memory:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    if not is_memory:
        conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_database(conn: sqlite3.Connection, settings: Settings) -> None:
    conn.executescript(SCHEMA_SQL)
    if settings.seed_demo_users:
        seed_demo_users(conn, settings)
    conn.commit()


def seed_demo_users(conn: sqlite3.Connection, settings: Settings) -> None:
    now = datetime.now(timezone.utc).isoformat()
    demo_users = [
        ("usr_alice", "alice", hash_api_key(settings.demo_alice_key, settings.auth_pepper)),
        ("usr_bob", "bob", hash_api_key(settings.demo_bob_key, settings.auth_pepper)),
    ]
    for user_id, username, token_hash in demo_users:
        conn.execute(
            """
            INSERT INTO users (id, username, token_hash, is_active, created_at)
            VALUES (?, ?, ?, 1, ?)
            ON CONFLICT(id) DO UPDATE SET token_hash = excluded.token_hash
            """,
            (user_id, username, token_hash, now),
        )
