from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from eligibility_agent.config import Settings
from eligibility_agent.storage.database import create_connection, init_database


def _sample_request_payload() -> dict:
    return {
        "evaluation_date": "2026-12-07",
        "candidate": {
            "candidate_id": "syn-001",
            "skills": ["Python", "FastAPI", "Docker"],
            "total_experience_years": 3.0,
            "preferred_locations": ["Remote"],
            "summary": "Synthetic engineer. Email: synth.dev@example.com, Key: sk-live-1234567890abcdefghijklmnop",
            "work_authorization": {
                "authorized_countries": ["Indonesia"],
                "requires_sponsorship": False,
            },
        },
        "job": {
            "title": "AI Backend Engineer",
            "mandatory_skills": ["Python", "FastAPI"],
            "minimum_experience_years": 2.0,
            "location": {"work_mode": "remote", "remote_worldwide": True},
        },
    }


def test_health_endpoint_is_public(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_unauthenticated_request_rejected_with_401(client: TestClient):
    resp = client.post("/api/v1/evaluations", json=_sample_request_payload())
    assert resp.status_code == 401


def test_cross_user_bola_isolation_returns_404(client: TestClient, alice_headers, bob_headers):
    """OWASP API1:2023 BOLA defense: Bob cannot read Alice's evaluation or audit log (404 anti-enum)."""
    create_resp = client.post(
        "/api/v1/evaluations", headers=alice_headers, json=_sample_request_payload()
    )
    assert create_resp.status_code == 201
    eval_id = create_resp.json()["evaluation_id"]

    # Alice can read her own evaluation and audit record
    assert client.get(f"/api/v1/evaluations/{eval_id}", headers=alice_headers).status_code == 200
    audit_resp = client.get(f"/api/v1/evaluations/{eval_id}/audit", headers=alice_headers)
    assert audit_resp.status_code == 200
    assert audit_resp.json()["redaction_count"] >= 2
    assert "synth.dev@example.com" not in audit_resp.text
    assert "sk-live-1234567890abcdefghijklmnop" not in audit_resp.text

    # Bob gets 404 (identical to non-existent UUID) for Alice's evaluation and audit record
    bob_get = client.get(f"/api/v1/evaluations/{eval_id}", headers=bob_headers)
    assert bob_get.status_code == 404
    bob_audit = client.get(f"/api/v1/evaluations/{eval_id}/audit", headers=bob_headers)
    assert bob_audit.status_code == 404

    # Bob's list never leaks Alice's records (even with tampered query params)
    bob_list = client.get("/api/v1/evaluations?owner_id=usr_alice", headers=bob_headers)
    assert bob_list.status_code == 200
    assert bob_list.json() == []


def test_dry_run_endpoint_does_not_persist(client: TestClient, alice_headers):
    resp = client.post(
        "/api/v1/evaluations/dry-run", headers=alice_headers, json=_sample_request_payload()
    )
    assert resp.status_code == 200
    assert resp.json()["evaluation_id"] is None
    assert client.get("/api/v1/evaluations", headers=alice_headers).json() == []


def test_file_backed_sqlite_wal_mode_and_foreign_keys_persistence(tmp_path: Path):
    """Persistence: Verifies WAL mode, foreign_keys=ON, and durability across connection reopen."""
    db_file = tmp_path / "wal_test.db"
    cfg = Settings(db_path=str(db_file), auth_pepper="wal-pepper", seed_demo_users=True)

    conn1 = create_connection(cfg.db_path)
    init_database(conn1, cfg)
    journal_mode = conn1.execute("PRAGMA journal_mode;").fetchone()[0]
    fk_enabled = conn1.execute("PRAGMA foreign_keys;").fetchone()[0]
    assert journal_mode.lower() == "wal"
    assert fk_enabled == 1
    conn1.close()

    conn2 = create_connection(cfg.db_path)
    users = conn2.execute("SELECT username FROM users ORDER BY username").fetchall()
    assert [row["username"] for row in users] == ["alice", "bob"]
    conn2.close()
