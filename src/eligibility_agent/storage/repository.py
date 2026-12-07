from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone

from eligibility_agent.domain.models import (
    AuditRecordPublic,
    EligibilityDecision,
    EligibilityRequest,
    EligibilityResponse,
    EvaluationSummary,
    SecurityTelemetry,
    StageTraceEntry,
)
from eligibility_agent.security.pii_redactor import redact_payload
from eligibility_agent.storage.database import DB_LOCK


class TenantScopedEvaluationRepository:
    """
    Repository strictly bound to a verified owner_id from Bearer auth.
    Every read/list query enforces `WHERE ... AND owner_id = ?` so cross-user access
    returns None (404 Not Found) without leaking record existence (OWASP API1:2023).
    """

    def __init__(self, conn: sqlite3.Connection, owner_id: str) -> None:
        self._conn = conn
        self._owner_id = owner_id

    def save_evaluation_with_audit(
        self,
        request: EligibilityRequest,
        response: EligibilityResponse,
        latency_ms: int,
    ) -> EligibilityResponse:
        eval_id = response.evaluation_id or str(uuid.uuid4())
        audit_id = str(uuid.uuid4())
        created_at = response.created_at or datetime.now(timezone.utc).isoformat()

        persisted_response = response.model_copy(
            update={"evaluation_id": eval_id, "created_at": created_at}
        )

        # Hash raw request for correlation without ever persisting raw PII
        raw_json = request.model_dump_json()
        input_sha256 = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()

        # Scrub response & trace payload before persistence (OWASP LLM02:2025)
        scrubbed_resp_dict, resp_redactions = redact_payload(
            persisted_response.model_dump(mode="json")
        )
        trace_payload = {
            "security_telemetry": scrubbed_resp_dict["security_telemetry"],
            "workflow_trace": scrubbed_resp_dict["workflow_trace"],
            "decision": scrubbed_resp_dict["decision"],
            "confidence_score": scrubbed_resp_dict["confidence_score"],
        }
        redaction_count = resp_redactions + len(
            persisted_response.security_telemetry.pii_redacted_categories
        )

        with DB_LOCK, self._conn:
            self._conn.execute(
                """
                INSERT INTO eligibility_evaluations
                    (id, owner_id, job_title, decision, confidence_score, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eval_id,
                    self._owner_id,
                    scrubbed_resp_dict["job_title"],
                    persisted_response.decision.value,
                    persisted_response.confidence_score,
                    json.dumps(scrubbed_resp_dict),
                    created_at,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO audit_logs
                    (id, owner_id, evaluation_id, event_type, input_sha256,
                     redacted_trace_json, redaction_count, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    audit_id,
                    self._owner_id,
                    eval_id,
                    "EVALUATION_RUN",
                    input_sha256,
                    json.dumps(trace_payload),
                    redaction_count,
                    latency_ms,
                    created_at,
                ),
            )

        return EligibilityResponse.model_validate(scrubbed_resp_dict)

    def get_by_id(self, evaluation_id: str) -> EligibilityResponse | None:
        with DB_LOCK:
            row = self._conn.execute(
                """
                SELECT response_json
                FROM eligibility_evaluations
                WHERE id = ? AND owner_id = ?
                """,
                (evaluation_id, self._owner_id),
            ).fetchone()
        if row is None:
            return None
        return EligibilityResponse.model_validate_json(row["response_json"])

    def list_mine(self, limit: int = 50) -> list[EvaluationSummary]:
        with DB_LOCK:
            rows = self._conn.execute(
                """
                SELECT id, job_title, decision, confidence_score, created_at
                FROM eligibility_evaluations
                WHERE owner_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (self._owner_id, max(1, min(limit, 200))),
            ).fetchall()
        return [
            EvaluationSummary(
                evaluation_id=row["id"],
                job_title=row["job_title"],
                decision=EligibilityDecision(row["decision"]),
                confidence_score=row["confidence_score"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_audit_by_evaluation_id(self, evaluation_id: str) -> AuditRecordPublic | None:
        with DB_LOCK:
            row = self._conn.execute(
                """
                SELECT id, evaluation_id, event_type, input_sha256,
                       redacted_trace_json, redaction_count, latency_ms, created_at
                FROM audit_logs
                WHERE evaluation_id = ? AND owner_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (evaluation_id, self._owner_id),
            ).fetchone()
        if row is None:
            return None
        trace_obj = json.loads(row["redacted_trace_json"])
        return AuditRecordPublic(
            audit_id=row["id"],
            evaluation_id=row["evaluation_id"],
            event_type=row["event_type"],
            input_sha256=row["input_sha256"],
            redaction_count=row["redaction_count"],
            security_telemetry=SecurityTelemetry.model_validate(trace_obj["security_telemetry"]),
            workflow_trace=[
                StageTraceEntry.model_validate(entry) for entry in trace_obj["workflow_trace"]
            ],
            latency_ms=row["latency_ms"],
            created_at=row["created_at"],
        )
