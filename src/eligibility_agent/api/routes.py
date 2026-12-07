from __future__ import annotations

import sqlite3
import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from eligibility_agent.domain.models import (
    AuditRecordPublic,
    EligibilityRequest,
    EligibilityResponse,
    EvaluationSummary,
)
from eligibility_agent.security.auth import CurrentUser, get_current_user, get_db_connection
from eligibility_agent.storage.repository import TenantScopedEvaluationRepository
from eligibility_agent.workflow.orchestrator import JobEligibilityOrchestrator

router = APIRouter()


def get_orchestrator(request: Request) -> JobEligibilityOrchestrator:
    return request.app.state.orchestrator


@router.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "intelligent-job-eligibility-agent"}


@router.post(
    "/api/v1/evaluations",
    response_model=EligibilityResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Eligibility"],
    summary="Evaluate candidate eligibility and persist scoped to authenticated user",
)
def create_evaluation(
    payload: EligibilityRequest,
    user: CurrentUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db_connection),
    orchestrator: JobEligibilityOrchestrator = Depends(get_orchestrator),
) -> EligibilityResponse:
    t0 = time.perf_counter()
    result = orchestrator.evaluate(payload)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    repo = TenantScopedEvaluationRepository(conn, owner_id=user.id)
    return repo.save_evaluation_with_audit(payload, result, latency_ms=latency_ms)


@router.post(
    "/api/v1/evaluations/dry-run",
    response_model=EligibilityResponse,
    tags=["Eligibility"],
    summary="Stateless eligibility evaluation without database persistence",
)
def dry_run_evaluation(
    payload: EligibilityRequest,
    _user: CurrentUser = Depends(get_current_user),
    orchestrator: JobEligibilityOrchestrator = Depends(get_orchestrator),
) -> EligibilityResponse:
    return orchestrator.evaluate(payload)


@router.get(
    "/api/v1/evaluations",
    response_model=list[EvaluationSummary],
    tags=["Eligibility"],
    summary="List evaluations owned by the authenticated user",
)
def list_evaluations(
    limit: int = Query(default=50, ge=1, le=200),
    user: CurrentUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db_connection),
) -> list[EvaluationSummary]:
    repo = TenantScopedEvaluationRepository(conn, owner_id=user.id)
    return repo.list_mine(limit=limit)


@router.get(
    "/api/v1/evaluations/{evaluation_id}",
    response_model=EligibilityResponse,
    tags=["Eligibility"],
    summary="Fetch a single evaluation owned by the authenticated user (404 on cross-user access)",
)
def get_evaluation(
    evaluation_id: str,
    user: CurrentUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db_connection),
) -> EligibilityResponse:
    repo = TenantScopedEvaluationRepository(conn, owner_id=user.id)
    record = repo.get_by_id(evaluation_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation not found.")
    return record


@router.get(
    "/api/v1/evaluations/{evaluation_id}/audit",
    response_model=AuditRecordPublic,
    tags=["Audit"],
    summary="Fetch PII-redacted audit trace for an evaluation owned by the authenticated user",
)
def get_evaluation_audit(
    evaluation_id: str,
    user: CurrentUser = Depends(get_current_user),
    conn: sqlite3.Connection = Depends(get_db_connection),
) -> AuditRecordPublic:
    repo = TenantScopedEvaluationRepository(conn, owner_id=user.id)
    audit = repo.get_audit_by_evaluation_id(evaluation_id)
    if audit is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Audit record not found.")
    return audit
