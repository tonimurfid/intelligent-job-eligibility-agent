from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date

from fastapi.testclient import TestClient

from eligibility_agent.domain.models import (
    CandidateProfile,
    EducationEntry,
    EducationRequirement,
    EligibilityDecision,
    EligibilityRequest,
    JobDescription,
    LocationRequirement,
    WorkAuthorizationInput,
    WorkExperienceEntry,
    WorkMode,
)
from eligibility_agent.workflow.orchestrator import JobEligibilityOrchestrator
from eligibility_agent.workflow.stage2_extraction import (
    normalize_field_cluster,
    parse_degree_level,
    parse_notice_period_days,
)


def test_audit_regression_preposition_in_never_matches_india():
    """Critical regression: 'authorized to work in the United States' MUST NOT allow India-only auth."""
    req = EligibilityRequest(
        evaluation_date=date(2026, 12, 7),
        candidate=CandidateProfile(
            skills=["Python", "FastAPI"],
            total_experience_years=4.0,
            work_authorization=WorkAuthorizationInput(
                authorized_countries=["India"], requires_sponsorship=False
            ),
        ),
        job=JobDescription(
            title="US Backend Engineer",
            mandatory_skills=["Python", "FastAPI"],
            minimum_experience_years=2.0,
            employment_restrictions=["Must be authorized to work in the United States"],
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert any("united states" in m.lower() for m in resp.missing_qualifications)


def test_audit_regression_no_visa_sponsorship_available_is_not_contradiction():
    """High regression: 'No visa sponsorship available' must disqualify cleanly, not flag conflict."""
    req = EligibilityRequest(
        candidate=CandidateProfile(
            skills=["Python"],
            total_experience_years=3.0,
            work_authorization=WorkAuthorizationInput(
                authorized_countries=["Indonesia"], requires_sponsorship=True
            ),
        ),
        job=JobDescription(
            title="AI Engineer",
            mandatory_skills=["Python"],
            employment_restrictions=["No visa sponsorship available"],
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert resp.conflicts == []
    assert any("sponsorship" in m.lower() for m in resp.missing_qualifications)


def test_audit_regression_citizenship_restriction_blocks_visa_holder():
    """High regression: 'US citizens only' must not be bypassed by H-1B work authorization."""
    req = EligibilityRequest(
        candidate=CandidateProfile(
            skills=["Python"],
            total_experience_years=5.0,
            work_authorization=WorkAuthorizationInput(
                authorized_countries=["United States"],
                citizenship_countries=["Indonesia"],
                visa_status="H-1B",
                requires_sponsorship=False,
            ),
        ),
        job=JobDescription(
            title="Defense AI Engineer",
            mandatory_skills=["Python"],
            employment_restrictions=["US citizens only"],
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert any("citizenship" in m.lower() for m in resp.missing_qualifications)


def test_audit_regression_degree_and_field_word_boundaries_and_missing_field():
    """Medium regression: BS in Systems Engineering != Master; Economics != CS; missing field -> NEEDS_REVIEW."""
    from eligibility_agent.domain.models import DegreeLevel

    assert parse_degree_level("BS") == DegreeLevel.BACHELOR
    assert parse_degree_level("MS") == DegreeLevel.MASTER
    assert parse_degree_level("BS in Systems Engineering") == DegreeLevel.BACHELOR
    assert normalize_field_cluster("Economics") == "business"
    assert normalize_field_cluster("Mathematics") == "stem_quantitative"
    assert normalize_field_cluster("Physics") == "stem_quantitative"

    req = EligibilityRequest(
        candidate=CandidateProfile(
            skills=["Python"],
            total_experience_years=3.0,
            education=[EducationEntry(degree="BS", field_of_study=None)],
        ),
        job=JobDescription(
            title="ML Engineer",
            mandatory_skills=["Python"],
            educational_qualifications=EducationRequirement(
                minimum_degree="BS", required_fields=["Computer Science"], is_mandatory=True
            ),
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NEEDS_REVIEW
    assert any("field of study is missing" in u.lower() for u in resp.unresolved_information)


def test_audit_regression_location_country_alias_and_decimal_notice_period():
    """Medium regression: 'US' matches 'United States' in location; '1.5 months' == 45 days."""
    assert parse_notice_period_days("1.5 months") == 45
    assert parse_notice_period_days("10march") is None

    req = EligibilityRequest(
        candidate=CandidateProfile(
            skills=["Python"],
            total_experience_years=3.0,
            preferred_locations=["New York, US"],
            notice_period="1.5 months",
            work_authorization=WorkAuthorizationInput(
                authorized_countries=["US"], requires_sponsorship=False
            ),
        ),
        job=JobDescription(
            title="AI Engineer",
            mandatory_skills=["Python"],
            location=LocationRequirement(work_mode=WorkMode.HYBRID, countries=["United States"]),
            max_notice_period_days=60,
            notice_period_mandatory=True,
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.ELIGIBLE


def test_audit_regression_unit_testing_does_not_imply_python_and_future_dates_clamped():
    """Low regression: Java dev with 'Unit Testing' does not match Python; future dates are clamped."""
    req = EligibilityRequest(
        evaluation_date=date(2026, 12, 7),
        candidate=CandidateProfile(
            skills=["Java", "Unit Testing"],
            work_experience=[
                WorkExperienceEntry(
                    role="Future Role", start_date="2027-01-01", end_date="2029-01-01"
                )
            ],
        ),
        job=JobDescription(
            title="Python Engineer",
            mandatory_skills=["Python"],
            minimum_experience_years=1.0,
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert resp.skill_match_ratio == 0.0


def test_audit_regression_concurrent_api_reads_and_writes_thread_safe(
    client: TestClient, alice_headers
):
    """High regression: Concurrent POST/GET requests against shared SQLite connection never race."""
    payload = {
        "evaluation_date": "2026-12-07",
        "candidate": {"skills": ["Python"], "total_experience_years": 3.0},
        "job": {
            "title": "ML Engineer",
            "mandatory_skills": ["Python"],
            "minimum_experience_years": 2.0,
        },
    }

    def _post_and_get(_i: int) -> tuple[int, int]:
        r1 = client.post("/api/v1/evaluations", headers=alice_headers, json=payload)
        if r1.status_code != 201:
            return r1.status_code, 0
        eid = r1.json()["evaluation_id"]
        r2 = client.get(f"/api/v1/evaluations/{eid}", headers=alice_headers)
        return r1.status_code, r2.status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_post_and_get, range(12)))

    assert all(r == (201, 200) for r in results)
