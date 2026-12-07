from __future__ import annotations

from datetime import date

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


def _base_orchestrator() -> JobEligibilityOrchestrator:
    return JobEligibilityOrchestrator()


def test_mandatory_scenario_1_candidate_satisfies_all_requirements():
    """Positive: Candidate satisfies all mandatory skills, experience, auth, location & education."""
    req = EligibilityRequest(
        evaluation_date=date(2026, 12, 7),
        candidate=CandidateProfile(
            candidate_id="syn-cand-001",
            skills=["Python", "FastAPI", "Docker", "PostgreSQL", "PyTorch"],
            work_experience=[
                WorkExperienceEntry(role="ML Engineer", start_date="2023-01", end_date="2026-12")
            ],
            education=[
                EducationEntry(degree="Bachelor of Science", field_of_study="Computer Science")
            ],
            preferred_locations=["Remote", "Jakarta"],
            notice_period="2 weeks",
            work_authorization=WorkAuthorizationInput(
                authorized_countries=["Indonesia", "Singapore"],
                requires_sponsorship=False,
            ),
        ),
        job=JobDescription(
            job_id="syn-job-001",
            title="AI Engineer",
            mandatory_skills=["Python", "FastAPI", "Docker", "SQL"],
            preferred_skills=["PyTorch"],
            minimum_experience_years=3.0,
            location=LocationRequirement(work_mode=WorkMode.REMOTE, remote_worldwide=True),
            educational_qualifications=EducationRequirement(
                minimum_degree="Bachelor", required_fields=["Computer Science"]
            ),
            employment_restrictions=["No visa sponsorship"],
            max_notice_period_days=30,
            notice_period_mandatory=True,
        ),
    )
    resp = _base_orchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.ELIGIBLE
    assert resp.confidence_score >= 0.90
    assert resp.missing_qualifications == []
    assert resp.skill_match_ratio == 1.0
    assert len(resp.workflow_trace) == 5


def test_mandatory_scenario_2_strong_skill_match_but_insufficient_experience():
    """Negative: 100% skill match MUST NOT override insufficient mandatory experience."""
    req = EligibilityRequest(
        evaluation_date=date(2026, 12, 7),
        candidate=CandidateProfile(
            skills=["Python", "PyTorch", "FastAPI", "Docker", "Kubernetes", "LangGraph"],
            total_experience_years=1.5,
            education=[EducationEntry(degree="Master", field_of_study="Computer Science")],
            preferred_locations=["Remote"],
            work_authorization=WorkAuthorizationInput(
                authorized_countries=["United States"], requires_sponsorship=False
            ),
        ),
        job=JobDescription(
            title="Senior AI Platform Engineer",
            mandatory_skills=["Python", "PyTorch", "FastAPI", "Docker"],
            minimum_experience_years=5.0,
            location=LocationRequirement(work_mode=WorkMode.REMOTE, remote_worldwide=True),
        ),
    )
    resp = _base_orchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert resp.skill_match_ratio == 1.0
    assert any("Insufficient experience" in m for m in resp.missing_qualifications)
    assert resp.confidence_score >= 0.85


def test_mandatory_scenario_3_missing_work_authorization_yields_needs_review():
    """Incomplete: Missing work authorization on a restricted role MUST return NEEDS_REVIEW."""
    req = EligibilityRequest(
        evaluation_date=date(2026, 12, 7),
        candidate=CandidateProfile(
            skills=["Python", "FastAPI", "Docker"],
            total_experience_years=3.0,
            preferred_locations=["United States"],
            work_authorization=None,
        ),
        job=JobDescription(
            title="Backend AI Engineer",
            mandatory_skills=["Python", "FastAPI"],
            minimum_experience_years=2.0,
            location=LocationRequirement(work_mode=WorkMode.REMOTE, countries=["United States"]),
            employment_restrictions=["Must be authorized to work in the United States"],
        ),
    )
    resp = _base_orchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NEEDS_REVIEW
    assert any("work authorization" in u.lower() for u in resp.unresolved_information)
    assert resp.confidence_score < 0.80


def test_overlapping_work_experience_intervals_not_double_counted():
    """Boundary: Overlapping freelance & full-time roles are merged in O(N log N), not summed."""
    req = EligibilityRequest(
        evaluation_date=date(2026, 12, 7),
        candidate=CandidateProfile(
            skills=["Python", "Docker"],
            work_experience=[
                WorkExperienceEntry(
                    role="AI Intern", start_date="2025-01-01", end_date="2026-01-01"
                ),
                WorkExperienceEntry(
                    role="Part-time ML Dev", start_date="2025-03-01", end_date="2025-12-01"
                ),
            ],
        ),
        job=JobDescription(
            title="Mid ML Engineer",
            mandatory_skills=["Python", "Docker"],
            minimum_experience_years=1.5,
        ),
    )
    resp = _base_orchestrator().evaluate(req)
    # Merged span is 1.0 yr (2025-01-01 to 2026-01-01), NOT 1.75 yrs
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert any("1.0 years" in m for m in resp.missing_qualifications)


def test_dag_implication_and_anti_alias_guardrails():
    """Accuracy: PyTorch implies Deep Learning (one-way), while Java NEVER matches JavaScript."""
    req_pass = EligibilityRequest(
        candidate=CandidateProfile(skills=["PyTorch", "FastAPI"], total_experience_years=2.0),
        job=JobDescription(
            title="Applied AI Intern",
            mandatory_skills=["Deep Learning", "Python"],
            minimum_experience_years=1.0,
        ),
    )
    resp_pass = _base_orchestrator().evaluate(req_pass)
    assert resp_pass.decision == EligibilityDecision.ELIGIBLE
    assert any("specialization 'PyTorch'" in r for r in resp_pass.supporting_reasons)

    req_anti = EligibilityRequest(
        candidate=CandidateProfile(skills=["Java", "C"], total_experience_years=4.0),
        job=JobDescription(
            title="Frontend & Systems Engineer",
            mandatory_skills=["JavaScript", "C++"],
            minimum_experience_years=2.0,
        ),
    )
    resp_anti = _base_orchestrator().evaluate(req_anti)
    assert resp_anti.decision == EligibilityDecision.NOT_ELIGIBLE
    assert resp_anti.skill_match_ratio == 0.0


def test_exact_experience_boundary_and_empty_skills_no_zero_division():
    """Boundary: Exact threshold 3.0 == 3.0 passes; 2.99 fails; empty mandatory_skills safe."""
    req_exact = EligibilityRequest(
        candidate=CandidateProfile(skills=[], total_experience_years=3.0),
        job=JobDescription(
            title="Generalist Role", mandatory_skills=[], minimum_experience_years=3.0
        ),
    )
    resp_exact = _base_orchestrator().evaluate(req_exact)
    assert resp_exact.decision == EligibilityDecision.ELIGIBLE
    assert resp_exact.skill_match_ratio == 1.0

    req_below = EligibilityRequest(
        candidate=CandidateProfile(skills=[], total_experience_years=2.99),
        job=JobDescription(
            title="Generalist Role", mandatory_skills=[], minimum_experience_years=3.0
        ),
    )
    resp_below = _base_orchestrator().evaluate(req_below)
    assert resp_below.decision == EligibilityDecision.NOT_ELIGIBLE


def test_education_hierarchy_and_mandatory_notice_period_rejection():
    """Negative: Bachelor below required Master + notice period exceeding mandatory cap."""
    req = EligibilityRequest(
        candidate=CandidateProfile(
            skills=["Python"],
            total_experience_years=3.0,
            education=[EducationEntry(degree="Bachelor", field_of_study="Computer Science")],
            notice_period="90 days",
        ),
        job=JobDescription(
            title="Research Scientist",
            mandatory_skills=["Python"],
            minimum_experience_years=2.0,
            educational_qualifications=EducationRequirement(
                minimum_degree="Master", is_mandatory=True
            ),
            max_notice_period_days=30,
            notice_period_mandatory=True,
        ),
    )
    resp = _base_orchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert len(resp.missing_qualifications) == 2


def test_sponsorship_hard_restriction_disqualifies_candidate():
    """Negative: Candidate requires sponsorship when job explicitly states no sponsorship."""
    req = EligibilityRequest(
        candidate=CandidateProfile(
            skills=["Python", "Docker", "Kubernetes"],
            total_experience_years=4.0,
            work_authorization=WorkAuthorizationInput(
                authorized_countries=["Indonesia"],
                requires_sponsorship=True,
            ),
        ),
        job=JobDescription(
            title="US Cloud ML Engineer",
            mandatory_skills=["Python", "Docker"],
            minimum_experience_years=2.0,
            location=LocationRequirement(work_mode=WorkMode.REMOTE, countries=["United States"]),
            employment_restrictions=["No visa sponsorship", "Must be authorized to work in US"],
        ),
    )
    resp = _base_orchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert any("sponsorship" in m.lower() for m in resp.missing_qualifications)
