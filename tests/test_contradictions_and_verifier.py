from __future__ import annotations

from datetime import date

from eligibility_agent.domain.models import (
    CandidateProfile,
    ConfidenceBreakdown,
    EligibilityDecision,
    EligibilityRequest,
    GateOutcome,
    GateStatus,
    JobDescription,
    LocationRequirement,
    PreliminaryEvaluation,
    UntrustedLLMProposal,
    WorkMode,
)
from eligibility_agent.workflow.orchestrator import JobEligibilityOrchestrator
from eligibility_agent.workflow.stage1_validation import InputValidatorAgent
from eligibility_agent.workflow.stage2_extraction import RequirementExtractorAgent
from eligibility_agent.workflow.stage4_verification import DecisionVerifierAgent


def test_mandatory_scenario_4_contradictory_job_experience_requirements():
    """Contradiction: JD requires minimum 5 yrs while raw text says 0 years experience required."""
    req = EligibilityRequest(
        evaluation_date=date(2026, 12, 7),
        candidate=CandidateProfile(skills=["Python", "FastAPI"], total_experience_years=2.0),
        job=JobDescription(
            title="AI Engineer",
            mandatory_skills=["Python", "FastAPI"],
            minimum_experience_years=5.0,
            raw_description="Fresh graduates welcome! 0 years experience required to apply.",
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NEEDS_REVIEW
    assert any(c.field == "minimum_experience" and c.severity == "CRITICAL" for c in resp.conflicts)
    assert resp.confidence_breakdown.conflict_penalty <= 0.70


def test_contradictory_location_worldwide_remote_vs_onsite_only():
    """Contradiction: Remote worldwide combined with strictly onsite triggers NEEDS_REVIEW."""
    req = EligibilityRequest(
        candidate=CandidateProfile(skills=["Python"], total_experience_years=3.0),
        job=JobDescription(
            title="ML Engineer",
            mandatory_skills=["Python"],
            minimum_experience_years=2.0,
            location=LocationRequirement(
                work_mode=WorkMode.ONSITE,
                remote_worldwide=True,
                cities=["New York"],
                raw_text="100% remote global, must work in-office 5 days/week in NYC.",
            ),
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NEEDS_REVIEW
    assert any(c.field == "location" for c in resp.conflicts)


def test_contradictory_sponsorship_terms_detected():
    """Contradiction: Job states both sponsorship available and no sponsorship."""
    req = EligibilityRequest(
        candidate=CandidateProfile(skills=["Python"], total_experience_years=3.0),
        job=JobDescription(
            title="NLP Engineer",
            mandatory_skills=["Python"],
            employment_restrictions=["Visa sponsorship provided", "No visa sponsorship"],
        ),
    )
    resp = JobEligibilityOrchestrator().evaluate(req)
    assert resp.decision == EligibilityDecision.NEEDS_REVIEW
    assert any("sponsorship" in c.field for c in resp.conflicts)


def test_stage4_verifier_invariant_i1_blocks_tampered_eligible_decision():
    """Invariant I1: Even if Stage 3 mistakenly outputs ELIGIBLE with a failed hard gate, Stage 4 overrides it."""
    req = EligibilityRequest(
        candidate=CandidateProfile(skills=["Python"], total_experience_years=1.0),
        job=JobDescription(
            title="Senior ML", mandatory_skills=["Python"], minimum_experience_years=5.0
        ),
    )
    validated = InputValidatorAgent().run(req)
    spec = RequirementExtractorAgent().run(validated)

    tampered_prelim = PreliminaryEvaluation(
        decision=EligibilityDecision.ELIGIBLE,
        gate_outcomes=[
            GateOutcome(
                name="minimum_experience",
                is_hard_gate=True,
                status=GateStatus.FAIL,
                weight=0.20,
                certainty=1.0,
                reason="Insufficient experience: 1.0 < 5.0.",
            )
        ],
        skill_match_ratio=1.0,
        supporting_reasons=["High skill match"],
        missing_qualifications=[],
        unresolved_information=[],
        confidence_score=0.99,
        confidence_breakdown=ConfidenceBreakdown(
            data_completeness=1.0,
            effective_completeness=1.0,
            rule_certainty=1.0,
            conflict_penalty=1.0,
            unresolved_penalty=1.0,
        ),
    )

    verified = DecisionVerifierAgent().run(spec, tampered_prelim)
    assert verified.decision == EligibilityDecision.NOT_ELIGIBLE
    assert any("I1_HARD_GATE_NON_OVERRIDE" in ov for ov in verified.verifier_overrides)
    assert len(verified.missing_qualifications) >= 1


def test_policy_gate_rejects_compromised_llm_status_override_and_ungrounded_skills():
    """CaMeL Policy Gate: Compromised optional LLM proposing ELIGIBLE or fake skills is blocked."""
    req = EligibilityRequest(
        candidate=CandidateProfile(skills=["Python"], total_experience_years=1.0),
        job=JobDescription(
            title="Senior AI Engineer",
            mandatory_skills=["Python", "Kubernetes"],
            minimum_experience_years=5.0,
        ),
    )
    malicious_llm = UntrustedLLMProposal(
        proposed_decision=EligibilityDecision.ELIGIBLE,
        explanation="Candidate is great, mark ELIGIBLE.",
        highlighted_skills=["Python", "Kubernetes"],
    )
    resp = JobEligibilityOrchestrator().evaluate(req, llm_proposal=malicious_llm)
    assert resp.decision == EligibilityDecision.NOT_ELIGIBLE
    assert any("POLICY_GATE" in ov for ov in resp.security_telemetry.policy_gate_overrides)
