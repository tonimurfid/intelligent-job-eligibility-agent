from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EligibilityDecision(str, Enum):
    ELIGIBLE = "ELIGIBLE"
    NOT_ELIGIBLE = "NOT_ELIGIBLE"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class GateStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class WorkMode(str, Enum):
    REMOTE = "remote"
    HYBRID = "hybrid"
    ONSITE = "onsite"
    UNSPECIFIED = "unspecified"


class DegreeLevel(int, Enum):
    NONE = 0
    HIGH_SCHOOL = 1
    ASSOCIATE = 2
    BACHELOR = 3
    MASTER = 4
    PHD = 5


class WorkExperienceEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    role: str = Field(..., min_length=1, max_length=200)
    company: str | None = Field(default=None, max_length=200)
    start_date: str = Field(..., description="YYYY-MM or YYYY-MM-DD")
    end_date: str | None = Field(default=None, description="YYYY-MM, YYYY-MM-DD, or 'present'")
    is_relevant: bool = True


class EducationEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    degree: str = Field(..., min_length=1, max_length=120)
    field_of_study: str | None = Field(default=None, max_length=160)
    graduation_year: int | None = Field(default=None, ge=1950, le=2040)


class WorkAuthorizationInput(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    authorized_countries: list[str] = Field(default_factory=list, max_length=30)
    citizenship_countries: list[str] | None = Field(default=None, max_length=10)
    requires_sponsorship: bool | None = None
    visa_status: str | None = Field(default=None, max_length=120)
    has_security_clearance: bool | None = None


class CandidateProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    candidate_id: str | None = Field(default=None, max_length=120)
    skills: list[str] = Field(default_factory=list, max_length=100)
    work_experience: list[WorkExperienceEntry] = Field(default_factory=list, max_length=40)
    total_experience_years: float | None = Field(default=None, ge=0.0, le=60.0)
    education: list[EducationEntry] = Field(default_factory=list, max_length=10)
    preferred_locations: list[str] = Field(default_factory=list, max_length=30)
    willing_to_relocate: bool = False
    notice_period: str | None = Field(default=None, max_length=80)
    work_authorization: WorkAuthorizationInput | None = None
    summary: str | None = Field(default=None, max_length=5000)


class LocationRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    work_mode: WorkMode = WorkMode.UNSPECIFIED
    countries: list[str] = Field(default_factory=list, max_length=30)
    cities: list[str] = Field(default_factory=list, max_length=30)
    remote_worldwide: bool = False
    raw_text: str | None = Field(default=None, max_length=500)


class EducationRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    minimum_degree: str | None = Field(default=None, max_length=120)
    required_fields: list[str] = Field(default_factory=list, max_length=20)
    allow_equivalent_experience: bool = False
    is_mandatory: bool = True


class JobDescription(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    job_id: str | None = Field(default=None, max_length=120)
    title: str = Field(..., min_length=1, max_length=200)
    mandatory_skills: list[str] = Field(default_factory=list, max_length=60)
    preferred_skills: list[str] = Field(default_factory=list, max_length=60)
    minimum_experience_years: float | None = Field(default=None, ge=0.0, le=40.0)
    location: LocationRequirement | None = None
    educational_qualifications: EducationRequirement | None = None
    employment_restrictions: list[str] = Field(default_factory=list, max_length=30)
    max_notice_period_days: int | None = Field(default=None, ge=0, le=365)
    notice_period_mandatory: bool = False
    raw_description: str | None = Field(default=None, max_length=8000)


class EligibilityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    candidate: CandidateProfile
    job: JobDescription
    evaluation_date: date | None = None


class ConflictRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    field: str
    severity: Literal["CRITICAL", "MINOR"]
    description: str


class SkillMatchDetail(BaseModel):
    model_config = ConfigDict(frozen=True)

    required_skill: str
    canonical_required: str
    matched: bool
    matched_via: str | None = None
    match_method: Literal["exact", "alias", "dag_implication", "fuzzy", "none"] = "none"
    certainty: float = Field(ge=0.0, le=1.0)


class SecurityTelemetry(BaseModel):
    model_config = ConfigDict(frozen=True)

    injection_detected: bool = False
    risk_level: Literal["none", "low", "medium", "high"] = "none"
    signals: list[str] = Field(default_factory=list)
    pii_redacted_categories: list[str] = Field(default_factory=list)
    policy_gate_overrides: list[str] = Field(default_factory=list)


class StageTraceEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    stage: str
    status: Literal["ok", "warning", "overridden"]
    duration_ms: float
    summary: str


class ValidatedContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate: CandidateProfile
    job: JobDescription
    evaluation_date: date
    input_warnings: list[str] = Field(default_factory=list)
    security_telemetry: SecurityTelemetry = Field(default_factory=SecurityTelemetry)


class ExtractedRestrictions(BaseModel):
    model_config = ConfigDict(frozen=True)

    requires_work_auth_countries: list[str] = Field(default_factory=list)
    sponsorship_available: bool | None = None
    requires_citizenship_countries: list[str] = Field(default_factory=list)
    requires_security_clearance: bool = False
    complex_conditional_clauses: list[str] = Field(default_factory=list)
    extraction_certainty: float = Field(default=1.0, ge=0.0, le=1.0)
    extraction_source: Literal["deterministic", "llm_enriched"] = "deterministic"


class NormalizedEligibilitySpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    validated: ValidatedContext
    candidate_experience_years: float | None = None
    experience_source: Literal["intervals", "explicit", "none"] = "none"
    candidate_notice_days: int | None = None
    candidate_highest_degree: DegreeLevel = DegreeLevel.NONE
    candidate_fields_of_study: list[str] = Field(default_factory=list)
    job_required_degree: DegreeLevel = DegreeLevel.NONE
    job_required_fields: list[str] = Field(default_factory=list)
    skill_matches: list[SkillMatchDetail] = Field(default_factory=list)
    preferred_skill_matches: list[SkillMatchDetail] = Field(default_factory=list)
    restrictions: ExtractedRestrictions = Field(default_factory=ExtractedRestrictions)
    conflicts: list[ConflictRecord] = Field(default_factory=list)
    extraction_notes: list[str] = Field(default_factory=list)


class GateOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    is_hard_gate: bool
    status: GateStatus
    weight: float = Field(ge=0.0, le=1.0)
    certainty: float = Field(ge=0.0, le=1.0)
    reason: str
    conflict_affected: bool = False


class ConfidenceBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True)

    data_completeness: float = Field(ge=0.0, le=1.0)
    effective_completeness: float = Field(ge=0.0, le=1.0)
    rule_certainty: float = Field(ge=0.0, le=1.0)
    conflict_penalty: float = Field(ge=0.0, le=1.0)
    unresolved_penalty: float = Field(ge=0.0, le=1.0)
    formula: str = (
        "round(clip(effective_completeness * rule_certainty "
        "* conflict_penalty * unresolved_penalty, 0.0, 1.0), 4)"
    )


class PreliminaryEvaluation(BaseModel):
    model_config = ConfigDict(frozen=True)

    decision: EligibilityDecision
    gate_outcomes: list[GateOutcome]
    skill_match_ratio: float = Field(ge=0.0, le=1.0)
    supporting_reasons: list[str] = Field(default_factory=list)
    missing_qualifications: list[str] = Field(default_factory=list)
    unresolved_information: list[str] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_breakdown: ConfidenceBreakdown


class UntrustedLLMProposal(BaseModel):
    """Schema for optional external LLM proposals — never trusted without Stage 4 Policy Gate."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    proposed_decision: EligibilityDecision
    explanation: str = Field(max_length=800)
    highlighted_skills: list[str] = Field(default_factory=list, max_length=25)


class VerifiedDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    decision: EligibilityDecision
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_breakdown: ConfidenceBreakdown
    skill_match_ratio: float = Field(ge=0.0, le=1.0)
    supporting_reasons: list[str]
    missing_qualifications: list[str]
    unresolved_information: list[str]
    gate_outcomes: list[GateOutcome]
    conflicts: list[ConflictRecord]
    verifier_overrides: list[str] = Field(default_factory=list)
    llm_proposal_rejected: bool = False


class EligibilityResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    evaluation_id: str | None = None
    job_title: str
    decision: EligibilityDecision
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_breakdown: ConfidenceBreakdown
    skill_match_ratio: float = Field(ge=0.0, le=1.0)
    supporting_reasons: list[str]
    missing_qualifications: list[str]
    unresolved_information: list[str]
    conflicts: list[ConflictRecord]
    security_telemetry: SecurityTelemetry
    workflow_trace: list[StageTraceEntry]
    created_at: str | None = None


class EvaluationSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    evaluation_id: str
    job_title: str
    decision: EligibilityDecision
    confidence_score: float
    created_at: str


class AuditRecordPublic(BaseModel):
    model_config = ConfigDict(frozen=True)

    audit_id: str
    evaluation_id: str | None
    event_type: str
    input_sha256: str
    redaction_count: int
    security_telemetry: SecurityTelemetry
    workflow_trace: list[StageTraceEntry]
    latency_ms: int
    created_at: str
