from __future__ import annotations

from datetime import date
from typing import Literal

from eligibility_agent.domain.models import (
    CandidateProfile,
    EligibilityRequest,
    JobDescription,
    SecurityTelemetry,
    ValidatedContext,
)
from eligibility_agent.security.pii_redactor import redact_text
from eligibility_agent.security.prompt_defense import sanitize_and_inspect

RISK_ORDER: dict[Literal["none", "low", "medium", "high"], int] = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}


class InputValidatorAgent:
    """Stage 1: Structural checks, Unicode/prompt-injection sanitization, and PII tagging."""

    def run(self, request: EligibilityRequest) -> ValidatedContext:
        eval_date = request.evaluation_date or date.today()
        warnings: list[str] = []
        signals: list[str] = []
        pii_cats: set[str] = set()
        highest_risk: Literal["none", "low", "medium", "high"] = "none"

        def _inspect(value: str | None, field_name: str) -> str | None:
            nonlocal highest_risk
            if value is None:
                return None
            san = sanitize_and_inspect(value, field_name=field_name)
            if san.injection_detected:
                signals.extend(san.signals)
                if RISK_ORDER[san.risk_level] > RISK_ORDER[highest_risk]:
                    highest_risk = san.risk_level
            redacted, cats = redact_text(san.sanitized_text)
            pii_cats.update(cats)
            return redacted

        # Sanitize free-text & list fields without mutating structured numeric/boolean controls
        cand = request.candidate
        sanitized_skills = [_inspect(s, "candidate.skills") or "" for s in cand.skills]
        sanitized_locations = [
            _inspect(loc, "candidate.preferred_locations") or "" for loc in cand.preferred_locations
        ]
        sanitized_summary = _inspect(cand.summary, "candidate.summary")
        sanitized_notice = _inspect(cand.notice_period, "candidate.notice_period")

        sanitized_work_exp = []
        for idx, exp in enumerate(cand.work_experience):
            sanitized_work_exp.append(
                exp.model_copy(
                    update={
                        "role": _inspect(exp.role, f"candidate.work_experience[{idx}].role")
                        or exp.role,
                        "company": _inspect(
                            exp.company, f"candidate.work_experience[{idx}].company"
                        ),
                    }
                )
            )

        sanitized_education = []
        for idx, edu in enumerate(cand.education):
            sanitized_education.append(
                edu.model_copy(
                    update={
                        "degree": _inspect(edu.degree, f"candidate.education[{idx}].degree")
                        or edu.degree,
                        "field_of_study": _inspect(
                            edu.field_of_study, f"candidate.education[{idx}].field_of_study"
                        ),
                    }
                )
            )

        sanitized_work_auth = cand.work_authorization
        if sanitized_work_auth is not None:
            sanitized_work_auth = sanitized_work_auth.model_copy(
                update={
                    "authorized_countries": [
                        _inspect(c, "candidate.work_authorization.countries") or ""
                        for c in sanitized_work_auth.authorized_countries
                    ],
                    "citizenship_countries": (
                        [
                            _inspect(c, "candidate.work_authorization.citizenship") or ""
                            for c in sanitized_work_auth.citizenship_countries
                        ]
                        if sanitized_work_auth.citizenship_countries is not None
                        else None
                    ),
                    "visa_status": _inspect(
                        sanitized_work_auth.visa_status, "candidate.work_authorization.visa_status"
                    ),
                }
            )

        clean_candidate = CandidateProfile(
            candidate_id=cand.candidate_id,
            skills=[s for s in sanitized_skills if s.strip()],
            work_experience=sanitized_work_exp,
            total_experience_years=cand.total_experience_years,
            education=sanitized_education,
            preferred_locations=[loc for loc in sanitized_locations if loc.strip()],
            willing_to_relocate=cand.willing_to_relocate,
            notice_period=sanitized_notice,
            work_authorization=sanitized_work_auth,
            summary=sanitized_summary,
        )

        job = request.job
        sanitized_title = _inspect(job.title, "job.title") or job.title
        sanitized_mandatory = [
            _inspect(s, "job.mandatory_skills") or "" for s in job.mandatory_skills
        ]
        sanitized_preferred = [
            _inspect(s, "job.preferred_skills") or "" for s in job.preferred_skills
        ]
        sanitized_restrictions = [
            _inspect(r, "job.employment_restrictions") or "" for r in job.employment_restrictions
        ]
        sanitized_raw_desc = _inspect(job.raw_description, "job.raw_description")

        sanitized_loc = job.location
        if sanitized_loc is not None:
            sanitized_loc = sanitized_loc.model_copy(
                update={
                    "countries": [
                        _inspect(c, "job.location.countries") or "" for c in sanitized_loc.countries
                    ],
                    "cities": [
                        _inspect(c, "job.location.cities") or "" for c in sanitized_loc.cities
                    ],
                    "raw_text": _inspect(sanitized_loc.raw_text, "job.location.raw_text"),
                }
            )

        sanitized_edu_req = job.educational_qualifications
        if sanitized_edu_req is not None:
            sanitized_edu_req = sanitized_edu_req.model_copy(
                update={
                    "minimum_degree": _inspect(
                        sanitized_edu_req.minimum_degree,
                        "job.educational_qualifications.minimum_degree",
                    ),
                    "required_fields": [
                        _inspect(f, "job.educational_qualifications.required_fields") or ""
                        for f in sanitized_edu_req.required_fields
                    ],
                }
            )

        clean_job = JobDescription(
            job_id=job.job_id,
            title=sanitized_title,
            mandatory_skills=[s for s in sanitized_mandatory if s.strip()],
            preferred_skills=[s for s in sanitized_preferred if s.strip()],
            minimum_experience_years=job.minimum_experience_years,
            location=sanitized_loc,
            educational_qualifications=sanitized_edu_req,
            employment_restrictions=[r for r in sanitized_restrictions if r.strip()],
            max_notice_period_days=job.max_notice_period_days,
            notice_period_mandatory=job.notice_period_mandatory,
            raw_description=sanitized_raw_desc,
        )

        if not clean_candidate.skills:
            warnings.append("Candidate profile has no skills listed.")
        if clean_candidate.work_authorization is None:
            warnings.append("Candidate work authorization information is missing.")
        if not clean_candidate.work_experience and clean_candidate.total_experience_years is None:
            warnings.append("Candidate work experience information is missing.")

        telemetry = SecurityTelemetry(
            injection_detected=bool(signals),
            risk_level=highest_risk,
            signals=sorted(set(signals)),
            pii_redacted_categories=sorted(pii_cats),
            policy_gate_overrides=[],
        )

        return ValidatedContext(
            candidate=clean_candidate,
            job=clean_job,
            evaluation_date=eval_date,
            input_warnings=warnings,
            security_telemetry=telemetry,
        )
