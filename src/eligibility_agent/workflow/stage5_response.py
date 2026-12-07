from __future__ import annotations

from eligibility_agent.domain.models import (
    EligibilityResponse,
    SecurityTelemetry,
    StageTraceEntry,
    ValidatedContext,
    VerifiedDecision,
)
from eligibility_agent.security.pii_redactor import redact_text


class ResponseAssemblerAgent:
    """Stage 5: Produces PII-redacted final structured response with full audit trace."""

    def run(
        self,
        validated: ValidatedContext,
        verified: VerifiedDecision,
        workflow_trace: list[StageTraceEntry],
        evaluation_id: str | None = None,
        created_at: str | None = None,
    ) -> EligibilityResponse:
        pii_cats = set(validated.security_telemetry.pii_redacted_categories)

        def _scrub_list(items: list[str]) -> list[str]:
            out: list[str] = []
            for item in items:
                clean, cats = redact_text(item)
                pii_cats.update(cats)
                out.append(clean)
            return out

        clean_title, title_cats = redact_text(validated.job.title)
        pii_cats.update(title_cats)

        telemetry = SecurityTelemetry(
            injection_detected=validated.security_telemetry.injection_detected,
            risk_level=validated.security_telemetry.risk_level,
            signals=validated.security_telemetry.signals,
            pii_redacted_categories=sorted(pii_cats),
            policy_gate_overrides=verified.verifier_overrides,
        )

        return EligibilityResponse(
            evaluation_id=evaluation_id,
            job_title=clean_title,
            decision=verified.decision,
            confidence_score=verified.confidence_score,
            confidence_breakdown=verified.confidence_breakdown,
            skill_match_ratio=verified.skill_match_ratio,
            supporting_reasons=_scrub_list(verified.supporting_reasons),
            missing_qualifications=_scrub_list(verified.missing_qualifications),
            unresolved_information=_scrub_list(verified.unresolved_information),
            conflicts=verified.conflicts,
            security_telemetry=telemetry,
            workflow_trace=workflow_trace,
            created_at=created_at,
        )
