from __future__ import annotations

import time

from eligibility_agent.domain.models import (
    EligibilityRequest,
    EligibilityResponse,
    StageTraceEntry,
    UntrustedLLMProposal,
)
from eligibility_agent.llm.enricher import NoOpTextEnricher, TextEnrichmentProtocol
from eligibility_agent.workflow.stage1_validation import InputValidatorAgent
from eligibility_agent.workflow.stage2_extraction import RequirementExtractorAgent
from eligibility_agent.workflow.stage3_evaluation import EligibilityEvaluatorAgent
from eligibility_agent.workflow.stage4_verification import DecisionVerifierAgent
from eligibility_agent.workflow.stage5_response import ResponseAssemblerAgent


class JobEligibilityOrchestrator:
    """Typed 5-stage deterministic agentic pipeline with per-stage timing & audit trace."""

    def __init__(self, enricher: TextEnrichmentProtocol | None = None) -> None:
        self._stage1 = InputValidatorAgent()
        self._stage2 = RequirementExtractorAgent(enricher=enricher or NoOpTextEnricher())
        self._stage3 = EligibilityEvaluatorAgent()
        self._stage4 = DecisionVerifierAgent()
        self._stage5 = ResponseAssemblerAgent()

    def evaluate(
        self,
        request: EligibilityRequest,
        evaluation_id: str | None = None,
        created_at: str | None = None,
        llm_proposal: UntrustedLLMProposal | None = None,
    ) -> EligibilityResponse:
        trace: list[StageTraceEntry] = []

        t0 = time.perf_counter()
        validated = self._stage1.run(request)
        t1 = time.perf_counter()
        trace.append(
            StageTraceEntry(
                stage="1_input_validation",
                status="warning" if validated.security_telemetry.injection_detected else "ok",
                duration_ms=round((t1 - t0) * 1000, 3),
                summary=(
                    f"Validated payload; warnings={len(validated.input_warnings)}, "
                    f"injection_detected={validated.security_telemetry.injection_detected}"
                ),
            )
        )

        t0 = time.perf_counter()
        spec = self._stage2.run(validated)
        t1 = time.perf_counter()
        trace.append(
            StageTraceEntry(
                stage="2_requirement_extraction",
                status="warning" if spec.conflicts else "ok",
                duration_ms=round((t1 - t0) * 1000, 3),
                summary=(
                    f"Matched {sum(1 for m in spec.skill_matches if m.matched)}/{len(spec.skill_matches)} "
                    f"mandatory skills; exp={spec.candidate_experience_years}y ({spec.experience_source}); "
                    f"conflicts={len(spec.conflicts)}"
                ),
            )
        )

        t0 = time.perf_counter()
        preliminary = self._stage3.run(spec)
        t1 = time.perf_counter()
        trace.append(
            StageTraceEntry(
                stage="3_eligibility_evaluation",
                status="ok",
                duration_ms=round((t1 - t0) * 1000, 3),
                summary=(
                    f"Preliminary={preliminary.decision.value}, "
                    f"confidence={preliminary.confidence_score:.4f}, "
                    f"gates={len(preliminary.gate_outcomes)}"
                ),
            )
        )

        t0 = time.perf_counter()
        verified = self._stage4.run(spec, preliminary, llm_proposal=llm_proposal)
        t1 = time.perf_counter()
        trace.append(
            StageTraceEntry(
                stage="4_decision_verification",
                status="overridden" if verified.verifier_overrides else "ok",
                duration_ms=round((t1 - t0) * 1000, 3),
                summary=(
                    f"Verified={verified.decision.value}, "
                    f"confidence={verified.confidence_score:.4f}, "
                    f"overrides={len(verified.verifier_overrides)}"
                ),
            )
        )

        t0 = time.perf_counter()
        response = self._stage5.run(
            validated=validated,
            verified=verified,
            workflow_trace=trace
            + [
                StageTraceEntry(
                    stage="5_response_assembly",
                    status="ok",
                    duration_ms=0.0,
                    summary="Assembled PII-redacted structured eligibility response.",
                )
            ],
            evaluation_id=evaluation_id,
            created_at=created_at,
        )
        t1 = time.perf_counter()
        final_trace = list(response.workflow_trace[:-1]) + [
            StageTraceEntry(
                stage="5_response_assembly",
                status="ok",
                duration_ms=round((t1 - t0) * 1000, 3),
                summary="Assembled PII-redacted structured eligibility response.",
            )
        ]
        return response.model_copy(update={"workflow_trace": final_trace})
