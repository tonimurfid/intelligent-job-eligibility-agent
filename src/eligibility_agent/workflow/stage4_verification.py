from __future__ import annotations

from eligibility_agent.domain.models import (
    EligibilityDecision,
    GateStatus,
    NormalizedEligibilitySpec,
    PreliminaryEvaluation,
    UntrustedLLMProposal,
    VerifiedDecision,
)
from eligibility_agent.workflow.stage3_evaluation import compute_confidence

ELIGIBLE_CONFIDENCE_FLOOR = 0.65


class DecisionVerifierAgent:
    """
    Stage 4: Independent mathematical auditor enforcing 6 formal invariants (I1-I6)
    and CaMeL-style policy-gate rejection of untrusted LLM proposals.
    """

    def run(
        self,
        spec: NormalizedEligibilitySpec,
        preliminary: PreliminaryEvaluation,
        llm_proposal: UntrustedLLMProposal | None = None,
    ) -> VerifiedDecision:
        overrides: list[str] = []
        supporting = list(preliminary.supporting_reasons)
        missing = list(preliminary.missing_qualifications)
        unresolved = list(preliminary.unresolved_information)

        hard_gates = [g for g in preliminary.gate_outcomes if g.is_hard_gate]
        clean_hard_fails = [
            g for g in hard_gates if g.status == GateStatus.FAIL and not g.conflict_affected
        ]
        conflict_hard_fails = [
            g for g in hard_gates if g.status == GateStatus.FAIL and g.conflict_affected
        ]
        hard_unknowns = [g for g in hard_gates if g.status == GateStatus.UNKNOWN]
        critical_conflicts = [c for c in spec.conflicts if c.severity == "CRITICAL"]

        decision = preliminary.decision

        # Invariant I1: Hard-Gate Non-Override (NO hard failure can ever yield ELIGIBLE)
        if (clean_hard_fails or conflict_hard_fails) and decision == EligibilityDecision.ELIGIBLE:
            if clean_hard_fails:
                decision = EligibilityDecision.NOT_ELIGIBLE
                overrides.append(
                    "I1_HARD_GATE_NON_OVERRIDE: Forced NOT_ELIGIBLE due to failed hard gate."
                )
            else:
                decision = EligibilityDecision.NEEDS_REVIEW
                overrides.append(
                    "I1_CONFLICT_HARD_FAIL: Forced NEEDS_REVIEW due to conflicted hard gate."
                )

        # Invariant I2: Mandatory Requirement Conflict Safety
        if (
            critical_conflicts
            and not clean_hard_fails
            and decision != EligibilityDecision.NEEDS_REVIEW
        ):
            decision = EligibilityDecision.NEEDS_REVIEW
            overrides.append(
                "I2_CONFLICT_SAFETY: Forced NEEDS_REVIEW due to critical JD contradiction."
            )

        # Invariant I3: Unresolved Hard-Gate Guard
        if not clean_hard_fails and hard_unknowns and decision != EligibilityDecision.NEEDS_REVIEW:
            decision = EligibilityDecision.NEEDS_REVIEW
            overrides.append(
                "I3_UNRESOLVED_HARD_GATE: Forced NEEDS_REVIEW due to unverified hard gate."
            )

        # Invariant I4: Exhaustive ELIGIBLE Biconditional
        if decision == EligibilityDecision.ELIGIBLE:
            all_hard_pass = all(g.status == GateStatus.PASS for g in hard_gates)
            if not all_hard_pass or critical_conflicts:
                decision = EligibilityDecision.NEEDS_REVIEW
                overrides.append("I4_BICONDITIONAL_VIOLATION: Escalated to NEEDS_REVIEW.")

        # Invariant I6: Independent Confidence Re-Computation & Bounds Check
        recomputed_score, breakdown = compute_confidence(
            preliminary.gate_outcomes, spec.conflicts, decision
        )
        if (
            decision == EligibilityDecision.ELIGIBLE
            and recomputed_score < ELIGIBLE_CONFIDENCE_FLOOR
        ):
            decision = EligibilityDecision.NEEDS_REVIEW
            unresolved.append(
                f"Low verification certainty ({recomputed_score:.2f} < {ELIGIBLE_CONFIDENCE_FLOOR:.2f}); escalated for review."
            )
            overrides.append("I6_LOW_CONFIDENCE_ESCALATION: Escalated ELIGIBLE to NEEDS_REVIEW.")
            recomputed_score, breakdown = compute_confidence(
                preliminary.gate_outcomes, spec.conflicts, decision
            )

        # Invariant I5: Structural Explanation Consistency
        if decision == EligibilityDecision.NOT_ELIGIBLE and not missing:
            for g in clean_hard_fails:
                missing.append(g.reason)
        if decision == EligibilityDecision.NEEDS_REVIEW and not unresolved:
            for c in critical_conflicts:
                unresolved.append(c.description)
            for g in hard_unknowns:
                unresolved.append(g.reason)
        if decision == EligibilityDecision.ELIGIBLE:
            missing = []
            if not supporting:
                supporting.append("Candidate satisfies all evaluated eligibility criteria.")

        # Policy Gate for Optional Untrusted LLM Proposal (CaMeL Privilege Separation)
        llm_rejected = False
        if llm_proposal is not None:
            matched_canon = {
                m.canonical_required.lower() for m in spec.skill_matches if m.matched
            } | {m.required_skill.lower() for m in spec.skill_matches if m.matched}

            if llm_proposal.proposed_decision != decision:
                overrides.append("POLICY_GATE: Blocked untrusted LLM decision override.")
                llm_rejected = True
            elif any(s.lower() not in matched_canon for s in llm_proposal.highlighted_skills):
                overrides.append("POLICY_GATE: Rejected ungrounded LLM skill claim.")
                llm_rejected = True

        return VerifiedDecision(
            decision=decision,
            confidence_score=recomputed_score,
            confidence_breakdown=breakdown,
            skill_match_ratio=preliminary.skill_match_ratio,
            supporting_reasons=supporting,
            missing_qualifications=missing,
            unresolved_information=unresolved,
            gate_outcomes=preliminary.gate_outcomes,
            conflicts=spec.conflicts,
            verifier_overrides=overrides,
            llm_proposal_rejected=llm_rejected,
        )
