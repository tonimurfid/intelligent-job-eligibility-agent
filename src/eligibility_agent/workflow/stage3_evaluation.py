from __future__ import annotations

from eligibility_agent.domain.models import (
    ConfidenceBreakdown,
    ConflictRecord,
    DegreeLevel,
    EligibilityDecision,
    GateOutcome,
    GateStatus,
    NormalizedEligibilitySpec,
    PreliminaryEvaluation,
    WorkMode,
)
from eligibility_agent.workflow.stage2_extraction import normalize_country

DEFAULT_WEIGHTS: dict[str, float] = {
    "work_authorization": 0.25,
    "mandatory_skills": 0.25,
    "minimum_experience": 0.20,
    "location": 0.15,
    "education": 0.10,
    "notice_period": 0.05,
}


def compute_confidence(
    gate_outcomes: list[GateOutcome],
    conflicts: list[ConflictRecord],
    preliminary_decision: EligibilityDecision,
) -> tuple[float, ConfidenceBreakdown]:
    """Documented, bounded [0.0, 1.0] epistemic confidence calculation."""
    if not gate_outcomes:
        n_crit = sum(1 for c in conflicts if c.severity == "CRITICAL")
        n_minor = sum(1 for c in conflicts if c.severity == "MINOR")
        conflict_penalty = max(0.25, 1.0 - 0.30 * n_crit - 0.10 * n_minor)
        score = round(min(1.0, max(0.0, conflict_penalty)), 4)
        breakdown = ConfidenceBreakdown(
            data_completeness=1.0,
            effective_completeness=1.0,
            rule_certainty=1.0,
            conflict_penalty=round(conflict_penalty, 4),
            unresolved_penalty=1.0,
        )
        return score, breakdown

    total_weight = sum(g.weight for g in gate_outcomes) or 1.0
    evaluated = [g for g in gate_outcomes if g.status != GateStatus.UNKNOWN]
    present_weight = sum(g.weight for g in evaluated)
    data_completeness = present_weight / total_weight

    # Decisive, conflict-free hard failure keeps high epistemic certainty of rejection
    has_decisive_clean_fail = any(
        g.is_hard_gate
        and g.status == GateStatus.FAIL
        and not g.conflict_affected
        and g.certainty >= 0.9
        for g in gate_outcomes
    )
    if preliminary_decision == EligibilityDecision.NOT_ELIGIBLE and has_decisive_clean_fail:
        effective_completeness = max(data_completeness, 0.85)
    else:
        effective_completeness = data_completeness

    if evaluated:
        eval_weight = sum(g.weight for g in evaluated) or 1.0
        rule_certainty = sum(g.weight * g.certainty for g in evaluated) / eval_weight
    else:
        rule_certainty = 0.5

    n_crit = sum(1 for c in conflicts if c.severity == "CRITICAL")
    n_minor = sum(1 for c in conflicts if c.severity == "MINOR")
    conflict_penalty = max(0.25, 1.0 - 0.30 * n_crit - 0.10 * n_minor)

    n_unresolved_hard = sum(
        1 for g in gate_outcomes if g.is_hard_gate and g.status == GateStatus.UNKNOWN
    )
    n_unresolved_soft = sum(
        1 for g in gate_outcomes if not g.is_hard_gate and g.status == GateStatus.UNKNOWN
    )
    unresolved_penalty = max(0.30, 1.0 - 0.20 * n_unresolved_hard - 0.05 * n_unresolved_soft)

    raw_score = effective_completeness * rule_certainty * conflict_penalty * unresolved_penalty
    score = round(min(1.0, max(0.0, raw_score)), 4)

    breakdown = ConfidenceBreakdown(
        data_completeness=round(data_completeness, 4),
        effective_completeness=round(effective_completeness, 4),
        rule_certainty=round(rule_certainty, 4),
        conflict_penalty=round(conflict_penalty, 4),
        unresolved_penalty=round(unresolved_penalty, 4),
    )
    return score, breakdown


class EligibilityEvaluatorAgent:
    """Stage 3: Evaluates all hard & soft gates using Kleene 3-valued logic (PASS/FAIL/UNKNOWN)."""

    def run(self, spec: NormalizedEligibilitySpec) -> PreliminaryEvaluation:
        cand = spec.validated.candidate
        job = spec.validated.job
        conflict_fields = {c.field for c in spec.conflicts if c.severity == "CRITICAL"}

        outcomes: list[GateOutcome] = []
        supporting: list[str] = []
        missing: list[str] = []
        unresolved: list[str] = []

        # 1. Mandatory Skills Gate
        if spec.skill_matches:
            matched = [m for m in spec.skill_matches if m.matched]
            unmatched = [m for m in spec.skill_matches if not m.matched]
            skill_ratio = len(matched) / len(spec.skill_matches)
            avg_cert = sum(m.certainty for m in spec.skill_matches) / len(spec.skill_matches)

            if not unmatched:
                outcomes.append(
                    GateOutcome(
                        name="mandatory_skills",
                        is_hard_gate=True,
                        status=GateStatus.PASS,
                        weight=DEFAULT_WEIGHTS["mandatory_skills"],
                        certainty=round(avg_cert, 4),
                        reason=f"Matched all {len(matched)}/{len(spec.skill_matches)} mandatory skills.",
                    )
                )
                for m in matched:
                    if m.match_method == "dag_implication":
                        supporting.append(
                            f"Satisfies mandatory skill '{m.required_skill}' via specialization '{m.matched_via}'."
                        )
                    elif m.match_method == "fuzzy":
                        supporting.append(
                            f"Matched mandatory skill '{m.required_skill}' via fuzzy match '{m.matched_via}'."
                        )
                    else:
                        supporting.append(f"Has mandatory skill '{m.required_skill}'.")
            else:
                missing_names = [m.required_skill for m in unmatched]
                outcomes.append(
                    GateOutcome(
                        name="mandatory_skills",
                        is_hard_gate=True,
                        status=GateStatus.FAIL,
                        weight=DEFAULT_WEIGHTS["mandatory_skills"],
                        certainty=round(avg_cert, 4),
                        reason=f"Missing mandatory skills: {', '.join(missing_names)}.",
                    )
                )
                for name in missing_names:
                    missing.append(f"Missing mandatory skill: {name}")
                if matched:
                    supporting.append(
                        f"Matched {len(matched)}/{len(spec.skill_matches)} mandatory skills "
                        f"({', '.join(m.required_skill for m in matched)})."
                    )
        else:
            skill_ratio = 1.0

        # Preferred skills (soft signal only)
        if spec.preferred_skill_matches:
            pref_matched = [m.required_skill for m in spec.preferred_skill_matches if m.matched]
            if pref_matched:
                supporting.append(f"Matches preferred skills: {', '.join(pref_matched)}.")

        # 2. Minimum Experience Gate
        if job.minimum_experience_years is not None:
            exp_conflict = "minimum_experience" in conflict_fields
            if exp_conflict:
                outcomes.append(
                    GateOutcome(
                        name="minimum_experience",
                        is_hard_gate=True,
                        status=GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["minimum_experience"],
                        certainty=0.5,
                        reason="Minimum experience requirement is contradictory in job description.",
                        conflict_affected=True,
                    )
                )
                unresolved.append(
                    "Contradictory minimum experience requirements detected in job description."
                )
            elif spec.candidate_experience_years is None:
                outcomes.append(
                    GateOutcome(
                        name="minimum_experience",
                        is_hard_gate=True,
                        status=GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["minimum_experience"],
                        certainty=0.0,
                        reason="Candidate experience information is missing or unparseable.",
                    )
                )
                unresolved.append(
                    f"Candidate work experience missing; cannot verify minimum {job.minimum_experience_years} years."
                )
            elif spec.candidate_experience_years >= job.minimum_experience_years:
                outcomes.append(
                    GateOutcome(
                        name="minimum_experience",
                        is_hard_gate=True,
                        status=GateStatus.PASS,
                        weight=DEFAULT_WEIGHTS["minimum_experience"],
                        certainty=1.0,
                        reason=(
                            f"Candidate has {spec.candidate_experience_years} years experience "
                            f"(>= {job.minimum_experience_years} required)."
                        ),
                    )
                )
                supporting.append(
                    f"Meets minimum experience: {spec.candidate_experience_years} years "
                    f"(required: {job.minimum_experience_years} years)."
                )
            else:
                outcomes.append(
                    GateOutcome(
                        name="minimum_experience",
                        is_hard_gate=True,
                        status=GateStatus.FAIL,
                        weight=DEFAULT_WEIGHTS["minimum_experience"],
                        certainty=1.0,
                        reason=(
                            f"Candidate has {spec.candidate_experience_years} years experience "
                            f"(< {job.minimum_experience_years} required)."
                        ),
                    )
                )
                missing.append(
                    f"Insufficient experience: {spec.candidate_experience_years} years "
                    f"(minimum {job.minimum_experience_years} years required)."
                )

        # 3. Work Authorization & Employment Restrictions Gate
        res = spec.restrictions
        has_auth_req = bool(
            res.requires_work_auth_countries
            or res.sponsorship_available is False
            or res.requires_citizenship_countries
            or res.requires_security_clearance
            or res.complex_conditional_clauses
            or "employment_restrictions.sponsorship" in conflict_fields
        )
        if has_auth_req:
            auth_conflict = "employment_restrictions.sponsorship" in conflict_fields
            cand_auth = cand.work_authorization
            if auth_conflict:
                outcomes.append(
                    GateOutcome(
                        name="work_authorization",
                        is_hard_gate=True,
                        status=GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["work_authorization"],
                        certainty=0.5,
                        reason="Job has contradictory visa sponsorship terms.",
                        conflict_affected=True,
                    )
                )
                unresolved.append("Job description contains contradictory visa sponsorship terms.")
            elif res.complex_conditional_clauses:
                outcomes.append(
                    GateOutcome(
                        name="work_authorization",
                        is_hard_gate=True,
                        status=GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["work_authorization"],
                        certainty=res.extraction_certainty,
                        reason="Employment restriction contains complex conditional clause requiring human review.",
                    )
                )
                unresolved.append(
                    f"Complex conditional employment restriction requires review: {res.complex_conditional_clauses[0]}"
                )
            elif cand_auth is None:
                outcomes.append(
                    GateOutcome(
                        name="work_authorization",
                        is_hard_gate=True,
                        status=GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["work_authorization"],
                        certainty=0.0,
                        reason="Candidate work authorization information is missing.",
                    )
                )
                unresolved.append(
                    "Work authorization information is missing and required for this role."
                )
            else:
                auth_fail_reasons: list[str] = []
                auth_unknown_reasons: list[str] = []
                cand_countries = {normalize_country(c) for c in cand_auth.authorized_countries}

                if res.sponsorship_available is False:
                    if cand_auth.requires_sponsorship is True:
                        auth_fail_reasons.append(
                            "Candidate requires visa sponsorship, but role does not offer sponsorship."
                        )
                    elif cand_auth.requires_sponsorship is None:
                        auth_unknown_reasons.append(
                            "Candidate sponsorship requirement is unspecified while role offers no sponsorship."
                        )

                if res.requires_work_auth_countries:
                    req_set = set(res.requires_work_auth_countries)
                    if not cand_countries:
                        auth_unknown_reasons.append(
                            f"Candidate authorized countries not provided (role requires: {', '.join(sorted(req_set))})."
                        )
                    elif not (cand_countries & req_set):
                        if (
                            res.sponsorship_available is True
                            and cand_auth.requires_sponsorship is True
                        ):
                            supporting.append("Role offers visa sponsorship for required country.")
                        else:
                            auth_fail_reasons.append(
                                f"Candidate lacks work authorization in required country ({', '.join(sorted(req_set))})."
                            )

                if res.requires_citizenship_countries:
                    req_cit = set(res.requires_citizenship_countries)
                    if cand_auth.citizenship_countries is None:
                        auth_unknown_reasons.append(
                            f"Role requires citizenship ({', '.join(sorted(req_cit))}), "
                            "but candidate citizenship is unspecified."
                        )
                    else:
                        cand_cit = {normalize_country(c) for c in cand_auth.citizenship_countries}
                        if not (cand_cit & req_cit):
                            auth_fail_reasons.append(
                                f"Role requires citizenship ({', '.join(sorted(req_cit))}) "
                                "which candidate does not hold."
                            )

                if res.requires_security_clearance:
                    if cand_auth.has_security_clearance is False:
                        auth_fail_reasons.append(
                            "Role requires security clearance which candidate does not hold."
                        )
                    elif cand_auth.has_security_clearance is None:
                        auth_unknown_reasons.append(
                            "Candidate security clearance status is unspecified."
                        )

                if auth_fail_reasons:
                    outcomes.append(
                        GateOutcome(
                            name="work_authorization",
                            is_hard_gate=True,
                            status=GateStatus.FAIL,
                            weight=DEFAULT_WEIGHTS["work_authorization"],
                            certainty=res.extraction_certainty,
                            reason=" ".join(auth_fail_reasons),
                        )
                    )
                    missing.extend(auth_fail_reasons)
                elif auth_unknown_reasons:
                    outcomes.append(
                        GateOutcome(
                            name="work_authorization",
                            is_hard_gate=True,
                            status=GateStatus.UNKNOWN,
                            weight=DEFAULT_WEIGHTS["work_authorization"],
                            certainty=res.extraction_certainty,
                            reason=" ".join(auth_unknown_reasons),
                        )
                    )
                    unresolved.extend(auth_unknown_reasons)
                else:
                    outcomes.append(
                        GateOutcome(
                            name="work_authorization",
                            is_hard_gate=True,
                            status=GateStatus.PASS,
                            weight=DEFAULT_WEIGHTS["work_authorization"],
                            certainty=res.extraction_certainty,
                            reason="Candidate satisfies work authorization and employment restrictions.",
                        )
                    )
                    supporting.append("Satisfies work authorization and employment restrictions.")

        # 4. Location Compatibility Gate
        if job.location is not None:
            loc_conflict = "location" in conflict_fields
            if loc_conflict:
                outcomes.append(
                    GateOutcome(
                        name="location",
                        is_hard_gate=True,
                        status=GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["location"],
                        certainty=0.5,
                        reason="Job location requirements are contradictory (worldwide remote vs onsite).",
                        conflict_affected=True,
                    )
                )
                unresolved.append(
                    "Job location specifies contradictory remote and onsite requirements."
                )
            elif job.location.remote_worldwide:
                outcomes.append(
                    GateOutcome(
                        name="location",
                        is_hard_gate=True,
                        status=GateStatus.PASS,
                        weight=DEFAULT_WEIGHTS["location"],
                        certainty=1.0,
                        reason="Role is 100% remote worldwide.",
                    )
                )
                supporting.append("Location compatible: role is remote worldwide.")
            elif job.location.work_mode in (WorkMode.ONSITE, WorkMode.HYBRID):
                req_places: set[str] = set()
                for place in job.location.cities + job.location.countries:
                    for part in place.split(","):
                        if part.strip():
                            req_places.add(normalize_country(part))
                cand_places: set[str] = set()
                for place in cand.preferred_locations:
                    for part in place.split(","):
                        if part.strip():
                            cand_places.add(normalize_country(part))
                if cand.willing_to_relocate or not req_places or (req_places & cand_places):
                    outcomes.append(
                        GateOutcome(
                            name="location",
                            is_hard_gate=True,
                            status=GateStatus.PASS,
                            weight=DEFAULT_WEIGHTS["location"],
                            certainty=1.0,
                            reason="Candidate preferred location or relocation willingness matches role.",
                        )
                    )
                    supporting.append("Location preferences align with role location.")
                elif not cand_places:
                    outcomes.append(
                        GateOutcome(
                            name="location",
                            is_hard_gate=True,
                            status=GateStatus.UNKNOWN,
                            weight=DEFAULT_WEIGHTS["location"],
                            certainty=0.0,
                            reason="Candidate preferred locations missing for onsite/hybrid role.",
                        )
                    )
                    unresolved.append(
                        "Candidate preferred locations missing for onsite/hybrid role."
                    )
                else:
                    outcomes.append(
                        GateOutcome(
                            name="location",
                            is_hard_gate=True,
                            status=GateStatus.FAIL,
                            weight=DEFAULT_WEIGHTS["location"],
                            certainty=1.0,
                            reason=(
                                f"Candidate locations ({', '.join(cand.preferred_locations)}) do not match "
                                f"{job.location.work_mode.value} location ({', '.join(job.location.cities or job.location.countries)})."
                            ),
                        )
                    )
                    missing.append(
                        "Location mismatch for onsite/hybrid role and not willing to relocate."
                    )
            else:
                outcomes.append(
                    GateOutcome(
                        name="location",
                        is_hard_gate=True,
                        status=GateStatus.PASS,
                        weight=DEFAULT_WEIGHTS["location"],
                        certainty=1.0,
                        reason="Remote role location compatible.",
                    )
                )
                supporting.append("Location compatible with remote work mode.")

        # 5. Educational Qualifications Gate
        edu_req = job.educational_qualifications
        if (
            edu_req is not None
            and edu_req.minimum_degree
            and spec.job_required_degree == DegreeLevel.NONE
        ):
            outcomes.append(
                GateOutcome(
                    name="education",
                    is_hard_gate=edu_req.is_mandatory,
                    status=GateStatus.UNKNOWN,
                    weight=DEFAULT_WEIGHTS["education"],
                    certainty=0.0,
                    reason=f"Unrecognized required degree qualification: '{edu_req.minimum_degree}'.",
                )
            )
            unresolved.append(
                f"Job specifies unrecognized minimum degree '{edu_req.minimum_degree}'; requires review."
            )
        elif edu_req is not None and spec.job_required_degree != DegreeLevel.NONE:
            edu_conflict = "education" in conflict_fields
            if edu_conflict:
                outcomes.append(
                    GateOutcome(
                        name="education",
                        is_hard_gate=edu_req.is_mandatory,
                        status=GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["education"],
                        certainty=0.5,
                        reason="Job has contradictory education requirements.",
                        conflict_affected=True,
                    )
                )
                unresolved.append("Job description has contradictory education requirements.")
            elif spec.candidate_highest_degree == DegreeLevel.NONE:
                if (
                    edu_req.allow_equivalent_experience
                    and (spec.candidate_experience_years or 0) >= 3
                ):
                    outcomes.append(
                        GateOutcome(
                            name="education",
                            is_hard_gate=edu_req.is_mandatory,
                            status=GateStatus.PASS,
                            weight=DEFAULT_WEIGHTS["education"],
                            certainty=0.9,
                            reason="Satisfies education via equivalent practical experience.",
                        )
                    )
                    supporting.append("Satisfies education via equivalent practical experience.")
                else:
                    outcomes.append(
                        GateOutcome(
                            name="education",
                            is_hard_gate=edu_req.is_mandatory,
                            status=GateStatus.UNKNOWN,
                            weight=DEFAULT_WEIGHTS["education"],
                            certainty=0.0,
                            reason="Candidate educational qualification is missing.",
                        )
                    )
                    unresolved.append("Candidate educational background is missing.")
            elif spec.candidate_highest_degree.value >= spec.job_required_degree.value:
                if spec.job_required_fields and not spec.candidate_fields_of_study:
                    outcomes.append(
                        GateOutcome(
                            name="education",
                            is_hard_gate=edu_req.is_mandatory,
                            status=GateStatus.UNKNOWN,
                            weight=DEFAULT_WEIGHTS["education"],
                            certainty=0.0,
                            reason="Degree level met, but candidate field of study is missing.",
                        )
                    )
                    unresolved.append(
                        "Degree level meets minimum, but candidate field of study is missing."
                    )
                elif (
                    spec.job_required_fields
                    and spec.candidate_fields_of_study
                    and not (set(spec.job_required_fields) & set(spec.candidate_fields_of_study))
                ):
                    outcomes.append(
                        GateOutcome(
                            name="education",
                            is_hard_gate=edu_req.is_mandatory,
                            status=GateStatus.UNKNOWN,
                            weight=DEFAULT_WEIGHTS["education"],
                            certainty=0.85,
                            reason="Degree level met, but field of study does not match required discipline.",
                        )
                    )
                    unresolved.append(
                        "Degree level meets minimum, but field of study differs from required discipline."
                    )
                else:
                    outcomes.append(
                        GateOutcome(
                            name="education",
                            is_hard_gate=edu_req.is_mandatory,
                            status=GateStatus.PASS,
                            weight=DEFAULT_WEIGHTS["education"],
                            certainty=1.0,
                            reason=(
                                f"Meets minimum degree ({spec.candidate_highest_degree.name} "
                                f">= {spec.job_required_degree.name})."
                            ),
                        )
                    )
                    supporting.append(
                        f"Meets educational qualification ({spec.candidate_highest_degree.name})."
                    )
            else:
                if (
                    edu_req.allow_equivalent_experience
                    and (spec.candidate_experience_years or 0) >= 4
                ):
                    outcomes.append(
                        GateOutcome(
                            name="education",
                            is_hard_gate=edu_req.is_mandatory,
                            status=GateStatus.PASS,
                            weight=DEFAULT_WEIGHTS["education"],
                            certainty=0.9,
                            reason="Degree below threshold but satisfied via equivalent experience.",
                        )
                    )
                    supporting.append("Satisfies education via equivalent practical experience.")
                else:
                    outcomes.append(
                        GateOutcome(
                            name="education",
                            is_hard_gate=edu_req.is_mandatory,
                            status=GateStatus.FAIL,
                            weight=DEFAULT_WEIGHTS["education"],
                            certainty=1.0,
                            reason=(
                                f"Degree {spec.candidate_highest_degree.name} below required "
                                f"{spec.job_required_degree.name}."
                            ),
                        )
                    )
                    missing.append(
                        f"Educational qualification below required minimum ({spec.job_required_degree.name})."
                    )

        # 6. Notice Period Gate
        if job.max_notice_period_days is not None:
            if spec.candidate_notice_days is None:
                outcomes.append(
                    GateOutcome(
                        name="notice_period",
                        is_hard_gate=job.notice_period_mandatory,
                        status=GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["notice_period"],
                        certainty=0.0,
                        reason="Candidate notice period is missing or unparseable.",
                    )
                )
                unresolved.append(
                    f"Candidate notice period missing (job max: {job.max_notice_period_days} days)."
                )
            elif spec.candidate_notice_days <= job.max_notice_period_days:
                outcomes.append(
                    GateOutcome(
                        name="notice_period",
                        is_hard_gate=job.notice_period_mandatory,
                        status=GateStatus.PASS,
                        weight=DEFAULT_WEIGHTS["notice_period"],
                        certainty=1.0,
                        reason=(
                            f"Notice period {spec.candidate_notice_days} days "
                            f"(<= {job.max_notice_period_days} days)."
                        ),
                    )
                )
                supporting.append(
                    f"Notice period ({spec.candidate_notice_days} days) within limit ({job.max_notice_period_days} days)."
                )
            else:
                outcomes.append(
                    GateOutcome(
                        name="notice_period",
                        is_hard_gate=job.notice_period_mandatory,
                        status=GateStatus.FAIL
                        if job.notice_period_mandatory
                        else GateStatus.UNKNOWN,
                        weight=DEFAULT_WEIGHTS["notice_period"],
                        certainty=1.0,
                        reason=(
                            f"Notice period {spec.candidate_notice_days} days exceeds "
                            f"{job.max_notice_period_days} days."
                        ),
                    )
                )
                if job.notice_period_mandatory:
                    missing.append(
                        f"Notice period ({spec.candidate_notice_days} days) exceeds mandatory max ({job.max_notice_period_days} days)."
                    )
                else:
                    unresolved.append(
                        f"Notice period ({spec.candidate_notice_days} days) exceeds preferred max ({job.max_notice_period_days} days)."
                    )

        # Preliminary Decision (Kleene 3-Valued Logic on Hard Gates)
        hard_gates = [g for g in outcomes if g.is_hard_gate]
        has_clean_hard_fail = any(
            g.status == GateStatus.FAIL and not g.conflict_affected for g in hard_gates
        )
        has_hard_unknown = any(g.status == GateStatus.UNKNOWN for g in hard_gates)
        has_critical_conflict = any(c.severity == "CRITICAL" for c in spec.conflicts)

        if has_clean_hard_fail:
            decision = EligibilityDecision.NOT_ELIGIBLE
        elif has_critical_conflict or has_hard_unknown:
            decision = EligibilityDecision.NEEDS_REVIEW
        else:
            decision = EligibilityDecision.ELIGIBLE

        # Include extraction notes in unresolved if any
        for note in spec.extraction_notes:
            if note not in unresolved:
                unresolved.append(note)

        confidence_score, breakdown = compute_confidence(outcomes, spec.conflicts, decision)

        return PreliminaryEvaluation(
            decision=decision,
            gate_outcomes=outcomes,
            skill_match_ratio=round(skill_ratio, 4),
            supporting_reasons=supporting,
            missing_qualifications=missing,
            unresolved_information=unresolved,
            confidence_score=confidence_score,
            confidence_breakdown=breakdown,
        )
