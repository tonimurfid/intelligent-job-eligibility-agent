from __future__ import annotations

import re
from datetime import date

from eligibility_agent.domain.models import (
    ConflictRecord,
    DegreeLevel,
    ExtractedRestrictions,
    NormalizedEligibilitySpec,
    ValidatedContext,
    WorkExperienceEntry,
    WorkMode,
)
from eligibility_agent.domain.skill_matcher import SkillOntology, get_skill_ontology
from eligibility_agent.llm.enricher import NoOpTextEnricher, TextEnrichmentProtocol

COUNTRY_ALIASES: dict[str, str] = {
    "us": "united states",
    "usa": "united states",
    "u.s.": "united states",
    "u.s.a.": "united states",
    "united states": "united states",
    "united states of america": "united states",
    "uk": "united kingdom",
    "u.k.": "united kingdom",
    "united kingdom": "united kingdom",
    "britain": "united kingdom",
    "id": "indonesia",
    "indonesia": "indonesia",
    "sg": "singapore",
    "singapore": "singapore",
    "in": "india",
    "india": "india",
    "de": "germany",
    "germany": "germany",
    "ca": "canada",
    "canada": "canada",
    "au": "australia",
    "australia": "australia",
    "eu": "european union",
    "european union": "european union",
}

FIELD_CLUSTERS: dict[str, set[str]] = {
    "computer_science": {
        "computer science",
        "cs",
        "informatics",
        "informatics engineering",
        "software engineering",
        "information technology",
        "computer engineering",
        "artificial intelligence",
        "machine learning",
        "data science",
    },
    "stem_quantitative": {
        "mathematics",
        "statistics",
        "physics",
        "electrical engineering",
        "applied mathematics",
        "industrial engineering",
    },
    "business": {
        "business",
        "business administration",
        "management",
        "finance",
        "economics",
        "mba",
    },
}


def normalize_country(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    return COUNTRY_ALIASES.get(cleaned, cleaned)


def parse_degree_level(raw: str | None) -> DegreeLevel:
    if not raw:
        return DegreeLevel.NONE
    text = raw.strip().lower()
    if re.search(r"\b(?:phd|ph\.d\.?|doctorate|doctoral)\b", text):
        return DegreeLevel.PHD
    if re.search(r"\b(?:master'?s?|msc|m\.sc\.?|m\.s\.?|ms|m\.a\.?|ma|mba|meng|s2)\b", text):
        return DegreeLevel.MASTER
    if re.search(
        r"\b(?:bachelor'?s?|bsc|b\.sc\.?|b\.s\.?|bs|b\.a\.?|ba|b\.tech|btech|b\.e\.?|s1|undergrad(?:uate)?)\b",
        text,
    ):
        return DegreeLevel.BACHELOR
    if re.search(r"\b(?:associate'?s?|diploma|d3|d4)\b", text):
        return DegreeLevel.ASSOCIATE
    if re.search(r"\b(?:high\s+school|secondary|sma|ged)\b", text):
        return DegreeLevel.HIGH_SCHOOL
    return DegreeLevel.NONE


def normalize_field_cluster(raw: str) -> str:
    cleaned = raw.strip().lower()
    for cluster, terms in FIELD_CLUSTERS.items():
        if any(re.search(rf"\b{re.escape(term)}\b", cleaned) for term in terms):
            return cluster
    return cleaned


def parse_notice_period_days(raw: str | None) -> int | None:
    if not raw or not raw.strip():
        return None
    text = raw.strip().lower()
    if re.search(r"\b(?:immediate|immediately|asap|available\s+now|0\s*days?)\b", text):
        return 0
    m = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(day|days|d|week|weeks|wk|wks|month|months|mo|mos)\b",
        text,
    )
    if not m:
        if text.isdigit():
            return int(text)
        return None
    num = float(m.group(1))
    unit = m.group(2)
    if unit.startswith("d"):
        return round(num)
    if unit.startswith("w"):
        return round(num * 7)
    if unit.startswith("m"):
        return round(num * 30)
    return None


def _parse_iso_date(raw: str | None, eval_date: date) -> date | None:
    if raw is None or not raw.strip():
        return None
    token = raw.strip().lower()
    if token in ("present", "current", "now", "ongoing"):
        return eval_date
    m_full = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", token)
    if m_full:
        try:
            return date(int(m_full.group(1)), int(m_full.group(2)), int(m_full.group(3)))
        except ValueError:
            return None
    m_ym = re.fullmatch(r"(\d{4})-(\d{2})", token)
    if m_ym:
        try:
            return date(int(m_ym.group(1)), int(m_ym.group(2)), 1)
        except ValueError:
            return None
    m_y = re.fullmatch(r"(\d{4})", token)
    if m_y:
        return date(int(m_y.group(1)), 1, 1)
    return None


def compute_merged_experience_years(
    entries: list[WorkExperienceEntry], eval_date: date
) -> tuple[float | None, list[str]]:
    """Merge overlapping date intervals in O(N log N) to avoid double-counting parallel jobs."""
    intervals: list[tuple[date, date]] = []
    notes: list[str] = []

    for idx, entry in enumerate(entries):
        if not entry.is_relevant:
            continue
        start = _parse_iso_date(entry.start_date, eval_date)
        end = _parse_iso_date(entry.end_date, eval_date) if entry.end_date else eval_date
        if start is None or end is None:
            notes.append(f"Unparseable date range in work_experience[{idx}] ({entry.role}).")
            continue
        if start > end:
            notes.append(
                f"Invalid date range in work_experience[{idx}] ({entry.role}): start > end."
            )
            continue
        if start > eval_date:
            notes.append(
                f"Future work_experience[{idx}] ({entry.role}) starting after evaluation date ignored."
            )
            continue
        if end > eval_date:
            end = eval_date
        intervals.append((start, end))

    if not intervals:
        return None, notes

    intervals.sort(key=lambda pair: pair[0])
    merged: list[tuple[date, date]] = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    total_days = sum((end - start).days for start, end in merged)
    return round(total_days / 365.25, 2), notes


def _extract_countries_from_text(text: str) -> list[str]:
    """
    Extract country mentions safely:
    - 2-letter ISO codes (US, UK, IN, ID, SG, etc.) MUST match UPPERCASE only
      so English words like 'in', 'id', or 'us' never trigger false country matches.
    - Multi-letter country names/aliases match case-insensitively with word boundaries.
    """
    found: set[str] = set()
    lower = text.lower()
    for alias, canon in COUNTRY_ALIASES.items():
        if len(alias) <= 2:
            if re.search(rf"\b{re.escape(alias.upper())}\b", text):
                found.add(canon)
        else:
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                found.add(canon)
    return sorted(found)


class RequirementExtractorAgent:
    """Stage 2: Deterministic normalization, interval merging, skill matching & conflict detection."""

    def __init__(
        self,
        ontology: SkillOntology | None = None,
        enricher: TextEnrichmentProtocol | None = None,
    ) -> None:
        self._ontology = ontology or get_skill_ontology()
        self._enricher = enricher or NoOpTextEnricher()

    def run(self, validated: ValidatedContext) -> NormalizedEligibilitySpec:
        cand = validated.candidate
        job = validated.job
        conflicts: list[ConflictRecord] = []
        notes: list[str] = []

        # 1. Experience Extraction (Interval Merging + Consistency Check)
        merged_years, exp_notes = compute_merged_experience_years(
            cand.work_experience, validated.evaluation_date
        )
        notes.extend(exp_notes)

        exp_source = "none"
        cand_years: float | None = None
        if merged_years is not None:
            cand_years = merged_years
            exp_source = "intervals"
            if (
                cand.total_experience_years is not None
                and abs(cand.total_experience_years - merged_years) > 1.0
            ):
                conflicts.append(
                    ConflictRecord(
                        field="candidate.experience",
                        severity="MINOR",
                        description=(
                            f"Declared total_experience_years ({cand.total_experience_years}) "
                            f"diverges from merged work_experience intervals ({merged_years} yrs)."
                        ),
                    )
                )
        elif cand.total_experience_years is not None:
            cand_years = cand.total_experience_years
            exp_source = "explicit"

        # 2. Notice Period Normalization
        notice_days = parse_notice_period_days(cand.notice_period)
        if cand.notice_period and notice_days is None:
            notes.append(f"Could not parse candidate notice_period: '{cand.notice_period}'.")

        # 3. Education Normalization
        cand_highest_degree = DegreeLevel.NONE
        cand_fields: set[str] = set()
        for edu in cand.education:
            lvl = parse_degree_level(edu.degree)
            if lvl.value > cand_highest_degree.value:
                cand_highest_degree = lvl
            if edu.field_of_study:
                cand_fields.add(normalize_field_cluster(edu.field_of_study))

        job_req_degree = DegreeLevel.NONE
        job_req_fields: list[str] = []
        if job.educational_qualifications is not None:
            job_req_degree = parse_degree_level(job.educational_qualifications.minimum_degree)
            job_req_fields = sorted(
                {normalize_field_cluster(f) for f in job.educational_qualifications.required_fields}
            )

        # 4. Skill Matching (3-Tier Ontology + DAG + Guarded RapidFuzz)
        mandatory_matches = self._ontology.match_required_skills(cand.skills, job.mandatory_skills)
        preferred_matches = self._ontology.match_required_skills(cand.skills, job.preferred_skills)

        # 5. Employment Restrictions Extraction + Optional Sandboxed LLM Fallback
        restrictions = self._extract_restrictions(job, conflicts)

        # 6. Intra-JD Contradiction Detection
        self._detect_jd_contradictions(job, restrictions, conflicts)

        return NormalizedEligibilitySpec(
            validated=validated,
            candidate_experience_years=cand_years,
            experience_source=exp_source,
            candidate_notice_days=notice_days,
            candidate_highest_degree=cand_highest_degree,
            candidate_fields_of_study=sorted(cand_fields),
            job_required_degree=job_req_degree,
            job_required_fields=job_req_fields,
            skill_matches=mandatory_matches,
            preferred_skill_matches=preferred_matches,
            restrictions=restrictions,
            conflicts=conflicts,
            extraction_notes=notes,
        )

    def _extract_restrictions(self, job, conflicts: list[ConflictRecord]) -> ExtractedRestrictions:
        combined_items = list(job.employment_restrictions)
        if job.raw_description:
            combined_items.append(job.raw_description)
        full_text = " | ".join(combined_items)

        req_auth_countries: set[str] = set()
        req_citizen_countries: set[str] = set()
        sponsorship_yes = False
        sponsorship_no = False
        requires_clearance = False
        complex_clauses: list[str] = []

        sponsorship_no_re = re.compile(
            r"\b(?:no|cannot|unable to|without|not\s+offering)\s+(?:visa\s+)?sponsorship\b"
        )
        sponsorship_yes_re = re.compile(
            r"(?<!\bno\s)(?<!\bwithout\s)(?<!\bnot\s)\b(?:visa\s+)?sponsorship\s+"
            r"(?:is\s+)?(?:available|provided|offered|supported)\b"
        )

        for item in job.employment_restrictions:
            item_low = item.lower()
            for clause in re.split(r"[.;,\n]+", item_low):
                if sponsorship_no_re.search(clause):
                    sponsorship_no = True
                elif sponsorship_yes_re.search(clause):
                    sponsorship_yes = True
            if re.search(
                r"\b(?:authorized to work|work authorization|right to work|work permit)\b", item_low
            ):
                req_auth_countries.update(_extract_countries_from_text(item))
            if re.search(r"\b(?:citizens?\s+only|citizenship\s+required)\b", item_low):
                countries = _extract_countries_from_text(item)
                if countries:
                    req_citizen_countries.update(countries)
                    req_auth_countries.update(countries)
                else:
                    complex_clauses.append(item)
            if re.search(r"\bsecurity\s+clearance\b", item_low):
                requires_clearance = True
            if re.search(r"\b(?:only if|unless|except when)\b", item_low):
                complex_clauses.append(item)

        # Also inspect raw_description for sponsorship contradictions
        if job.raw_description:
            for clause in re.split(r"[.;,\n]+", job.raw_description.lower()):
                if sponsorship_no_re.search(clause):
                    sponsorship_no = True
                elif sponsorship_yes_re.search(clause):
                    sponsorship_yes = True

        # Infer work-auth country from location when non-worldwide countries are specified
        if job.location and not job.location.remote_worldwide and job.location.countries:
            for c in job.location.countries:
                req_auth_countries.add(normalize_country(c))

        sponsorship_available: bool | None = None
        if sponsorship_yes and sponsorship_no:
            conflicts.append(
                ConflictRecord(
                    field="employment_restrictions.sponsorship",
                    severity="CRITICAL",
                    description="Job states both visa sponsorship available and no visa sponsorship.",
                )
            )
        elif sponsorship_no:
            sponsorship_available = False
        elif sponsorship_yes:
            sponsorship_available = True

        extraction_certainty = 1.0
        extraction_source = "deterministic"

        # Optional sandboxed LLM enrichment only when free-text restrictions exist and yielded nothing
        if (
            full_text.strip()
            and not req_auth_countries
            and sponsorship_available is None
            and not requires_clearance
        ):
            enriched = self._enricher.extract_restrictions(full_text)
            if enriched is not None:
                req_auth_countries.update(
                    normalize_country(c) for c in enriched.requires_work_auth_countries
                )
                sponsorship_available = enriched.sponsorship_available
                requires_clearance = enriched.requires_security_clearance
                extraction_certainty = 0.75
                extraction_source = "llm_enriched"

        if complex_clauses:
            extraction_certainty = min(extraction_certainty, 0.85)

        return ExtractedRestrictions(
            requires_work_auth_countries=sorted(req_auth_countries),
            sponsorship_available=sponsorship_available,
            requires_citizenship_countries=sorted(req_citizen_countries),
            requires_security_clearance=requires_clearance,
            complex_conditional_clauses=complex_clauses,
            extraction_certainty=extraction_certainty,
            extraction_source=extraction_source,
        )

    def _detect_jd_contradictions(
        self,
        job,
        restrictions: ExtractedRestrictions,
        conflicts: list[ConflictRecord],
    ) -> None:
        combined_text = " ".join(
            part
            for part in [
                job.raw_description or "",
                job.location.raw_text if job.location and job.location.raw_text else "",
                " ".join(job.employment_restrictions),
            ]
            if part
        ).lower()

        # 1. Experience contradictions (e.g. min_experience=5 vs "0 years required" or "fresh grad 0-1")
        if job.minimum_experience_years is not None and job.minimum_experience_years >= 3.0:
            if re.search(
                r"\b(?:0\s*(?:years?|yrs?)\s*(?:of\s+)?experience|no\s+prior\s+experience\s+required"
                r"|fresh\s+graduates?\s+welcome|entry[\s-]level\s*\(?0)",
                combined_text,
            ):
                conflicts.append(
                    ConflictRecord(
                        field="minimum_experience",
                        severity="CRITICAL",
                        description=(
                            f"Job requires minimum {job.minimum_experience_years} years experience "
                            "while description states 0 years / no prior experience required."
                        ),
                    )
                )

        # Also check contradictory numbers inside raw_description itself
        exp_mentions = [
            float(m.group(1))
            for m in re.finditer(
                r"\b(?:minimum|at least|requires?)\s+(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)",
                combined_text,
            )
        ]
        if exp_mentions and job.minimum_experience_years is not None:
            for mentioned in exp_mentions:
                if abs(mentioned - job.minimum_experience_years) >= 2.0:
                    conflicts.append(
                        ConflictRecord(
                            field="minimum_experience",
                            severity="CRITICAL",
                            description=(
                                f"Structured minimum_experience_years ({job.minimum_experience_years}) "
                                f"contradicts text requirement ({mentioned} years)."
                            ),
                        )
                    )
                    break

        # 2. Location / work-mode contradictions (e.g. Remote worldwide vs Onsite only)
        has_worldwide_remote = bool(
            (job.location and job.location.remote_worldwide)
            or re.search(
                r"\b(?:remote\s+worldwide|work\s+from\s+anywhere|100%\s+remote\s+global)\b",
                combined_text,
            )
        )
        has_strict_onsite = bool(
            (job.location and job.location.work_mode == WorkMode.ONSITE)
            or re.search(
                r"\b(?:on[\s-]?site\s+only|strictly\s+on[\s-]?site|must\s+work\s+in[\s-]?office"
                r"|5\s+days\s*(?:/\s*week|a\s+week)?\s+in[\s-]?office)\b",
                combined_text,
            )
        )
        if has_worldwide_remote and has_strict_onsite:
            conflicts.append(
                ConflictRecord(
                    field="location",
                    severity="CRITICAL",
                    description="Job specifies both worldwide remote and strict onsite/in-office only.",
                )
            )

        # 3. Education contradictions (e.g. mandatory Master/PhD vs "no degree required")
        if (
            job.educational_qualifications
            and job.educational_qualifications.is_mandatory
            and parse_degree_level(job.educational_qualifications.minimum_degree).value
            >= DegreeLevel.BACHELOR.value
            and re.search(r"\bno\s+degree\s+required\b", combined_text)
        ):
            conflicts.append(
                ConflictRecord(
                    field="education",
                    severity="CRITICAL",
                    description="Job specifies a mandatory degree while text states no degree required.",
                )
            )
