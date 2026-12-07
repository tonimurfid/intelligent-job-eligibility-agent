from __future__ import annotations

import json
import re
from collections import deque
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz

from eligibility_agent.domain.models import SkillMatchDetail

ONTOLOGY_PATH = Path(__file__).with_name("skill_ontology.json")


def normalize_skill_token(raw: str) -> str:
    cleaned = raw.strip().lower()
    cleaned = re.sub(r"[\s_/]+", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9+#.\- ]", "", cleaned)
    return cleaned.strip()


class SkillOntology:
    """3-Tier Deterministic Neuro-Symbolic Skill Matcher (Exact/Alias -> DAG -> Guarded Fuzzy)."""

    def __init__(self, data: dict) -> None:
        self._alias_to_canonical: dict[str, str] = {}
        for canonical, aliases in data.get("canonical_aliases", {}).items():
            norm_canon = normalize_skill_token(canonical)
            self._alias_to_canonical[norm_canon] = canonical
            self._alias_to_canonical[canonical.lower()] = canonical
            for alias in aliases:
                self._alias_to_canonical[normalize_skill_token(alias)] = canonical

        self._implication_dag: dict[str, list[str]] = data.get("implication_dag", {})
        self._anti_alias_pairs: set[frozenset[str]] = {
            frozenset((normalize_skill_token(a), normalize_skill_token(b)))
            for a, b in data.get("anti_alias_pairs", [])
        }
        self._short_exact_only: set[str] = {
            normalize_skill_token(tok) for tok in data.get("short_exact_only_tokens", [])
        }

    def canonicalize(self, raw_skill: str) -> tuple[str, bool]:
        """Return (canonical_name, matched_via_alias)."""
        norm = normalize_skill_token(raw_skill)
        if not norm:
            return "", False
        if norm in self._alias_to_canonical:
            canon = self._alias_to_canonical[norm]
            is_alias = norm != normalize_skill_token(canon)
            return canon, is_alias
        # Try underscore form as well (e.g., "deep learning" -> "deep_learning")
        underscored = norm.replace(" ", "_")
        if underscored in self._alias_to_canonical:
            canon = self._alias_to_canonical[underscored]
            return canon, True
        return norm, False

    def expand_implied_parents(self, canonical_skill: str) -> dict[str, str]:
        """Traverse one-way child -> parent DAG; returns {implied_parent: direct_source_skill}."""
        implied: dict[str, str] = {}
        queue: deque[str] = deque([canonical_skill])
        visited: set[str] = {canonical_skill}
        while queue:
            current = queue.popleft()
            for parent in self._implication_dag.get(current, []):
                if parent not in visited:
                    visited.add(parent)
                    implied[parent] = canonical_skill
                    queue.append(parent)
        return implied

    def _is_anti_alias(self, a: str, b: str) -> bool:
        pair = frozenset((normalize_skill_token(a), normalize_skill_token(b)))
        return pair in self._anti_alias_pairs

    def _fuzzy_allowed(self, token_a: str, token_b: str) -> bool:
        norm_a = normalize_skill_token(token_a)
        norm_b = normalize_skill_token(token_b)
        if len(norm_a) < 4 or len(norm_b) < 4:
            return False
        if norm_a in self._short_exact_only or norm_b in self._short_exact_only:
            return False
        if self._is_anti_alias(norm_a, norm_b):
            return False
        return True

    def match_required_skills(
        self, candidate_skills: list[str], required_skills: list[str]
    ) -> list[SkillMatchDetail]:
        # Deduplicate candidate skills preserving canonical & raw forms
        cand_exact: dict[str, str] = {}
        cand_implied: dict[str, str] = {}
        for raw_c in candidate_skills:
            if not raw_c or not raw_c.strip():
                continue
            canon_c, _ = self.canonicalize(raw_c)
            if not canon_c:
                continue
            cand_exact.setdefault(canon_c, raw_c.strip())
            for parent, src in self.expand_implied_parents(canon_c).items():
                cand_implied.setdefault(parent, cand_exact[src])

        seen_req: set[str] = set()
        results: list[SkillMatchDetail] = []

        for raw_r in required_skills:
            if not raw_r or not raw_r.strip():
                continue
            canon_r, req_via_alias = self.canonicalize(raw_r)
            if not canon_r or canon_r in seen_req:
                continue
            seen_req.add(canon_r)

            # Tier 1: Exact / Canonical Alias Match
            if canon_r in cand_exact:
                cand_raw = cand_exact[canon_r]
                same_surface = normalize_skill_token(cand_raw) == normalize_skill_token(raw_r)
                method = "exact" if (same_surface and not req_via_alias) else "alias"
                results.append(
                    SkillMatchDetail(
                        required_skill=raw_r.strip(),
                        canonical_required=canon_r,
                        matched=True,
                        matched_via=cand_raw,
                        match_method=method,
                        certainty=1.0,
                    )
                )
                continue

            # Tier 2: Directed Implication DAG (child -> parent only)
            if canon_r in cand_implied:
                results.append(
                    SkillMatchDetail(
                        required_skill=raw_r.strip(),
                        canonical_required=canon_r,
                        matched=True,
                        matched_via=cand_implied[canon_r],
                        match_method="dag_implication",
                        certainty=0.92,
                    )
                )
                continue

            # Tier 3: Guarded RapidFuzz Fallback
            best_score = 0.0
            best_cand_raw: str | None = None
            norm_r = normalize_skill_token(canon_r)
            threshold = 88.0 if len(norm_r) <= 6 else 85.0

            for canon_c, raw_c in cand_exact.items():
                if not self._fuzzy_allowed(canon_r, canon_c):
                    continue
                score = float(fuzz.ratio(norm_r, normalize_skill_token(canon_c)))
                if score >= threshold and score > best_score:
                    best_score = score
                    best_cand_raw = raw_c

            if best_cand_raw is not None:
                results.append(
                    SkillMatchDetail(
                        required_skill=raw_r.strip(),
                        canonical_required=canon_r,
                        matched=True,
                        matched_via=best_cand_raw,
                        match_method="fuzzy",
                        certainty=0.85,
                    )
                )
            else:
                results.append(
                    SkillMatchDetail(
                        required_skill=raw_r.strip(),
                        canonical_required=canon_r,
                        matched=False,
                        matched_via=None,
                        match_method="none",
                        certainty=1.0,
                    )
                )

        return results


@lru_cache(maxsize=1)
def get_skill_ontology() -> SkillOntology:
    with ONTOLOGY_PATH.open("r", encoding="utf-8") as fh:
        return SkillOntology(json.load(fh))
