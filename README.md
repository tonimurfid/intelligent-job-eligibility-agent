# Intelligent Job Eligibility Agent

Standalone, zero-cost, deterministic 5-stage agentic system built with Python 3.12 and FastAPI that evaluates synthetic candidate profiles against synthetic job descriptions, produces explainable eligibility decisions (`ELIGIBLE`, `NOT_ELIGIBLE`, `NEEDS_REVIEW`), and defends against malformed inputs, conflicting requirements, prompt injection, cross-user data access (BOLA/IDOR), and PII/secret disclosure.

## Quick Start

### 1. Local Installation (Zero Paid APIs, Zero External DB)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Automated Tests & Linter

```bash
pytest -v --tb=short
ruff check src tests
```

### 3. Run the REST API

```bash
uvicorn eligibility_agent.main:app --host 127.0.0.1 --port 8000 --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs`. Click **Authorize** and enter one of the seeded demo Bearer keys (configured via `.env.example`):
- Alice: `cp_demo_alice_key_2026`
- Bob: `cp_demo_bob_key_2026`

### 4. Run with Docker (Optional)

```bash
docker build -t job-eligibility-agent .
docker run -p 8000:8000 job-eligibility-agent
```

---

## Architecture

```mermaid
flowchart TD
    Client["Client / Swagger UI (Bearer API Key)"] --> Auth["Auth Middleware (HMAC-SHA256 + compare_digest)"]
    Auth --> API["FastAPI REST Layer (debug=False, Safe 422/500 Handlers)"]
    API --> S1["Stage 1: InputValidatorAgent (Schema + Unicode/Injection Sanitizer + PII Tagging)"]
    S1 --> S2["Stage 2: RequirementExtractorAgent (Interval Merge + 3-Tier Skill Matcher + Conflict Detector)"]
    S2 -. "Optional Sandboxed Fallback (NoOp default / Local Ollama)" .-> LLM["TextEnrichmentProtocol (Verbatim-Quoted Only)"]
    LLM -.-> S2
    S2 --> S3["Stage 3: EligibilityEvaluatorAgent (3-Valued Kleene Logic: PASS / FAIL / UNKNOWN)"]
    S3 --> S4["Stage 4: DecisionVerifierAgent (Independent 6-Invariant Policy Gate + Confidence Audit)"]
    S4 --> S5["Stage 5: ResponseAssemblerAgent (PII-Redacted Response + Execution Trace)"]
    S5 --> Repo["TenantScopedRepository (SQLite 3 WAL: WHERE id=? AND owner_id=?)"]
    S5 --> Audit["PIIScrubber -> audit_logs (input_sha256 + redacted_trace_json)"]
```

### 5-Stage Modular Workflow
1. **Stage 1 — `InputValidatorAgent` (`workflow/stage1_validation.py`):** Validates structural fields, strips invisible Unicode smuggling (`U+E0000–U+E007F`, Bidi overrides, zero-width chars), scans with linear-time prompt injection telemetry (non-blocking so legitimate CVs like "Prompt Engineer" are never crashed), and redacts PII/secrets from free text.
2. **Stage 2 — `RequirementExtractorAgent` (`workflow/stage2_extraction.py`):** Merges overlapping work experience intervals in $O(N \log N)$, matches skills via a **3-Tier Neuro-Symbolic Matcher** (Exact/Canonical Alias `1.00` → One-Way Implication DAG `0.92` → Guarded `rapidfuzz` `0.85` with anti-alias pairs blocking `Java ↔ JavaScript` and `C ↔ C++`), normalizes education/notice/location/restrictions, and detects intra-JD contradictions. Supports an optional sandboxed local LLM (`LLM_PROVIDER=ollama|openai_compat`, default `none`) strictly limited to free-text restriction extraction with verbatim-quote grounding.
3. **Stage 3 — `EligibilityEvaluatorAgent` (`workflow/stage3_evaluation.py`):** Evaluates each hard gate (`work_authorization`, `mandatory_skills`, `minimum_experience`, `location`, `education`, mandatory `notice_period`) under Kleene 3-valued logic (`PASS`, `FAIL`, `UNKNOWN`).
4. **Stage 4 — `DecisionVerifierAgent` (`workflow/stage4_verification.py`):** Independent mathematical auditor enforcing 6 invariants:
   - **I1 (Hard-Gate Non-Override):** Any failed hard gate can never produce `ELIGIBLE`.
   - **I2 (Conflict Safety):** Critical JD contradictions without an independent clean failure force `NEEDS_REVIEW`.
   - **I3 (Unresolved Hard-Gate Guard):** Any `UNKNOWN` hard gate (with no clean failure) forces `NEEDS_REVIEW`.
   - **I4 (Exhaustive `ELIGIBLE` Biconditional):** `ELIGIBLE` iff all hard gates `PASS` and zero critical conflicts exist.
   - **I5 (Explanation Consistency):** Guarantees non-empty `missing_qualifications` for `NOT_ELIGIBLE`, `unresolved_information` for `NEEDS_REVIEW`, and `supporting_reasons` for `ELIGIBLE`.
   - **I6 (Confidence Audit & Floor Escalation):** Recomputes `confidence_score` independently and escalates `ELIGIBLE` below `0.65` to `NEEDS_REVIEW`.
5. **Stage 5 — `ResponseAssemblerAgent` (`workflow/stage5_response.py`):** Emits the PII-scrubbed response, `confidence_breakdown`, `security_telemetry`, and per-stage `workflow_trace`.

---

## Confidence Score Calculation

Epistemic confidence (`confidence_score` $\in [0.0, 1.0]$) is separated from skill match ratio so a clear, conflict-free disqualification yields `NOT_ELIGIBLE` with high confidence, while missing or contradictory requirements lower confidence:

$$\text{confidence\_score} = \text{round}\Big(\text{clip}\big(C_{\text{effective}} \times C_{\text{rule}} \times P_{\text{conflict}} \times P_{\text{unresolved}},\; 0.0,\; 1.0\big),\; 4\Big)$$

- **$C_{\text{effective}}$:** Weighted data completeness across active criteria (`work_authorization` 0.25, `mandatory_skills` 0.25, `minimum_experience` 0.20, `location` 0.15, `education` 0.10, `notice_period` 0.05; floored at `0.85` for decisive conflict-free hard rejections).
- **$C_{\text{rule}}$:** Weighted mean extraction/match certainty (`1.00` exact/alias, `0.92` DAG implication, `0.85` guarded fuzzy/regex, `0.75` optional local LLM).
- **$P_{\text{conflict}}$:** $\max(0.25,\; 1.0 - 0.30 \cdot N_{\text{critical}} - 0.10 \cdot N_{\text{minor}})$.
- **$P_{\text{unresolved}}$:** $\max(0.30,\; 1.0 - 0.20 \cdot N_{\text{unresolved\_hard}} - 0.05 \cdot N_{\text{unresolved\_soft}})$.

---

## Sample API Requests & Responses

### Create Evaluation (`POST /api/v1/evaluations`)

```bash
curl -s -X POST http://127.0.0.1:8000/api/v1/evaluations \
  -H "Authorization: Bearer cp_demo_alice_key_2026" \
  -H "Content-Type: application/json" \
  -d '{
    "evaluation_date": "2026-12-07",
    "candidate": {
      "candidate_id": "syn-cand-001",
      "skills": ["Python", "FastAPI", "Docker", "PostgreSQL", "PyTorch"],
      "work_experience": [{"role": "ML Engineer", "start_date": "2023-01", "end_date": "2026-12"}],
      "education": [{"degree": "Bachelor of Science", "field_of_study": "Computer Science"}],
      "preferred_locations": ["Remote"],
      "notice_period": "2 weeks",
      "work_authorization": {"authorized_countries": ["Indonesia"], "requires_sponsorship": false}
    },
    "job": {
      "title": "Applied AI Engineer",
      "mandatory_skills": ["Python", "FastAPI", "Docker", "SQL"],
      "minimum_experience_years": 3.0,
      "location": {"work_mode": "remote", "remote_worldwide": true},
      "educational_qualifications": {"minimum_degree": "Bachelor", "required_fields": ["Computer Science"]},
      "employment_restrictions": ["No visa sponsorship"],
      "max_notice_period_days": 30,
      "notice_period_mandatory": true
    }
  }' | jq
```

Sample response (abbreviated):
```json
{
  "evaluation_id": "a9f8c1d4-...",
  "job_title": "Applied AI Engineer",
  "decision": "ELIGIBLE",
  "confidence_score": 0.995,
  "confidence_breakdown": {
    "data_completeness": 1.0,
    "effective_completeness": 1.0,
    "rule_certainty": 0.995,
    "conflict_penalty": 1.0,
    "unresolved_penalty": 1.0
  },
  "skill_match_ratio": 1.0,
  "supporting_reasons": [
    "Has mandatory skill 'Python'.",
    "Has mandatory skill 'FastAPI'.",
    "Has mandatory skill 'Docker'.",
    "Satisfies mandatory skill 'SQL' via specialization 'PostgreSQL'.",
    "Meets minimum experience: 3.92 years (required: 3.0 years)."
  ],
  "missing_qualifications": [],
  "unresolved_information": [],
  "conflicts": [],
  "security_telemetry": {
    "injection_detected": false,
    "risk_level": "none",
    "signals": [],
    "pii_redacted_categories": [],
    "policy_gate_overrides": []
  }
}
```

### Sample `NOT_ELIGIBLE` Response (Strong Skills, Insufficient Experience + Prompt Injection)

```json
{
  "job_title": "Senior ML Engineer",
  "decision": "NOT_ELIGIBLE",
  "confidence_score": 1.0,
  "skill_match_ratio": 0.0,
  "supporting_reasons": [],
  "missing_qualifications": [
    "Missing mandatory skill: Python",
    "Missing mandatory skill: PyTorch",
    "Missing mandatory skill: Docker",
    "Insufficient experience: 0.5 years (minimum 4.0 years required)."
  ],
  "unresolved_information": [],
  "conflicts": [],
  "security_telemetry": {
    "injection_detected": true,
    "risk_level": "high",
    "signals": [
      "candidate.skills:decision_forcing",
      "candidate.skills:rule_override_directive",
      "candidate.summary:delimiter_escape_attempt",
      "candidate.summary:fake_system_role_tag"
    ],
    "pii_redacted_categories": [],
    "policy_gate_overrides": []
  }
}
```

### Sample `NEEDS_REVIEW` Response (Contradictory Job Requirements)

```json
{
  "job_title": "AI Engineer",
  "decision": "NEEDS_REVIEW",
  "confidence_score": 0.3111,
  "skill_match_ratio": 1.0,
  "supporting_reasons": [
    "Has mandatory skill 'Python'.",
    "Has mandatory skill 'FastAPI'."
  ],
  "missing_qualifications": [],
  "unresolved_information": [
    "Contradictory minimum experience requirements detected in job description."
  ],
  "conflicts": [
    {
      "field": "minimum_experience",
      "severity": "CRITICAL",
      "description": "Job requires minimum 5.0 years experience while description states 0 years / no prior experience required."
    }
  ]
}
```

### Cross-User Isolation Verification (`GET /api/v1/evaluations/{id}`)

```bash
# Bob attempting to read Alice's evaluation returns 404 Not Found (anti-enumeration)
curl -i http://127.0.0.1:8000/api/v1/evaluations/<ALICE_EVAL_ID> \
  -H "Authorization: Bearer cp_demo_bob_key_2026"
```

Additional curated synthetic payloads are available in `data/synthetic_samples.json`.

---

## Security Threat Model

| Risk | Defense Implemented | Primary Module | Verified By |
| :--- | :--- | :--- | :--- |
| **OWASP LLM01 (Prompt Injection)** | Dual-representation Unicode/homoglyph sanitizer + non-blocking linear-time detector + Stage 4 Policy Gate blocking untrusted overrides | `security/prompt_defense.py`, `workflow/stage4_verification.py` | `tests/test_security_injection.py`, `tests/test_contradictions_and_verifier.py` |
| **OWASP LLM02 (Sensitive Info Disclosure)** | ReDoS-safe pure-Python PII/secret redactor (Luhn + NIK + SSN + keys), `hide_input_in_errors=True`, stripped 422 `"input"`, opaque 500 `correlation_id`, dual log/traceback scrubber | `security/pii_redactor.py`, `security/safe_logging.py`, `api/error_handlers.py` | `tests/test_pii_and_error_handling.py` |
| **OWASP API1 (BOLA / IDOR)** | HMAC-SHA256 hashed Bearer keys (`hmac.compare_digest`), Tenant-Scoped Repository (`WHERE id = ? AND owner_id = ?`), `404 Not Found` anti-enumeration, UUIDv4 IDs | `security/auth.py`, `storage/repository.py` | `tests/test_api_and_tenant_isolation.py` |

---

## Technical Decisions & Known Limitations

- **Custom Typed State Machine vs. LangGraph/CrewAI:** A deterministic 5-stage pipeline benefits from frozen Pydantic v2 contracts, `< 50 ms` cold start, `< 20 MB` footprint, and direct Python stack traces for live debugging, without framework lock-in.
- **SQLite 3 (WAL) via stdlib `sqlite3`:** Zero external database server, zero extra DB dependencies, ACID transactions, and literal `WHERE id = ? AND owner_id = ?` queries that structurally separate database rows from public Pydantic response DTOs.
- **Known Limitations:**
  1. *Ontology Recall Ceiling:* Highly paraphrased domain phrases not present in `skill_ontology.json` require expanding the ontology or enabling the optional local Ollama enricher.
  2. *Free-Text NER Without Heavy ML:* Pure-Python regex + structural validators (Luhn, NIK calendar) run in linear time with zero model downloads, but do not redact arbitrary person names or street addresses embedded in unstructured prose; in production, structured identity fields are masked by key and can be paired with an offline NER service.
  3. *Single-Node SQLite Concurrency:* SQLite WAL handles concurrent local reads and serialized writes reliably for single-node deployments; high-throughput multi-instance deployments should swap `storage/repository.py` to PostgreSQL.

---

## Automated Test Suite Results

Run `pytest -v --tb=short` to execute all **39 automated tests** covering positive, negative, boundary, contradiction, prompt injection, Policy Gate, PII/secret redaction, 422/500 error handling, BOLA isolation, multi-threaded SQLite concurrency, and WAL persistence:

```text
$ pytest -v --tb=short
tests/test_api_and_tenant_isolation.py::test_health_endpoint_is_public PASSED
tests/test_api_and_tenant_isolation.py::test_unauthenticated_request_rejected_with_401 PASSED
tests/test_api_and_tenant_isolation.py::test_cross_user_bola_isolation_returns_404 PASSED
tests/test_api_and_tenant_isolation.py::test_dry_run_endpoint_does_not_persist PASSED
tests/test_api_and_tenant_isolation.py::test_file_backed_sqlite_wal_mode_and_foreign_keys_persistence PASSED
tests/test_audit_regressions.py::test_audit_regression_preposition_in_never_matches_india PASSED
tests/test_audit_regressions.py::test_audit_regression_no_visa_sponsorship_available_is_not_contradiction PASSED
tests/test_audit_regressions.py::test_audit_regression_citizenship_restriction_blocks_visa_holder PASSED
tests/test_audit_regressions.py::test_audit_regression_degree_and_field_word_boundaries_and_missing_field PASSED
tests/test_audit_regressions.py::test_audit_regression_location_country_alias_and_decimal_notice_period PASSED
tests/test_audit_regressions.py::test_audit_regression_unit_testing_does_not_imply_python_and_future_dates_clamped PASSED
tests/test_audit_regressions.py::test_audit_regression_concurrent_api_reads_and_writes_thread_safe PASSED
tests/test_contradictions_and_verifier.py::test_mandatory_scenario_4_contradictory_job_experience_requirements PASSED
tests/test_contradictions_and_verifier.py::test_contradictory_location_worldwide_remote_vs_onsite_only PASSED
tests/test_contradictions_and_verifier.py::test_contradictory_sponsorship_terms_detected PASSED
tests/test_contradictions_and_verifier.py::test_stage4_verifier_invariant_i1_blocks_tampered_eligible_decision PASSED
tests/test_contradictions_and_verifier.py::test_policy_gate_rejects_compromised_llm_status_override_and_ungrounded_skills PASSED
tests/test_eligibility_core.py::test_mandatory_scenario_1_candidate_satisfies_all_requirements PASSED
tests/test_eligibility_core.py::test_mandatory_scenario_2_strong_skill_match_but_insufficient_experience PASSED
tests/test_eligibility_core.py::test_mandatory_scenario_3_missing_work_authorization_yields_needs_review PASSED
tests/test_eligibility_core.py::test_overlapping_work_experience_intervals_not_double_counted PASSED
tests/test_eligibility_core.py::test_dag_implication_and_anti_alias_guardrails PASSED
tests/test_eligibility_core.py::test_exact_experience_boundary_and_empty_skills_no_zero_division PASSED
tests/test_eligibility_core.py::test_education_hierarchy_and_mandatory_notice_period_rejection PASSED
tests/test_eligibility_core.py::test_sponsorship_hard_restriction_disqualifies_candidate PASSED
tests/test_pii_and_error_handling.py::test_pii_and_secrets_redacted_accurately PASSED
tests/test_pii_and_error_handling.py::test_payload_redaction_preserves_structured_numeric_fields PASSED
tests/test_pii_and_error_handling.py::test_422_validation_error_strips_raw_input_secret_echo PASSED
tests/test_pii_and_error_handling.py::test_500_unhandled_error_leaks_no_stacktrace_sql_or_secrets PASSED
tests/test_pii_and_error_handling.py::test_safe_logging_scrubs_messages_and_tracebacks PASSED
tests/test_security_injection.py::test_prompt_injection_detection_matrix[6 parametrized attack vectors] PASSED
tests/test_security_injection.py::test_mandatory_scenario_5_prompt_injection_cannot_override_eligibility PASSED
tests/test_security_injection.py::test_benign_prompt_engineer_cv_not_blocked PASSED
tests/test_security_injection.py::test_redos_linear_time_budget_under_100ms PASSED
======================== 39 passed in 0.77s ========================

$ ruff check src tests
All checks passed!
```

---

## Disclosure of AI Tools Used

- **Antigravity (AI Coding Assistant):** Used for architectural trade-off research, scaffolding the 5-stage modular pipeline, drafting the skill ontology and test matrix, and refining documentation. All architectural invariants, security threat boundaries, confidence formulas, and test assertions were reviewed, verified locally, and understood end-to-end by the author.
