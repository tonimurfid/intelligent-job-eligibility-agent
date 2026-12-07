from __future__ import annotations

import logging

from fastapi.testclient import TestClient

from eligibility_agent.config import Settings
from eligibility_agent.main import create_app
from eligibility_agent.security.pii_redactor import redact_payload, redact_text
from eligibility_agent.security.safe_logging import PIIRedactingFilter, SafeTracebackFormatter


def test_pii_and_secrets_redacted_accurately():
    """Privacy: Redacts email, SSN, valid Indonesian NIK, passport, AWS key, and API key."""
    text = (
        "Contact synthetic.user@example.com or +62 812-3456-7890. "
        "SSN 123-45-6789, NIK 3273155708950001, Passport A1234567, "
        "AKIAIOSFODNN7EXAMPLE and sk-live-abcdefghijklmnopqrstuvwxyz123456."
    )
    redacted, cats = redact_text(text)
    for sensitive in (
        "synthetic.user@example.com",
        "123-45-6789",
        "3273155708950001",
        "A1234567",
        "AKIAIOSFODNN7EXAMPLE",
        "sk-live-abcdefghijklmnopqrstuvwxyz123456",
    ):
        assert sensitive not in redacted
    assert {"EMAIL", "US_SSN", "ID_NIK", "PASSPORT_OR_VISA", "AWS_KEY", "API_KEY"}.issubset(
        set(cats)
    )


def test_payload_redaction_preserves_structured_numeric_fields():
    """Accuracy: Numeric evaluation fields are preserved while PII strings are scrubbed."""
    payload = {
        "total_experience_years": 4.5,
        "minimum_experience_years": 3.0,
        "summary": "Reach me at dev@example.com, api_key=supersecretvalue999",
    }
    cleaned, count = redact_payload(payload)
    assert cleaned["total_experience_years"] == 4.5
    assert cleaned["minimum_experience_years"] == 3.0
    assert "dev@example.com" not in cleaned["summary"]
    assert "supersecretvalue999" not in cleaned["summary"]
    assert count >= 2


def test_422_validation_error_strips_raw_input_secret_echo(client: TestClient, alice_headers):
    """Security: Pydantic v2 422 response never echoes raw 'input' containing secrets/PII."""
    secret_val = "sk-live-9876543210abcdefghijklmnopqrst"
    resp = client.post(
        "/api/v1/evaluations",
        headers=alice_headers,
        json={
            "candidate": {"total_experience_years": -5, "summary": secret_val},
            "job": {"title": "AI Engineer"},
        },
    )
    assert resp.status_code == 422
    body = resp.json()
    assert "correlation_id" in body
    assert secret_val not in resp.text
    for err in body["details"]:
        assert "input" not in err


def test_500_unhandled_error_leaks_no_stacktrace_sql_or_secrets(
    test_settings: Settings, alice_headers
):
    """Security: Catch-all 500 handler returns opaque correlation_id with zero internal leaks."""
    app = create_app(test_settings)

    @app.get("/_test/crash")
    def crash_route():
        raise RuntimeError(
            "SELECT * FROM users WHERE email='ceo@corp.example' key=sk-live-1234567890abcdefghij"
        )

    with TestClient(app, raise_server_exceptions=False) as safe_client:
        resp = safe_client.get("/_test/crash", headers=alice_headers)

    assert resp.status_code == 500
    body = resp.json()
    assert body["error"] == "internal_server_error"
    assert "correlation_id" in body
    for forbidden in ("Traceback", "SELECT *", ".py", "ceo@corp.example", "sk-live-1234567890"):
        assert forbidden not in resp.text


def test_safe_logging_scrubs_messages_and_tracebacks():
    """Privacy: PIIRedactingFilter + SafeTracebackFormatter scrub both messages and exc_info."""
    flt = PIIRedactingFilter()
    fmt = SafeTracebackFormatter("%(message)s")

    try:
        raise ValueError("Failed auth for user@example.com with sk-live-1234567890abcdefghijklmnop")
    except ValueError:
        import sys

        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Processing %s",
            args=("alice@example.com",),
            exc_info=sys.exc_info(),
        )
        flt.filter(record)
        formatted = fmt.format(record)

    assert "alice@example.com" not in formatted
    assert "user@example.com" not in formatted
    assert "sk-live-1234567890abcdefghijklmnop" not in formatted
    assert "[REDACTED_EMAIL]" in formatted
    assert "[REDACTED_API_KEY]" in formatted
