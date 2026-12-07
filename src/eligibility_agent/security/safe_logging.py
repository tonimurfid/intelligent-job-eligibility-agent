from __future__ import annotations

import logging
import traceback

from eligibility_agent.security.pii_redactor import redact_payload, redact_text


class PIIRedactingFilter(logging.Filter):
    """Scrubs log messages and args before emission."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg, _ = redact_text(record.msg)
        if isinstance(record.args, dict):
            record.args, _ = redact_payload(record.args)
        elif isinstance(record.args, tuple):
            record.args = tuple(
                redact_text(a)[0]
                if isinstance(a, str)
                else (
                    redact_text(str(a))[0]
                    if not isinstance(a, (int, float, bool, type(None)))
                    else a
                )
                for a in record.args
            )
        return True


class SafeTracebackFormatter(logging.Formatter):
    """Scrubs exc_info tracebacks so leaked PII/secrets inside exceptions never hit log sinks."""

    def formatException(self, ei) -> str:  # type: ignore[override]
        raw_tb = "".join(traceback.format_exception(*ei))
        redacted_tb, _ = redact_text(raw_tb)
        return redacted_tb


def configure_safe_logging(level_name: str = "INFO") -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)
    handler = logging.StreamHandler()
    handler.addFilter(PIIRedactingFilter())
    handler.setFormatter(
        SafeTracebackFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root.handlers = [handler]
