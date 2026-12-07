from __future__ import annotations

import re
from datetime import date
from typing import Any

MAX_REDACT_CHUNK = 10_000

VALID_ID_PROVINCES = frozenset(
    {
        "11",
        "12",
        "13",
        "14",
        "15",
        "16",
        "17",
        "18",
        "19",
        "21",
        "31",
        "32",
        "33",
        "34",
        "35",
        "36",
        "51",
        "52",
        "53",
        "61",
        "62",
        "63",
        "64",
        "65",
        "71",
        "72",
        "73",
        "74",
        "75",
        "76",
        "81",
        "82",
        "91",
        "92",
        "93",
        "94",
        "95",
        "96",
    }
)

SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "JWT",
        re.compile(
            r"\beyJ[A-Za-z0-9_-]{10,200}\.eyJ[A-Za-z0-9_-]{10,400}\.[A-Za-z0-9_-]{10,200}\b"
        ),
    ),
    ("BEARER_TOKEN", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,256}\b", re.IGNORECASE)),
    ("AWS_KEY", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    (
        "API_KEY",
        re.compile(
            r"\b(?:sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,120}"
            r"|gh[pousr]_[A-Za-z0-9]{20,100}"
            r"|xox[baprs]-[A-Za-z0-9-]{16,100})\b"
        ),
    ),
    (
        "GENERIC_SECRET",
        re.compile(
            r"\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|password|passwd|db_url)"
            r"\s*[:=]\s*['\"]?[^\s'\"]{6,128}['\"]?",
            re.IGNORECASE,
        ),
    ),
]

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,128}\.[A-Za-z]{2,12}\b")),
    ("US_SSN", re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    (
        "PASSPORT_OR_VISA",
        re.compile(
            r"\b(?:passport|paspor|visa)\s*(?:no\.?|number|#|:)?\s*(?=[A-Z0-9]*\d)[A-Z0-9]{6,12}\b",
            re.IGNORECASE,
        ),
    ),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
    (
        "BANK_ACCOUNT",
        re.compile(
            r"\b(?:account|acct|rekening|rek|routing)\s*(?:no\.?|number|#|:)?\s*\d{8,18}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "SALARY_MENTION",
        re.compile(
            r"\b(?:current\s+salary|gaji\s+saat\s+ini|bank\s+balance|net\s+worth)"
            r"\s*[:=]?\s*(?:USD|IDR|Rp|\$|€)?\s*\d[\d.,]{2,15}\s*(?:k|m|jt|juta)?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]\d{3,4}[\s.-]\d{3,5}(?!\d)"
        ),
    ),
]

SIXTEEN_DIGITS_RE = re.compile(r"\b(\d{16})\b")
CARD_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")

SENSITIVE_DICT_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "token",
        "authorization",
        "api_key",
        "ssn",
        "nik",
        "ktp",
        "passport",
        "passport_number",
        "visa_number",
        "bank_account",
        "iban",
        "credit_card",
        "phone",
        "email",
    }
)

PRESERVED_NUMERIC_KEYS = frozenset(
    {
        "total_experience_years",
        "minimum_experience_years",
        "max_notice_period_days",
        "graduation_year",
        "confidence_score",
        "skill_match_ratio",
        "duration_ms",
        "latency_ms",
        "redaction_count",
    }
)


def _is_valid_luhn(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _is_valid_indonesian_nik(nik: str) -> bool:
    if len(nik) != 16 or not nik.isdigit():
        return False
    prov = nik[0:2]
    day_raw = int(nik[6:8])
    month = int(nik[8:10])
    year_2 = int(nik[10:12])
    serial = nik[12:16]
    if prov not in VALID_ID_PROVINCES or serial == "0000":
        return False
    day = day_raw - 40 if 41 <= day_raw <= 71 else day_raw
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return False
    full_year = 2000 + year_2 if year_2 <= 29 else 1900 + year_2
    try:
        date(full_year, month, day)
        return True
    except ValueError:
        return False


def redact_text(text: str | None) -> tuple[str, list[str]]:
    """Return (redacted_text, detected_categories) using bounded linear-time patterns."""
    if not text:
        return "", []

    detected: set[str] = set()
    chunks = [text[i : i + MAX_REDACT_CHUNK] for i in range(0, len(text), MAX_REDACT_CHUNK)]
    redacted_chunks: list[str] = []

    for chunk in chunks:
        s = chunk
        for label, pattern in SECRET_PATTERNS + PII_PATTERNS:
            if pattern.search(s):
                detected.add(label)
                s = pattern.sub(f"[REDACTED_{label}]", s)

        def _replace_nik(m: re.Match[str]) -> str:
            val = m.group(1)
            if _is_valid_indonesian_nik(val):
                detected.add("ID_NIK")
                return "[REDACTED_ID_NIK]"
            return val

        s = SIXTEEN_DIGITS_RE.sub(_replace_nik, s)

        def _replace_card(m: re.Match[str]) -> str:
            raw = m.group(0)
            digits = re.sub(r"[ -]", "", raw)
            if _is_valid_luhn(digits):
                detected.add("CREDIT_CARD")
                return "[REDACTED_CREDIT_CARD]"
            return raw

        s = CARD_CANDIDATE_RE.sub(_replace_card, s)
        redacted_chunks.append(s)

    return "".join(redacted_chunks), sorted(detected)


def redact_payload(data: Any) -> tuple[Any, int]:
    """Recursively scrub dict/list payloads while preserving structured numeric evaluation fields."""
    count = 0

    def _walk(obj: Any) -> Any:
        nonlocal count
        if isinstance(obj, dict):
            cleaned: dict[str, Any] = {}
            for k, v in obj.items():
                key_lower = str(k).lower()
                if key_lower in SENSITIVE_DICT_KEYS:
                    cleaned[k] = "[REDACTED_FIELD]"
                    count += 1
                elif key_lower in PRESERVED_NUMERIC_KEYS and isinstance(v, (int, float)):
                    cleaned[k] = v
                else:
                    cleaned[k] = _walk(v)
            return cleaned
        if isinstance(obj, list):
            return [_walk(item) for item in obj]
        if isinstance(obj, str):
            redacted, cats = redact_text(obj)
            count += len(cats)
            return redacted
        return obj

    return _walk(data), count
