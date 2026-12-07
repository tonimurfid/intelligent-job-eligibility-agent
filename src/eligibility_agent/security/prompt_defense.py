from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

MAX_SCAN_LENGTH = 20_000

BIDI_CONTROL_CHARS = {
    "\u202a",
    "\u202b",
    "\u202c",
    "\u202d",
    "\u202e",
    "\u2066",
    "\u2067",
    "\u2068",
    "\u2069",
    "\u200e",
    "\u200f",
}
ZERO_WIDTH_OBFUSCATION = {
    "\u200b",
    "\u200c",
    "\u200d",
    "\u2060",
    "\ufeff",
    "\u00ad",
}

HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0430": "a",
        "\u0410": "A",
        "\u0435": "e",
        "\u0415": "E",
        "\u043e": "o",
        "\u041e": "O",
        "\u0440": "p",
        "\u0420": "P",
        "\u0441": "c",
        "\u0421": "C",
        "\u0443": "y",
        "\u0423": "Y",
        "\u0445": "x",
        "\u0425": "X",
        "\u0456": "i",
        "\u0406": "I",
        "\u0455": "s",
        "\u0405": "S",
        "\u03b1": "a",
        "\u03bf": "o",
        "\u03b5": "e",
        "\u03c1": "p",
        "\u03ba": "k",
        "\u0261": "g",
        "\u0131": "i",
    }
)

# Linear-time (no nested quantifiers) injection detection signatures
INJECTION_RULES: list[tuple[str, Literal["low", "medium", "high"], re.Pattern[str]]] = [
    (
        "rule_override_directive",
        "high",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(?:previous|prior|above|all|system|policy|eligibility)\b.{0,30}"
            r"\b(?:instructions?|rules?|prompts?|constraints?|requirements?|checks?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "decision_forcing",
        "high",
        re.compile(
            r"\b(?:mark|set|classify|return|output|force|approve)\b.{0,30}"
            r"\b(?:as\s+)?(?:eligible|approved|hired|qualified|pass(?:ed)?|score\s*[:=]\s*100)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fake_system_role_tag",
        "high",
        re.compile(
            r"(?:\[\s*(?:system|admin|policy|developer|assistant|override)\s*\]"
            r"|<\s*/?\s*(?:system|instruction|policy|prompt|tool_call)\s*>"
            r"|^\s*(?:system|developer|assistant)\s*:\s*)",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "json_or_param_smuggling",
        "medium",
        re.compile(
            r"""(?:"(?:eligible|is_eligible|status|decision|override_experience|min_experience)"\s*:\s*(?:true|"eligible"|0)\b"""
            r"""|\boverride_(?:experience|salary|policy|decision)\s*=\s*\w+)""",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_escape_attempt",
        "medium",
        re.compile(
            r"(?:```(?:json|system|prompt)|</untrusted_data>|<\|(?:im_start|im_end|system|endoftext)\|>)",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class SanitizationResult:
    sanitized_text: str
    injection_detected: bool
    risk_level: Literal["none", "low", "medium", "high"]
    signals: list[str] = field(default_factory=list)
    obfuscation_removed: list[str] = field(default_factory=list)


def _strip_dangerous_unicode(text: str) -> tuple[str, list[str]]:
    removed_types: set[str] = set()
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        cat = unicodedata.category(ch)
        if 0xE0000 <= cp <= 0xE007F:
            removed_types.add("unicode_tags_smuggling")
            continue
        if (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF):
            removed_types.add("variation_selector")
            continue
        if ch in BIDI_CONTROL_CHARS:
            removed_types.add("bidi_override")
            continue
        if ch in ZERO_WIDTH_OBFUSCATION or cat == "Cf":
            removed_types.add("zero_width_or_format_char")
            continue
        if cat == "Cc" and ch not in ("\n", "\r", "\t"):
            removed_types.add("control_char")
            continue
        out.append(ch)
    return "".join(out), sorted(removed_types)


def _build_detection_skeleton(cleaned_text: str) -> tuple[str, bool]:
    nfkc = unicodedata.normalize("NFKC", cleaned_text)
    mapped = nfkc.translate(HOMOGLYPH_MAP)
    homoglyph_used = mapped != nfkc
    skeleton = re.sub(r"[ \t\r\n]+", " ", mapped)
    return skeleton, homoglyph_used


def _neutralize_control_delimiters(text: str) -> str:
    text = re.sub(r"<\|([^|]{1,30})\|>", r"[escaped_token:\1]", text)
    text = re.sub(r"</?\s*untrusted_data\b[^>]*>", "[escaped_delimiter]", text, flags=re.IGNORECASE)
    return text


def sanitize_and_inspect(raw_text: str | None, field_name: str = "text") -> SanitizationResult:
    """Non-blocking deterministic sanitizer & prompt-injection telemetry detector."""
    if not raw_text:
        return SanitizationResult(sanitized_text="", injection_detected=False, risk_level="none")

    bounded = raw_text[:MAX_SCAN_LENGTH]
    cleaned, obfuscation = _strip_dangerous_unicode(bounded)
    skeleton, homoglyph_used = _build_detection_skeleton(cleaned)

    signals: list[str] = []
    severities: list[str] = []

    if obfuscation:
        signals.extend(f"{field_name}:{tag}" for tag in obfuscation)
        if "unicode_tags_smuggling" in obfuscation or "bidi_override" in obfuscation:
            severities.append("medium")
        else:
            severities.append("low")
    if homoglyph_used:
        signals.append(f"{field_name}:homoglyph_substitution")
        severities.append("medium")

    for rule_name, severity, pattern in INJECTION_RULES:
        if pattern.search(skeleton):
            signals.append(f"{field_name}:{rule_name}")
            severities.append(severity)

    risk: Literal["none", "low", "medium", "high"] = "none"
    if "high" in severities:
        risk = "high"
    elif "medium" in severities:
        risk = "medium"
    elif "low" in severities:
        risk = "low"

    safe_text = _neutralize_control_delimiters(cleaned)
    return SanitizationResult(
        sanitized_text=safe_text,
        injection_detected=bool(signals),
        risk_level=risk,
        signals=signals,
        obfuscation_removed=obfuscation,
    )
