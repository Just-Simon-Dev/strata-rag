"""Server-side secret and credential detection/redaction filter (#14)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

SECRET_FILTER_MODE = os.getenv("SECRET_FILTER_MODE", "reject").strip().lower()

# Ordered (label, regex) patterns for high-confidence credential detection
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b")),
    ("openai_or_api_key", re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{24,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{20,}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{16,}\.eyJ[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b")),
    ("url_basic_auth", re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@]+:[^/\s@]{6,}@[^\s/]+")),
]


@dataclass
class SecretScanResult:
    cleaned_text: str
    detected_types: list[str]
    redacted: bool


def scan_or_filter_secrets(
    text: str,
    mode: str | None = None,
) -> SecretScanResult:
    """Scan text for API keys/tokens and either reject, redact, or allow.

    mode: "reject" | "redact" | "off" (defaults to SECRET_FILTER_MODE env var).
    """
    active_mode = (mode or SECRET_FILTER_MODE or "reject").strip().lower()
    if active_mode == "off" or not text:
        return SecretScanResult(cleaned_text=text, detected_types=[], redacted=False)

    detected: list[str] = []
    cleaned = text

    for label, pattern in SECRET_PATTERNS:
        if pattern.search(cleaned):
            detected.append(label)
            if active_mode == "redact":
                cleaned = pattern.sub(f"[REDACTED:{label}]", cleaned)

    if detected and active_mode == "reject":
        joined = ", ".join(detected)
        raise ValueError(
            f"Secret/credential pattern detected ({joined}). Remove secrets before saving, "
            "or pass secret_handling='redact' to mask them automatically."
        )

    return SecretScanResult(
        cleaned_text=cleaned,
        detected_types=detected,
        redacted=bool(detected and active_mode == "redact"),
    )
