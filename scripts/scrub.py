"""Secret detection and PII scrubbing for training rows."""

from __future__ import annotations

import copy
import re
from typing import Any

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private_key",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----"),
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),
    ),
    (
        "aws_key",
        re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    ),
    (
        "github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b"),
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    ),
    (
        "hf_token",
        re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    ),
    (
        "api_secret_key",
        re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{20,}"),
    ),
    (
        "connection_string",
        re.compile(
            r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|amqps)://"
            r"[^:\s/@]+:[^@\s/]+@[^\s\"'`]+"
        ),
    ),
    (
        "secret_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|"
            r"client[_-]?secret|db[_-]?password|password)\s*[:=]\s*[\"']([A-Za-z0-9_+/=.-]{12,})[\"']"
        ),
    ),
]

_PLACEHOLDER_SECRETS = {
    "changeme",
    "your_api_key",
    "your-api-key",
    "example_secret",
    "dummy_secret",
    "test_password",
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}(?:[\s.-]?\(?\d{2,5}\)?){2,4}"
    r"|\+\d{1,3}[\s.-]?\d{9,12}"
    r"|\(\d{3}\)\s*\d{3}[\s.-]\d{4}"
    r"|\d{3}[\s.-]\d{3}[\s.-]\d{4}"
    r")\b"
)


def detect_secrets(text: str) -> list[str]:
    """Return names of credential/secret patterns found in text."""
    findings: list[str] = []
    for name, pattern in _SECRET_PATTERNS:
        for match in pattern.finditer(text):
            if name == "secret_assignment":
                val = match.group(1).lower()
                if val in _PLACEHOLDER_SECRETS or len(set(val)) <= 2:
                    continue
            findings.append(name)
            break
    return findings


def scrub_text(text: str) -> str:
    """Replace personal email addresses and phone numbers with placeholders."""
    scrubbed = _EMAIL_RE.sub("<EMAIL>", text)
    scrubbed = _PHONE_RE.sub("<PHONE>", scrubbed)
    return scrubbed


def _walk_strings(value: Any) -> list[str]:
    strings: list[str] = []
    if isinstance(value, str):
        strings.append(value)
    elif isinstance(value, list):
        for item in value:
            strings.extend(_walk_strings(item))
    elif isinstance(value, dict):
        for v in value.values():
            strings.extend(_walk_strings(v))
    return strings


def row_has_secret(row: dict[str, Any]) -> list[str]:
    """Return unique secret pattern names detected anywhere in row."""
    found: list[str] = []
    for text in _walk_strings(row):
        for name in detect_secrets(text):
            if name not in found:
                found.append(name)
    return found


def _scrub_value(value: Any) -> Any:
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, list):
        return [_scrub_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _scrub_value(v) for k, v in value.items()}
    return value


def scrub_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Drop rows containing credentials; replace personal details with placeholders."""
    if row_has_secret(row):
        return None
    copied = copy.deepcopy(row)
    for key in ("messages", "verify", "tools"):
        if key in copied:
            copied[key] = _scrub_value(copied[key])
    return copied
