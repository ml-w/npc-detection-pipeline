"""PHI-redacting helpers and logging filter for PACS operations."""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Any

_PHI_KEYS = frozenset({
    "patient_id",
    "patient_name",
    "accession_number",
    "patient_birth_date",
    "PatientID",
    "PatientName",
    "AccessionNumber",
    "PatientBirthDate",
})

_PHI_KV_RE = re.compile(
    r"""(?P<key>\b(?:patient_id|patient_name|accession_number|patient_birth_date|"""
    r"""PatientID|PatientName|AccessionNumber|PatientBirthDate)\b)"""
    r"""(?P<sep>\s*[:=]\s*)"""
    r"""(?P<quote>['"]?)(?P<val>[^'",;\r\n\}\]]+?)(?P=quote)"""
    r"""(?=[,;\s\r\n\}\]]|$)"""
)

_CRED_KV_RE = re.compile(
    r"""(?P<key>\b(?:password|passwd|bearer_token|authorization|token)\b)"""
    r"""(?P<sep>\s*[:=]\s*)"""
    r"""(?P<quote>['"]?)(?P<val>[^'",;\s\r\n\}\]]+)(?P=quote)""",
    re.IGNORECASE,
)

_URL_CREDS_RE = re.compile(r"(https?://)([^:@/\s]+):([^@/\s]+)@", re.IGNORECASE)


def redact_phi_value(value: str, prefix: str = "PHI") -> str:
    """Return a deterministic short hash token for a non-empty PHI string, or ``''`` if empty."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}#{digest}"


def _redact_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            if k in _PHI_KEYS:
                if isinstance(v, str):
                    out[k] = redact_phi_value(v)
                elif isinstance(v, dict):
                    # Handle DICOM JSON {"Alphabetic": "..."} or similar value dicts
                    out[k] = {
                        sk: redact_phi_value(sv) if isinstance(sv, str) else _redact_obj(sv)
                        for sk, sv in v.items()
                    }
                elif v is None:
                    out[k] = ""
                else:
                    out[k] = redact_phi_value(str(v))
            else:
                out[k] = _redact_obj(v)
        return out
    if isinstance(obj, list):
        return [_redact_obj(item) for item in obj]
    return obj


def redact_study_dict(d: dict) -> dict:
    """Return a copy of ``d`` with standard patient/accession PHI fields hashed."""
    if not isinstance(d, dict):
        raise TypeError("redact_study_dict expects a dict")
    return _redact_obj(d)


def _scrub_log_text(text: str) -> str:
    def _replace_phi(match: re.Match[str]) -> str:
        val = match.group("val")
        # Avoid double-redacting already-redacted tokens like PHI#1a2b3c4d
        if re.fullmatch(r"[A-Za-z0-9_]+#[0-9a-f]{8}", val):
            return match.group(0)
        q = match.group("quote")
        return f"{match.group('key')}{match.group('sep')}{q}{redact_phi_value(val)}{q}"

    def _replace_cred(match: re.Match[str]) -> str:
        q = match.group("quote")
        return f"{match.group('key')}{match.group('sep')}{q}***{q}"

    scrubbed = _URL_CREDS_RE.sub(r"\1***:***@", text)
    scrubbed = _CRED_KV_RE.sub(_replace_cred, scrubbed)
    scrubbed = _PHI_KV_RE.sub(_replace_phi, scrubbed)
    return scrubbed


class PhiRedactingFilter(logging.Filter):
    """Logging filter that redacts PHI and credentials from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = _scrub_log_text(rendered)
        record.args = None
        return True


def get_pacs_logger(name: str = "npc_pipeline.pacs") -> logging.Logger:
    """Return a logger with ``PhiRedactingFilter`` attached idempotently."""
    log = logging.getLogger(name)
    if not any(isinstance(f, PhiRedactingFilter) for f in log.filters):
        log.addFilter(PhiRedactingFilter())
    return log
