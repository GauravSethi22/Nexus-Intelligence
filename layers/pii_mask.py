"""Mask email addresses and phone numbers in values that leave the database."""

import re
from typing import Any, Dict, List, Optional

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<!\d)(\+?\d[\d\s().-]{8,}\d)(?!\d)")
_SENSITIVE_COLUMN = ("email", "e-mail", "phone", "mobile", "tel")


def _mask_email(match: re.Match) -> str:
    local, _, domain = match.group(0).partition("@")
    head = local[:1] or "*"
    return f"{head}***@{domain}"


def _mask_phone_text(raw: str) -> str:
    if re.search(r"\d{4}-\d{2}-\d{2}", raw):
        return raw
    digits = re.sub(r"\D", "", raw)
    if not 10 <= len(digits) <= 15:
        return raw
    return digits[:2] + ("*" * (len(digits) - 4)) + digits[-2:]


def mask_text(value: Any) -> str:
    """Replace email addresses and phone numbers inside a displayed value."""
    text = "" if value is None else str(value)
    masked = _EMAIL.sub(_mask_email, text)
    return _PHONE.sub(lambda match: _mask_phone_text(match.group(0)), masked)


def _column_is_sensitive(column: str) -> bool:
    name = (column or "").lower().replace("_", "").replace(" ", "")
    return any(token.replace("-", "") in name for token in _SENSITIVE_COLUMN)


def mask_cell(value: Any, column: str = "") -> Any:
    """Mask one cell. Leave numbers, dates, and ordinary text unchanged."""
    if value is None or isinstance(value, bool):
        return value
    if not _column_is_sensitive(column) and not isinstance(value, str):
        return value
    masked = mask_text(value)
    original = str(value)
    return value if masked == original else masked


def mask_rows(rows: Optional[List[Dict[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    """Return a copy of result rows with email and phone cells masked."""
    if not rows:
        return rows
    masked_rows = []
    for row in rows:
        if not isinstance(row, dict):
            masked_rows.append(row)
            continue
        masked_rows.append({key: mask_cell(value, str(key)) for key, value in row.items()})
    return masked_rows
