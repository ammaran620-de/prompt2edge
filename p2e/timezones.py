"""Time zone for the dashboard clock and alert times. Stored times stay UTC (at_utc); only what an operator
reads is shown in the site's local time."""
from __future__ import annotations

import logging
import os
from datetime import timezone, tzinfo

log = logging.getLogger(__name__)


def resolve(name: str | None = None) -> str:
    """The configured zone name: the site config's `timezone`, else P2E_TZ, else UTC."""
    return (name or os.environ.get("P2E_TZ") or "UTC").strip() or "UTC"


def zone(name: str | None) -> tzinfo:
    if not name or name.upper() == "UTC":
        return timezone.utc
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:  # unknown name, or no tz database (pip install tzdata)
        log.warning("unknown time zone %r, showing UTC", name)
        return timezone.utc
