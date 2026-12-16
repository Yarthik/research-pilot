"""The demo's daily question budget, shared by every browser session (DEMO_DAILY_QUESTIONS).

The page keeps one DailyBudget per UTC date in st.cache_resource, so all sessions of the server
process share it and a page reload doesn't reset it; a server restart does (fine for a demo). A
question takes one unit before it is sent and gives it back if it isn't answered, the same way the
per-session limit (DEMO_MAX_QUESTIONS) counts.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime


def utc_today() -> str:
    """Today's date in UTC, e.g. "2026-12-16": the key of the day's budget (tests replace this)."""
    return datetime.now(UTC).date().isoformat()


class DailyBudget:
    """Questions used on one UTC day, across sessions. Thread-safe: Streamlit runs each session in its own thread."""

    def __init__(self) -> None:
        self.used = 0
        self._lock = threading.Lock()

    def left(self, limit: int | None) -> int | None:
        """Questions left today; None without a limit."""
        if limit is None:
            return None
        with self._lock:
            return max(limit - self.used, 0)

    def take(self, limit: int | None) -> bool:
        """Use one question if any is left (check and count in one step, so two sessions can't both take the last)."""
        if limit is None:
            return True
        with self._lock:
            if self.used >= limit:
                return False
            self.used += 1
            return True

    def refund(self) -> None:
        """Give back a question that wasn't answered (rate limit, failure, held back, a clarifying list)."""
        with self._lock:
            self.used = max(self.used - 1, 0)
