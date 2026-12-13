"""Global upload budget and usage counters for the paid GPU path.

Every accepted upload is a paid Modal call. Per-client rate limits alone have
no ceiling when many clients (or one IPv6 client rotating addresses) upload,
so this keeps a global hourly and daily budget. Counts are persisted in a small
JSON file so a restart (deploy, crash) can't reset the budget, and each day's
totals are logged once when the day rolls over so the journal shows usage.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
import threading
from pathlib import Path

from src.pipeline.p2_graph.graph_io import atomic_write

USAGE_PATH = Path(__file__).resolve().parents[2] / "data" / "outputs" / "usage.json"
DAILY_UPLOAD_BUDGET = int(os.environ.get("TRACE_DAILY_UPLOAD_BUDGET", "200"))
HOURLY_UPLOAD_BUDGET = int(os.environ.get("TRACE_HOURLY_UPLOAD_BUDGET", "40"))
COUNTERS = (
    "uploads_accepted",
    "modal_calls",
    "modal_ok",
    "modal_failed",
    "rejected_budget",
    "rejected_queue",
    "rejected_disk",
)

log = logging.getLogger("trace.usage")
_lock = threading.Lock()


class BudgetExceededError(RuntimeError):
    """Raised when the global hourly or daily upload budget is spent."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _empty(day: str) -> dict:
    return {"day": day, "hours": {}, **{name: 0 for name in COUNTERS}}


def _load(day: str) -> dict:
    try:
        state = json.loads(USAGE_PATH.read_text())
    except (FileNotFoundError, ValueError):
        return _empty(day)
    if not isinstance(state, dict) or state.get("day") != day:
        if isinstance(state, dict) and state.get("day"):
            # One summary line per day, written when the day rolls over.
            log.info(
                "daily usage day=%s %s",
                state["day"],
                " ".join(f"{name}={int(state.get(name, 0))}" for name in COUNTERS),
            )
        return _empty(day)
    return state


def _save(state: dict) -> None:
    USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(USAGE_PATH, lambda tmp: tmp.write_text(json.dumps(state)))


def reserve_upload() -> None:
    """Spend one upload from the global budget, or raise BudgetExceededError."""
    now = _now()
    day, hour = now.strftime("%Y-%m-%d"), now.strftime("%H")
    with _lock:
        state = _load(day)
        hourly = int(state["hours"].get(hour, 0))
        if state["uploads_accepted"] >= DAILY_UPLOAD_BUDGET or hourly >= HOURLY_UPLOAD_BUDGET:
            state["rejected_budget"] += 1
            _save(state)
            raise BudgetExceededError("upload budget exhausted")
        state["uploads_accepted"] += 1
        state["hours"][hour] = hourly + 1
        _save(state)


def record(counter: str) -> None:
    """Add one to a named usage counter for today."""
    if counter not in COUNTERS:
        raise ValueError(f"unknown usage counter {counter!r}")
    with _lock:
        state = _load(_now().strftime("%Y-%m-%d"))
        state[counter] += 1
        _save(state)


def today() -> dict:
    """Today's counters and the configured budgets (non-sensitive)."""
    with _lock:
        state = _load(_now().strftime("%Y-%m-%d"))
    return {
        "day": state["day"],
        **{name: int(state[name]) for name in COUNTERS},
        "daily_budget": DAILY_UPLOAD_BUDGET,
        "hourly_budget": HOURLY_UPLOAD_BUDGET,
    }
