"""Optional per-rollout timeline recording.

Disabled by default. When ``SWE_ROLLOUT_TIMELINE=1`` and an output directory is
configured, each call appends one JSON object to ``<session_id>.jsonl``.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any


_TRUE_VALUES = {"1", "true", "yes", "on"}
_lock = threading.Lock()
_root: Path | None = None


def configure(root: str | Path | None) -> None:
    global _root
    _root = Path(root) if root else None


def enabled() -> bool:
    return os.environ.get("SWE_ROLLOUT_TIMELINE", "").strip().lower() in _TRUE_VALUES


def record(session_id: str | None, event: str, **fields: Any) -> None:
    if not enabled() or _root is None or not session_id:
        return

    payload = {
        "ts": time.time(),
        "monotonic": time.monotonic(),
        "event": event,
        "session_id": session_id,
    }
    payload.update({key: value for key, value in fields.items() if value is not None})

    path = _root / f"{_safe_name(session_id)}.jsonl"
    line = json.dumps(payload, ensure_ascii=False, default=str) + "\n"
    with _lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line)


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9_.=-]+", "_", value.strip())
    return name[:180] or "session"
