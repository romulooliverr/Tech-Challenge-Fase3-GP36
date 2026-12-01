"""Logging de auditoria em JSON Lines (rastreabilidade de cada interação)."""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from . import config

_LOGGER: Optional[logging.Logger] = None


def _get_logger() -> logging.Logger:
    global _LOGGER
    log_dir = config.LOG_DIR
    if _LOGGER is None or getattr(_LOGGER, "_dir", None) != str(log_dir):
        log_dir.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger(f"medassist.audit.{log_dir}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            handler = logging.FileHandler(log_dir / "audit.jsonl", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(message)s"))
            logger.addHandler(handler)
        logger._dir = str(log_dir)  # type: ignore[attr-defined]
        _LOGGER = logger
    return _LOGGER


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def audit(event: str, trace_id: str, **fields: Any) -> Dict[str, Any]:
    """Registra um evento. Nunca registre dados identificáveis (use IDs)."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "trace_id": trace_id,
        "event": event,
        **fields,
    }
    _get_logger().info(json.dumps(record, ensure_ascii=False, default=str))
    return record


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.ms = round((time.perf_counter() - self.t0) * 1000, 1)


def read_events(trace_id: Optional[str] = None, last: int = 50) -> List[Dict[str, Any]]:
    """Lê eventos do audit.jsonl (opcionalmente de um trace_id) — usado pela CLI e pela interface."""
    path = config.LOG_DIR / "audit.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if trace_id:
        rows = [r for r in rows if r.get("trace_id") == trace_id]
    return rows[-last:]
