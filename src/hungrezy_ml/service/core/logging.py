"""Structured (JSON) logging.

One access line per request: request id, method, route TEMPLATE (never the raw path, which
carries restaurant ids), status, latency and model version. Never logged: request or
response bodies, query strings, user ids, tokens, headers. User ids are personal data and
the profile carries a user's visit history, so they stay out of logs entirely.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

# Attributes every LogRecord has; anything else was passed with `extra=` and is logged.
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}
SENSITIVE_KEYS = frozenset(
    {
        "authorization",
        "token",
        "service_token",
        "password",
        "user_id",
        "profile",
        "interactions",
        "body",
    }
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k, v in vars(record).items():
            if k in _STANDARD or k.startswith("_"):
                continue
            out[k] = "[redacted]" if k.lower() in SENSITIVE_KEYS else v
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def configure(level: str = "INFO", json_lines: bool = True) -> None:
    root = logging.getLogger("hungrezy")
    root.setLevel(level)
    for h in list(root.handlers):
        if getattr(h, "_hungrezy", False):
            root.removeHandler(h)
    h = logging.StreamHandler(sys.stdout)
    h._hungrezy = True  # type: ignore[attr-defined]
    h.setFormatter(
        JsonFormatter()
        if json_lines
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root.addHandler(h)
    root.propagate = False
