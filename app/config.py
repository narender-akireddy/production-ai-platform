"""Gateway configuration, all from environment variables.

Defaults are safe for local dev, so `uvicorn app.main:app` works with no
setup. In Kubernetes these come from the ConfigMap/Secret in k8s/.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from urllib.parse import urlparse


def _parse_keys(raw: str) -> frozenset[str]:
    return frozenset(k.strip() for k in raw.split(",") if k.strip())


def _parse_float(name: str, default: float, minimum: float) -> float:
    """Float env var with fallback. A typo'd ConfigMap value should start
    the gateway on the safe default, not crash it at import."""
    raw = os.environ.get(name, "")
    if not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    # "inf" parses and passes any >= minimum check, then poisons
    # whatever it feeds (an infinite timeout never fires, an infinite
    # breaker reset never half-opens). Non-finite means fallback.
    if not math.isfinite(value):
        return default
    return value if value >= minimum else default


def _parse_int(name: str, default: int, minimum: int) -> int:
    raw = os.environ.get(name, "")
    if not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value >= minimum else default


def _parse_weights(raw: str, default: dict[str, int]) -> dict[str, int]:
    """Parse 'v1=90,v2=10' into {'v1': 90, 'v2': 10}. Falls back on junk."""
    if not raw.strip():
        return dict(default)
    out: dict[str, int] = {}
    for part in raw.split(","):
        if "=" not in part:
            return dict(default)
        name, _, value = part.partition("=")
        name = name.strip()
        # An empty name creates a "" model version, and a duplicate
        # silently overwrites the earlier weight — both are config
        # typos, so fall back rather than guess which was meant.
        if not name or name in out:
            return dict(default)
        try:
            out[name] = int(value.strip())
        except ValueError:
            return dict(default)
    if not out or any(v < 0 for v in out.values()) or sum(out.values()) == 0:
        return dict(default)
    return out


def _parse_backend_url(name: str) -> str:
    """Backend base URL from the environment, empty = in-process mock.

    Unlike the numeric settings this raises on junk instead of falling
    back: silently swapping a real backend for the mock would serve
    fake answers while looking healthy. Credentials, query strings and
    fragments are rejected because /platform/status echoes the URL —
    a password in it would be published to anyone who can reach the
    gateway. The error names the variable, never the value.
    """
    raw = os.environ.get(name, "").strip().rstrip("/")
    if not raw:
        return ""
    parts = urlparse(raw)
    try:
        port = parts.port  # raises on an out-of-range port
    except ValueError:
        port = -1
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.query
        or parts.fragment
        or port == -1
        or any(c.isspace() for c in raw)
    ):
        raise ValueError(
            f"{name} must be an http(s) base URL with a host and no "
            "credentials, query string, or fragment"
        )
    return raw


@dataclass
class Settings:
    # Empty = auth disabled (local dev only; startup logs a warning).
    api_keys: frozenset[str] = field(
        default_factory=lambda: _parse_keys(os.environ.get("API_KEYS", ""))
    )
    rate_limit_capacity: float = field(
        default_factory=lambda: _parse_float("RATE_LIMIT_CAPACITY", 20.0, minimum=1.0)
    )
    rate_limit_refill_per_sec: float = field(
        default_factory=lambda: _parse_float("RATE_LIMIT_REFILL_PER_SEC", 5.0, minimum=0.0)
    )
    # Canary weights per model version, e.g. CANARY_WEIGHTS="v1=90,v2=10".
    canary_weights: dict[str, int] = field(
        default_factory=lambda: _parse_weights(
            os.environ.get("CANARY_WEIGHTS", ""), {"v1": 90, "v2": 10}
        )
    )
    # Optional real backends. Empty = in-process mock.
    classify_backend_url: str = field(
        default_factory=lambda: _parse_backend_url("CLASSIFY_BACKEND_URL")
    )
    chat_backend_url: str = field(
        default_factory=lambda: _parse_backend_url("CHAT_BACKEND_URL")
    )
    backend_timeout_seconds: float = field(
        default_factory=lambda: _parse_float("BACKEND_TIMEOUT_SECONDS", 5.0, minimum=0.1)
    )
    # Circuit breaker: open after N consecutive failures, retry after S sec.
    breaker_failure_threshold: int = field(
        default_factory=lambda: _parse_int("BREAKER_FAILURE_THRESHOLD", 3, minimum=1)
    )
    breaker_reset_seconds: float = field(
        default_factory=lambda: _parse_float("BREAKER_RESET_SECONDS", 30.0, minimum=0.0)
    )

    @property
    def auth_enabled(self) -> bool:
        return len(self.api_keys) > 0
