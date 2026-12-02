"""Pack a pipeline into a URL fragment, and unpack it again safely.

A recipe is worth sharing, so it travels in the query string:
``?chain=eJyrVspLzE1VslJQ...``. The payload is compact JSON, deflated, then
base64url-encoded without padding.

Everything arriving through a URL is untrusted. ``decode`` therefore rebuilds
the chain against the registry rather than trusting it: unknown operations
are dropped, unknown parameter keys are dropped, and every value is coerced
to its declared type and clamped to its declared range. A hostile link can
produce a boring pipeline, never an unexpected call.
"""
from __future__ import annotations

import base64
import json
import zlib

from .registry import OPS, Op

MAX_TOKEN = 4000          # refuse absurd URLs before spending work on them
MAX_STAGES = 40
MAX_INFLATED = 64_000


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(token: str) -> bytes:
    return base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))


def encode(steps: list[tuple[Op, dict]]) -> str:
    """Compress ``[(op, params), ...]`` into a URL-safe token."""
    payload = [[op.name, {p.key: params.get(p.key, p.default) for p in op.params}]
               for op, params in steps[:MAX_STAGES]]
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return _b64encode(zlib.compress(raw, 9))


def coerce(param, value):
    """Force one incoming value into the shape the parameter declares."""
    if param.kind == "bool":
        return bool(value)
    if param.kind == "select":
        return value if value in param.options else param.default
    try:
        number = int(value) if param.kind == "int" else float(value)
    except (TypeError, ValueError):
        return param.default
    if number != number or number in (float("inf"), float("-inf")):
        return param.default
    return max(param.min, min(param.max, number))


def sanitize(payload) -> list[tuple[str, dict]]:
    """Rebuild a pipeline from untrusted data against the registry.

    Accepts ``[[name, params], ...]`` (the share-token form) or
    ``[{"op": name, "params": {...}}, ...]`` (the web API form). Unknown
    operations and keys are dropped; every value is coerced and clamped.
    """
    if not isinstance(payload, list):
        return []
    chain: list[tuple[str, dict]] = []
    for entry in payload[:MAX_STAGES]:
        if isinstance(entry, dict):
            name, incoming = entry.get("op"), entry.get("params", {})
        elif isinstance(entry, list) and len(entry) == 2:
            name, incoming = entry
        else:
            continue
        op = OPS.get(name) if isinstance(name, str) else None
        if op is None or not isinstance(incoming, dict):
            continue
        chain.append((op.name, {p.key: coerce(p, incoming[p.key])
                                for p in op.params if p.key in incoming}))
    return chain


def decode(token: str) -> list[tuple[str, dict]]:
    """Rebuild ``[(op_name, params), ...]`` from a token, or return []."""
    if not token or len(token) > MAX_TOKEN:
        return []
    try:
        raw = zlib.decompressobj().decompress(_b64decode(token), MAX_INFLATED)
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, zlib.error, UnicodeDecodeError):
        return []
    return sanitize(payload)
