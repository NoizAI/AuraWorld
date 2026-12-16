"""Credentials: read secrets from the environment or a key file, never from records.

A provider configuration names a credential with `key_env` (variable name) and
optionally `key_file` (a `KEY=value` file, by default under `.secrets/`). Only the
reference is stored in run records; the value is read at send time and redacted
from any captured error text.
"""
from __future__ import annotations

import os
from pathlib import Path

from .paths import secrets_root
from .records import require


def _from_file(path: Path, name: str):
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            return value.strip().strip("\"'")
    return None


def read_secret(key_env: str, key_file=None) -> str:
    require(isinstance(key_env, str) and key_env, "Credential needs key_env")
    value = os.environ.get(key_env, "").strip()
    if not value and key_file:
        path = Path(key_file)
        if not path.is_absolute():
            path = secrets_root() / path
        require(path.is_file(), f"Credential file does not exist: {path}")
        require(path.stat().st_mode & 0o077 == 0, f"Credential file must be private (chmod 600): {path}")
        value = _from_file(path, key_env) or ""
    require(value, f"Credential {key_env} is not configured")
    return value


def reference(config: dict) -> dict:
    """The non-secret description of where a credential comes from (for receipts)."""
    return {"key_env": config.get("key_env"), "key_file": str(config.get("key_file")) if config.get("key_file") else None,
            "source": "environment" if os.environ.get(config.get("key_env") or "", "").strip() else "file"}


def redact(text: str, *secrets: str) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return text
