"""Durable records: canonical JSON, content bindings, atomic writes, locks and seals.

Everything above this module stores state as files under a run or round root.
Writes are atomic (temp file + fsync + rename + directory fsync), so a reader
sees either the complete old or the complete new version.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile


class HarnessError(ValueError):
    """A violated contract. Callers must not catch this to continue silently."""


def require(condition, message):
    if not condition:
        raise HarnessError(message)


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def sha256_file(path) -> str:
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            sha.update(block)
    return sha.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_json(text: str):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    def nonfinite(value):
        raise HarnessError(f"Nonfinite JSON value: {value}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)


def read(path):
    return parse_json(Path(path).read_text())


def _atomic_bytes(path: Path, raw: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write(path, value):
    """Atomically replace one canonical JSON file."""
    _atomic_bytes(Path(path), canonical(value) + b"\n")


def write_text(path, text: str):
    _atomic_bytes(Path(path), text.encode())


def write_new(path, value):
    """Create a JSON file that must not already exist (send intents, receipts)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def append_line(path, value):
    """Append one canonical JSON line to an append-only log (history), fsynced."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, canonical(value) + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)


def read_lines(path) -> list:
    path = Path(path)
    return [parse_json(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


def identifier(value):
    require(isinstance(value, str) and _IDENTIFIER.fullmatch(value) and ".." not in value,
            f"Unsafe identifier: {value!r}")
    return value


def artifact(path, root=None) -> dict:
    """Bind a file by path, SHA-256 and size. With root, the path is stored relative."""
    path = Path(path).resolve(strict=True)
    require(path.is_file(), f"Artifact must be a file: {path}")
    binding = {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    if root is not None:
        root = Path(root).resolve()
        require(path.is_relative_to(root), f"Artifact escapes its root: {path}")
        binding["path"] = str(path.relative_to(root))
    return binding


def resolve(binding, root=None) -> Path:
    require(isinstance(binding, dict) and {"path", "sha256"} <= binding.keys(),
            "Missing artifact binding")
    path = Path(binding["path"])
    if root is not None:
        require(not path.is_absolute(), "Root-relative artifacts must use relative paths")
        root = Path(root).resolve()
        path = (root / path).resolve()
        require(path.is_relative_to(root), "Artifact escapes its root")
    return path


def verify(binding, root=None) -> Path:
    """Return the path after checking the bytes still match the binding."""
    path = resolve(binding, root)
    require(path.is_file(), f"Bound artifact is missing: {path}")
    require(sha256_file(path) == binding["sha256"]
            and path.stat().st_size == binding.get("size_bytes", path.stat().st_size),
            f"Artifact changed: {path}")
    return path


def verified_read(binding, root=None):
    """Read, hash and parse the same JSON bytes once."""
    path = resolve(binding, root)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == binding["sha256"]
            and len(raw) == binding.get("size_bytes", len(raw)), f"Artifact changed: {path}")
    with io.TextIOWrapper(io.BytesIO(raw)) as stream:
        return parse_json(stream.read())


def seal(value: dict) -> dict:
    body = {k: v for k, v in value.items() if k != "sha256"}
    return {**body, "sha256": digest(body)}


def sealed(value: dict) -> dict:
    require(isinstance(value, dict) and seal(value) == value, "Record seal changed")
    return value


@contextmanager
def file_lock(path, *, blocking=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        try:
            yield stream
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def read_lock(path):
    """Shared lock for readers that must not observe a concurrent transaction."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        try:
            yield stream
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
