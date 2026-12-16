"""Append sealed JSONL records under an exclusive lock.

Each record carries a sequence number and the previous record's digest.
An optional key makes repeated appends idempotent.
"""
from __future__ import annotations

from pathlib import Path

from .records import append_line, file_lock, read_lines, require, seal, sealed

GENESIS = "0" * 64


def _lock(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


def read_chain(path) -> list:
    """All lines of a chained log, verified (seal, sequence and link). Missing log: []."""
    rows = read_lines(path)
    previous = GENESIS
    for seq, row in enumerate(rows):
        sealed(row)
        require(row.get("seq") == seq and row.get("prev") == previous,
                f"Chained log {path} is broken at line {seq + 1}")
        previous = row["sha256"]
    return rows


def append_chained(path, record: dict, *, key=None) -> dict:
    """Append one record to the chain and return the sealed line."""
    path = Path(path)
    require(isinstance(record, dict) and not {"seq", "prev", "sha256"} & set(record),
            "A chained record must not set seq, prev or sha256 itself")
    with file_lock(_lock(path)):
        rows = read_chain(path)
        if key is not None:
            existing = next((r for r in rows if r.get(key) == record.get(key)), None)
            if existing is not None:
                return existing
        line = seal({**record, "seq": len(rows), "prev": rows[-1]["sha256"] if rows else GENESIS})
        append_line(path, line)
    return line
