#!/usr/bin/env python3
"""Fail fast when the release contains secrets, local absolute paths, or oversized files."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".cff", ".ps1", ".sh"}
FORBIDDEN = [
    re.compile(r"C:[/\\]!paper", re.IGNORECASE),
    re.compile(r"D:[/\\]ali", re.IGNORECASE),
    re.compile(r"(?i)(password|passwd|api[_-]?key|secret|token)\s*[:=]\s*['\"][^'\"]+"),
]


def main() -> int:
    failures: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        size = path.stat().st_size
        if size > 50 * 1024 * 1024:
            failures.append(f"file exceeds 50 MiB: {path.relative_to(ROOT)} ({size} bytes)")
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern in FORBIDDEN:
            if pattern.search(text):
                failures.append(f"forbidden pattern {pattern.pattern!r}: {path.relative_to(ROOT)}")
    if failures:
        print("Release verification failed:")
        print("\n".join(f"- {failure}" for failure in failures))
        return 1
    print("Release verification passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
