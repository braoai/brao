"""Validation issues with file positions, and their human-readable formatting."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from brao.redact import redact

LocPart = str | int
Loc = tuple[LocPart, ...]


class Severity(StrEnum):
    ERROR = "error"
    WARNING = "warning"  # fine for validation; must be resolved before live runs (or with --strict)
    INFO = "info"  # a check that could not run here (e.g. needs another config)


_SEVERITY_ORDER = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}


def format_loc(loc: Sequence[LocPart]) -> str:
    """("providers", 0, "model") -> "providers[0].model"."""
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out


def display_path(path: Path, cwd: Path | None = None) -> str:
    """Path relative to the working directory when it is below it, else absolute."""
    base = cwd or Path.cwd()
    try:
        rel = os.path.relpath(path, base)
    except ValueError:  # different drives on Windows
        return str(path)
    return str(path) if rel.startswith("..") else rel


@dataclass(frozen=True, slots=True)
class ConfigIssue:
    severity: Severity
    message: str
    code: str
    file: Path | None = None
    loc: str = ""
    line: int | None = None  # 1-based
    col: int | None = None  # 1-based

    def sort_key(self) -> tuple[int, str, int, int]:
        return (
            _SEVERITY_ORDER[self.severity],
            str(self.file or ""),
            self.line or 0,
            self.col or 0,
        )

    def format(self, cwd: Path | None = None) -> str:
        where = display_path(self.file, cwd) if self.file else "<config>"
        if self.line is not None:
            where += f":{self.line}"
            if self.col is not None:
                where += f":{self.col}"
        loc = f"{self.loc}: " if self.loc else ""
        return redact(f"{where}: {self.severity.value}: {loc}{self.message}")
