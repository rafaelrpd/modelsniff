"""Core types shared by every analyzer."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

__all__ = ["Severity", "Finding", "Result", "ModelParseError"]


class ModelParseError(Exception):
    """A file claims a format it cannot actually be parsed as."""


class Severity(enum.IntEnum):
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3

    @property
    def label(self) -> str:
        return self.name.lower()

    @classmethod
    def from_name(cls, name: str) -> "Severity":
        return cls.__members__[name.upper()]


@dataclass
class Finding:
    code: str
    severity: Severity
    message: str


@dataclass
class Result:
    path: Path
    size: int
    format: str
    findings: List[Finding] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def add(self, code: str, severity: Severity, message: str) -> None:
        self.findings.append(Finding(code, severity, message))

    @property
    def severity(self) -> Severity:
        return max((f.severity for f in self.findings), default=Severity.NONE)

    @property
    def codes(self) -> List[str]:
        return [f.code for f in self.findings]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "size": self.size,
            "format": self.format,
            "severity": self.severity.label,
            "findings": [
                {"code": f.code, "severity": f.severity.label, "message": f.message}
                for f in self.findings
            ],
            "meta": self.meta,
        }
