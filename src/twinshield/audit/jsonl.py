from __future__ import annotations

import hashlib
import json
from pathlib import Path

from twinshield.core.interfaces import AuditLogger
from twinshield.core.types import AuditEvent

START = "0" * 64


def link(prev: str, event: dict) -> str:
    text = json.dumps(event, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((prev + text).encode()).hexdigest()


def replay(path: Path) -> str | None:
    """Return the last hash, or None if the chain is broken."""
    head = START
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["prev"] != head or row["hash"] != link(head, row["event"]):
                return None
            head = row["hash"]
    except (ValueError, KeyError, TypeError, OSError):
        return None
    return head


class JsonlAudit(AuditLogger):
    """Each line stores the hash of the line before it, so an edit breaks the chain."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.head = START
        if path.exists():
            head = replay(path)
            if head is None:
                raise ValueError(f"audit log is damaged: {path}")
            self.head = head

    def log(self, event: AuditEvent) -> None:
        data = event.model_dump(mode="json")
        head = link(self.head, data)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"event": data, "prev": self.head, "hash": head}) + "\n")
        self.head = head

    def verify(self) -> bool:
        return replay(self.path) == self.head


def verify_run(run_dir: Path) -> bool:
    """Compare the log with the last hash saved in results.json, which also catches a cut log."""
    results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    return replay(run_dir / "audit.jsonl") == results["audit_head"]
