from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class Event:
    event: str
    issue_id: str = ""
    duration_ms: int = 0
    success: bool = False


@dataclass
class Store:
    path: str | Path

    def add(self, event: Event) -> None:
        target = Path(self.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {"timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "event": event.event, "issue_id": event.issue_id, "duration_ms": event.duration_ms, "success": event.success}
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
