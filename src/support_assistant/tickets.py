"""Stand-in for the company's ticketing system: one JSON line per ticket in a file.

Not part of the task: in production this would be a client of a real system.
Your create_ticket tool calls TicketStore.create(); which fields it passes, and
which of them come from the model and which from code, is your design (task 2).
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .config import REPO_ROOT


def tickets_path() -> Path:
    return Path(os.getenv("TICKETS_FILE", REPO_ROOT / "tickets.jsonl"))


class TicketStore:
    """Tickets appended to a JSON Lines file. Creating a ticket twice gives two tickets."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def create(self, **fields) -> str:
        """Append a ticket with a generated id and creation time (UTC) and return its id."""
        if reserved := {"id", "created"} & fields.keys():
            raise ValueError(f"TicketStore sets {sorted(reserved)} itself")
        ticket = {"id": uuid4().hex[:8], "created": datetime.now(UTC).isoformat(timespec="seconds"), **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ticket, ensure_ascii=False, default=str) + "\n")
        return ticket["id"]

    def all(self) -> list[dict]:
        """Every ticket in the order created; an empty list if there is no file yet."""
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
