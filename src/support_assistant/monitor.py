"""The monitor: `uv run monitor --date YYYY-MM-DD` (task 8). The module is yours to write.

What it must do — read logs/events.jsonl for one day, compute the indicators of
the four groups from the lecture, compare them with the thresholds in the
"Моніторинг" section of your SPEC.md and print the runbook action for every
threshold crossed — is in the assignment. Here is only the command line.
"""

import argparse
import sys
from datetime import date

from .config import REPO_ROOT, load_settings

EVENTS_PATH = REPO_ROOT / "logs" / "events.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Показники доби з журналу подій")
    parser.add_argument("--date", type=date.fromisoformat, default=date.today(), help="доба, YYYY-MM-DD")
    args = parser.parse_args()

    load_settings()
    print(f"{EVENTS_PATH.relative_to(REPO_ROOT)}, {args.date.isoformat()}")
    sys.exit("monitor is not implemented yet: the monitor is task 8 of the practical")
