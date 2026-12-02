"""The evaluation harness: `uv run evaluate --split dev|test` (task 3). The module is yours to write.

What the harness must do — checks in code before the judge, metrics per stratum
with Wilson intervals, "not evaluated" for a verdict that failed, the rate
limit, repeats of borderline cases, the versions line at the top of the run
file — is in the assignment. Here is only the command line.
"""

import argparse
import sys

from .config import load_settings
from .golden import GOLDEN_SET_PATH, load_golden_set


def main() -> None:
    parser = argparse.ArgumentParser(description="Прогін асистента на еталонному наборі")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="частина набору")
    args = parser.parse_args()

    load_settings()
    cases = load_golden_set(GOLDEN_SET_PATH, args.split)
    print(f"{GOLDEN_SET_PATH.name}, {args.split}: {len(cases)} випадків")
    sys.exit("evaluate is not implemented yet: the harness is task 3 of the practical")
