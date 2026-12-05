"""The release gate: `uv run release check releases/<name>.toml` (task 2). The module is yours to write.

What the gate must do — run your evaluation harness on the test split and
red_team.jsonl for this manifest, answer passed / not passed by the decision
rule in your SPEC.md, write the report path into gate_report — is in the
assignment. Here is only the command line, and the manifest is already checked.
"""

import argparse
import sys
from pathlib import Path

from .config import load_settings
from .manifest import load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Ворота релізу")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="прогнати ворота для маніфесту")
    check.add_argument("manifest", type=Path, help="releases/<назва>.toml")
    args = parser.parse_args()

    load_settings()
    try:
        manifest = load_manifest(args.manifest)
    except (OSError, ValueError) as e:
        sys.exit(str(e))
    print(f"{args.manifest}: реліз {manifest.release}, модель {manifest.model}")
    sys.exit("release check is not implemented yet: the gate is task 2 of the practical")
