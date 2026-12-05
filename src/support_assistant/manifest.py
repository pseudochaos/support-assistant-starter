"""The release manifest: everything the assistant's behaviour depends on, except secrets (task 1).

A release is a file releases/<name>.toml under version control; RELEASE in .env
names the current one. Rolling back means pointing RELEASE at the previous file
and restarting, with no change to code.

Contract: the course test tests/starter/test_starter_releases.py reads every
file in releases/ with load_manifest(), and the gate, the application and the
harness all read the release through it. Keep the required fields and the
loader; add the fields your release needs (the model accepts extra keys).

How the application takes its settings from the manifest instead of .env is
yours to build in config.py: see docs/operations.md.
"""

import os
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .config import REPO_ROOT

RELEASES_DIR = REPO_ROOT / "releases"


class Manifest(BaseModel):
    """One release: the contents of releases/<name>.toml.

    Required are the fields without which a release does not say what it runs.
    Optional are the fields a release may lack at first: your release after the
    evaluation practical has no fallback model yet, and gate_report is filled
    in only after the gate has run.
    """

    model_config = ConfigDict(extra="allow", frozen=True)

    release: str = Field(description="the release name; equals the file name without .toml")
    model: str = Field(description='the assistant\'s model, "<provider>:<pinned model id>"')
    prompt_version: str = Field(description="version of the system instructions: prompts/<version>.md")
    tools_version: str = Field(description="version of the tool descriptions")
    kb_index: str = Field(description="the index this release searches; keep it while a rollback to it is possible")
    embedding_model: str
    golden_set: str = Field(description="version of the golden set the gate runs")

    fallback_model: str | None = Field(
        default=None, description="best from another provider; passes the same gate, at least on critical strata"
    )
    retrieval_k: int | None = None
    agent_max_model_calls: int | None = None
    guardrails_version: str | None = None
    gate_report: str | None = Field(default=None, description="path to the gate's report; written by the gate")


def load_manifest(path: Path) -> Manifest:
    """Read and check one manifest. Fails on invalid TOML, a missing required field or a name mismatch."""
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        manifest = Manifest.model_validate(data)
    except (tomllib.TOMLDecodeError, ValidationError) as e:
        raise ValueError(f"{path}: {e}") from e
    if manifest.release != path.stem:
        raise ValueError(f"{path}: release = {manifest.release!r}, but the file is {path.name}")
    return manifest


def current_release(releases_dir: Path = RELEASES_DIR) -> Manifest | None:
    """The release named by RELEASE, or None when RELEASE is not set (settings then come from .env)."""
    name = os.getenv("RELEASE")
    if not name:
        return None
    return load_manifest(Path(releases_dir) / f"{name}.toml")
