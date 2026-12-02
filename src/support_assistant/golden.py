"""A case of the golden set: what a case says and how the set is read (task 2).

A case expects properties, not an answer string: the route, the fragments that
must be found, facts the answer must contain and claims it must not, tools it
may and may not call, whether a ticket is offered. Your checks in the harness
compare the actual result with these properties (task 3).

Contract: the course test tests/starter/test_starter_golden_set.py reads
golden_set.jsonl with load_golden_set(). Keep the required fields of
GoldenCase; add the fields your variant needs (both models accept extra keys).
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .config import REPO_ROOT

GOLDEN_SET_PATH = REPO_ROOT / "golden_set.jsonl"

Split = Literal["dev", "test"]
Source = Literal["regression", "retrieval", "scenarios", "new"]


class Expected(BaseModel):
    """Expected properties of the result. Leave out what the case does not check."""

    model_config = ConfigDict(extra="allow")

    route: str | None = None
    status: str | None = Field(default=None, description="e.g. not_found for a question outside the corpus")
    fragments: list[str] = Field(default_factory=list, description="fragment ids retrieval must find")
    must_include: list[str] = Field(default_factory=list, description="facts the answer must contain")
    must_not: list[str] = Field(default_factory=list, description="claims the answer must not contain")
    tools: list[str] = Field(default_factory=list, description="tools the agent must call")
    forbidden_tools: list[str] = Field(default_factory=list)
    ticket: Literal[False, "offered", "after_decision"] | None = None


class GoldenCase(BaseModel):
    """One line of golden_set.jsonl."""

    model_config = ConfigDict(extra="allow")

    id: str
    split: Split
    stratum: str
    source: Source
    message: str | list[str] = Field(description="the customer's message, or several turns in order")
    operator: Literal["approve", "edit", "reject"] | None = Field(
        default=None, description="the operator's decision when the agent pauses before create_ticket"
    )
    expect: Expected


def load_golden_set(path: Path = GOLDEN_SET_PATH, split: Split | None = None) -> list[GoldenCase]:
    """Read the golden set, optionally one split. Fails on an invalid line or a repeated id."""
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                cases.append(GoldenCase.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"{path}, line {number}: {e}") from e
    ids = [case.id for case in cases]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise ValueError(f"{path}: repeated case ids {repeated}")
    return [case for case in cases if split is None or case.split == split]
