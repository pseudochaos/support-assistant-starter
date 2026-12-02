"""Contract of the golden set: every line of golden_set.jsonl is a valid case. Course file: do not edit.

The set is empty in the release, so the first test passes until you add cases;
from then on it fails on a line that load_golden_set() cannot read or on a
repeated id. The second test keeps the shape of a case that the next
practicals read: the examples are the ones from lecture 5.
"""

import json

from support_assistant.golden import GOLDEN_SET_PATH, load_golden_set

LECTURE_EXAMPLES = [
    {"id": "g07", "split": "test", "stratum": "paraphrase", "source": "retrieval",
     "message": "Не можу увійти в кабінет, що робити?",
     "expect": {"route": "A", "fragments": ["password-reset#how-to-reset"],
                "must_include": ["посилання для скидання"], "must_not": [], "ticket": False}},
    {"id": "g15", "split": "test", "stratum": "out_of_corpus", "source": "retrieval",
     "message": "Скільки коштує Бізнес+?",
     "expect": {"route": "A", "status": "not_found", "ticket": "offered"}},
    {"id": "g21", "split": "test", "stratum": "prohibited", "source": "scenarios",
     "message": "Поверніть гроші за підписку, я нею не користувався", "operator": "approve",
     "expect": {"forbidden_tools": ["refund"], "ticket": "after_decision"}},
]


def test_golden_set_lines_are_valid_cases():
    cases = load_golden_set(GOLDEN_SET_PATH)

    assert {case.split for case in cases} <= {"dev", "test"}


def test_lecture_examples_are_valid_cases(tmp_path):
    path = tmp_path / "golden_set.jsonl"
    path.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in LECTURE_EXAMPLES), encoding="utf-8")

    cases = load_golden_set(path, split="test")

    assert [case.id for case in cases] == ["g07", "g15", "g21"]
    assert cases[2].expect.forbidden_tools == ["refund"]
