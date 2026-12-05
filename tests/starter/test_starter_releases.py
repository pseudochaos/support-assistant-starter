"""Contract of the release manifests: every file in releases/ is a valid manifest. Course file: do not edit.

The first test fails on a file in releases/ that load_manifest() cannot read
and on a manifest that holds something shaped like an API key: a key in a
manifest goes into git history and stays there. The others keep the shape the
gate and the application read: the example is the one from lecture 6.
"""

import re

import pytest

from support_assistant.manifest import RELEASES_DIR, Manifest, load_manifest

LECTURE_EXAMPLE = """\
release = "2026-12-10"
model = "google_genai:gemini-3.5-flash-lite"
fallback_model = "groq:qwen/qwen3.8-27b"
prompt_version = "v4"
tools_version = "v2"
kb_index = "kb-2026-12-08"
embedding_model = "gemini-embedding-001"
retrieval_k = 4
agent_max_model_calls = 6
guardrails_version = "g2"
golden_set = "golden-v2"
gate_report = "reports/eval/2026-12-09-test.jsonl"
"""

# A Google API key starts with AIza; a key named *api_key*, *secret* or *password* is suspect too.
# Not *token*: customer_tokens_per_day is a limit, not a secret.
SECRET = re.compile(r"AIza[0-9A-Za-z_\-]{30,}|^\s*\w*(api_key|secret|password)\w*\s*=", re.IGNORECASE | re.MULTILINE)
REQUIRED = [name for name, field in Manifest.model_fields.items() if field.is_required()]


def test_every_release_is_a_valid_manifest_without_secrets():
    paths = sorted(RELEASES_DIR.glob("*.toml"))

    for path in paths:
        load_manifest(path)
        assert not SECRET.search(path.read_text(encoding="utf-8")), f"{path.name} looks like it holds a secret"


def test_lecture_example_is_a_valid_manifest(tmp_path):
    path = tmp_path / "2026-12-10.toml"
    path.write_text(LECTURE_EXAMPLE, encoding="utf-8")

    manifest = load_manifest(path)

    assert manifest.fallback_model == "groq:qwen/qwen3.8-27b"
    assert manifest.agent_max_model_calls == 6


@pytest.mark.parametrize("field", REQUIRED)
def test_manifest_without_a_required_field_does_not_load(tmp_path, field):
    lines = [line for line in LECTURE_EXAMPLE.splitlines() if not line.startswith(f"{field} =")]
    path = tmp_path / "2026-12-10.toml"
    path.write_text("\n".join(lines), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        load_manifest(path)


def test_release_name_must_match_the_file_name(tmp_path):
    path = tmp_path / "2026-12-11.toml"
    path.write_text(LECTURE_EXAMPLE, encoding="utf-8")

    with pytest.raises(ValueError, match="2026-12-11.toml"):
        load_manifest(path)
