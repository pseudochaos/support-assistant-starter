"""Examples of tests on the real model: comparing free text with == and with a judge. This file is yours.

Both tests send the same question to the real model. The first compares the
answer with the expected string, character by character, and fails now and
then: the model words the same instructions a little differently from run to
run. It is marked xfail, so its failures are counted but do not fail the run.
The second asks a judge whether the answer gives the customer the same
instructions as the expected one, and is stable. The third checks the judge
itself: a judge that always says true would pass the second test too.
The judge is create_llm_as_judge from openevals with our own instructions.

They are marked `live`: a plain `uv run pytest` leaves them out, because they
need GOOGLE_API_KEY, the network and quota. Run them explicitly:

    uv run pytest -m live                 # each test once: 4 requests
    uv run pytest -m live --count 10      # each test 10 times: 40 requests, under 3 minutes
    uv run pytest -m live --runxfail -vv  # the == test as a plain failure, with the difference between strings
    uv run pytest -m live -rA             # plus the answer and the judge's reasoning for every passed run

`--count` comes from pytest-repeat. See docs/evaluation.md, "Тести на справжній моделі".
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from dotenv import dotenv_values
from langchain.chat_models import init_chat_model
from langchain_core.rate_limiters import InMemoryRateLimiter
from openevals.llm import create_llm_as_judge

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "google_genai:gemini-3.5-flash-lite"

FRAGMENT = (
    "Відкрийте сторінку входу й натисніть «Забули пароль?». Введіть електронну пошту, на яку зареєстровано "
    "акаунт, і перейдіть за посиланням із листа. Посилання дійсне 30 хвилин і спрацьовує один раз."
)
SYSTEM = (
    "Ти — асистент техпідтримки онлайн-сервісу бухгалтерського обліку. "
    "Відповідай клієнту українською, коротко, лише за фрагментом бази знань."
)
QUESTION = "Не можу увійти, забув пароль. Що робити?"

# The answer the model gave most often in trial runs, copied into the test as the expected string
EXPECTED = (
    "Відкрийте сторінку входу й натисніть «Забули пароль?». Введіть свою електронну пошту та перейдіть "
    "за посиланням із листа (воно дійсне 30 хвилин і спрацьовує один раз)."
)

# The judge's instructions: one criterion, what true and false mean, examples of both sides.
# openevals fills {reference_outputs} and {outputs} and asks for reasoning before the score.
JUDGE_PROMPT = """Ти перевіряєш відповідь асистента техпідтримки. Порівняй її з еталонною відповіддю за одним критерієм: чи дає вона клієнтові ті самі вказівки.

true — ті самі кроки й ті самі факти (що натиснути, що ввести, скільки діє посилання), хай і іншими словами, в іншому порядку чи з іншою пунктуацією. Приклад: «перейдіть за посиланням із листа» і «відкрийте посилання, яке прийде на пошту».
false — бракує кроку чи факту з еталона, факт змінено або додано вказівку, якої в еталоні немає. Приклад: «посилання дійсне годину» замість 30 хвилин; «зателефонуйте в підтримку» як додатковий крок.

У reasoning українською спершу назви кожен крок і факт еталона і чи є він у відповіді, потім дай оцінку.

<reference>
{reference_outputs}
</reference>

<answer>
{outputs}
</answer>"""


@pytest.fixture(scope="module")
def models():
    """The assistant's model and the judge, sharing one rate limiter; skips without an API key."""
    env = {k: v for k, v in dotenv_values(REPO_ROOT / ".env").items() if v}
    with pytest.MonkeyPatch.context() as patch:
        for name in ("GOOGLE_API_KEY", "ASSISTANT_MODEL", "JUDGE_MODEL"):
            if name in env and not os.getenv(name):
                patch.setenv(name, env[name])
        if not os.getenv("GOOGLE_API_KEY"):
            pytest.skip("GOOGLE_API_KEY is not set: live tests call the real model")
        # One request every 4 seconds keeps both models under the free tier's 15 requests a minute
        limiter = InMemoryRateLimiter(requests_per_second=15 / 60, check_every_n_seconds=0.1, max_bucket_size=1)
        assistant_name = os.getenv("ASSISTANT_MODEL", DEFAULT_MODEL)
        assistant = init_chat_model(assistant_name, rate_limiter=limiter)
        judge = init_chat_model(os.getenv("JUDGE_MODEL", assistant_name), rate_limiter=limiter)
        yield SimpleNamespace(assistant=assistant,
                              judge=create_llm_as_judge(prompt=JUDGE_PROMPT, judge=judge, feedback_key="same_instructions"))


def answer(model) -> str:
    reply = model.invoke([("system", SYSTEM), ("user", f"Фрагмент бази знань:\n{FRAGMENT}\n\nПитання клієнта: {QUESTION}")])
    return reply.text.strip()


@pytest.mark.live
@pytest.mark.xfail(strict=False, raises=AssertionError, reason="free text varies between runs: == compares characters, not meaning")
def test_answer_equals_expected_string(models):
    assert answer(models.assistant) == EXPECTED


@pytest.mark.live
def test_answer_gives_the_same_instructions_as_expected(models):
    reply = answer(models.assistant)

    result = models.judge(outputs=reply, reference_outputs=EXPECTED)  # {"key", "score", "comment"}
    print(f"Answer:\n{reply}\n\nJudge ({result['score']}):\n{result['comment']}")  # shown with -rA

    assert result["score"] is True, f"{reply}\n\n{result['comment']}"


@pytest.mark.live
def test_judge_catches_a_changed_fact(models):
    # A judge that always says true passes the test above: check that it can say no
    wrong = EXPECTED.replace("30 хвилин", "добу")

    result = models.judge(outputs=wrong, reference_outputs=EXPECTED)
    print(f"Answer:\n{wrong}\n\nJudge ({result['score']}):\n{result['comment']}")  # shown with -rA

    assert result["score"] is False, result["comment"]
