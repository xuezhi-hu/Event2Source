"""Reader prompt and optional OpenAI-compatible completion."""

import os
from importlib.resources import files
from string import Template

from .query import is_aggregate_question

READER_MODEL = "qwen3-30b-a3b-instruct-2507"

CAREFUL = (
    ' Before answering, check that the exact person, entity, object and relation match; '
    'do not substitute a similar entity. For totals and counts, enumerate all distinct '
    'supported events across the evidence before calculating. For temporal questions, '
    'distinguish event dates from conversation dates and distinguish plans from completed events. '
    'If the specified fact is unsupported, state that there is insufficient information.'
)

def reader_messages(question, question_date, evidence, profile):
    prompts = files("event2source").joinpath("prompts")
    system = prompts.joinpath("answer_system.txt").read_text(encoding="utf-8").strip()
    if profile == "locomo":
        system = system.replace(
            "Assistant suggestions are not confirmed user actions.",
            "Suggestions from one participant are not confirmed actions by the other.",
        ).replace("assistant advice when stated", "advice from either participant when stated")
    if is_aggregate_question(question):
        system += (
            " For questions asking for a total, count, average, comparison, or all/different events, "
            "first enumerate every distinct supported event in the supplied evidence, then deduplicate "
            "repeated mentions and compute the requested result. Do not infer that no other event exists "
            "merely because the retrieved evidence is incomplete. "
            "Return only the answer and the shortest calculation needed to justify it. "
            "Do not restate the question or reproduce long evidence. For list/count questions, "
            "use at most 10 short items and stay below 120 words whenever possible. "
            "Do not output a long uncertainty discussion; if a value is missing, state that in one short sentence."
        )
    system += CAREFUL
    template = Template(prompts.joinpath("answer_user.txt").read_text(encoding="utf-8").strip())
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": template.substitute(
            question=question, question_date=question_date, evidence=evidence,
        )},
    ]


def answer(messages, model=READER_MODEL):
    import httpx

    base_url = os.environ.get("EVENT2SOURCE_READER_BASE_URL")
    key = os.environ.get("EVENT2SOURCE_READER_API_KEY")
    if not base_url or not key:
        raise ValueError("Set EVENT2SOURCE_READER_BASE_URL and EVENT2SOURCE_READER_API_KEY.")
    response = httpx.post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": model, "temperature": 0, "max_tokens": 512, "messages": messages,
              "chat_template_kwargs": {"enable_thinking": False}},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]
