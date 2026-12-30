"""Read standalone dialogue inputs and the paper's benchmark projections."""

import json
from pathlib import Path

from .history import project, project_locomo, stamp


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def iter_examples(path, profile):
    """Yield (question metadata, scope, turns); gold answers stay outside the pipeline."""
    if path.is_dir():
        if profile != "locomo":
            raise ValueError("A directory input must be a prepared LoCoMo dataset.")
        histories = {}
        for row in read_json(path / "questions.json"):
            history_id = row["history_id"]
            if Path(history_id).name != history_id:
                raise ValueError("A LoCoMo history ID must be a file stem.")
            if history_id not in histories:
                histories[history_id] = read_json(path / "histories" / f"{history_id}.json")
            date = stamp(row["question_date"])
            history = [turn for turn in histories[history_id]
                       if turn["sequence"] < row["cutoff"]
                       and (not date or not turn["observed_at"] or stamp(turn["observed_at"]) <= date)]
            question = {k: row[k] for k in ("question_id", "question", "question_date")}
            yield question, history_id, project_locomo(history)
        return

    data = read_json(path)
    for row in data if isinstance(data, list) else [data]:
        question = {"question_id": row["question_id"], "question": row["question"],
                    "question_date": row.get("question_date", "")}
        if "turns" in row:
            scope, turns = row.get("scope", row["question_id"]), row["turns"]
        elif profile == "longmemeval":
            scope = row["question_id"]
            turns, _ = project(row)
        else:
            raise ValueError("Use the normalized turns format or a prepared LoCoMo directory.")
        yield question, scope, turns
