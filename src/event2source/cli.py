"""Command line entry point for retrieval and optional answering."""

import argparse
import json
from itertools import chain, islice
from pathlib import Path

from .inputs import iter_examples
from .models import EvidenceTokenizer, MiniLM
from .pipeline import Event2Source, PROFILES
from .reader import READER_MODEL, answer, reader_messages
from .reranker import QwenReranker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--question-id", help="Run only the specified question.")
    parser.add_argument("--limit", type=int, help="Run at most this many questions.")
    parser.add_argument("--budget", type=int, help="Override the profile's default evidence cap.")
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--reranker", default="Qwen/Qwen3-Reranker-4B")
    parser.add_argument("--reranker-device", default="cuda")
    parser.add_argument("--reranker-batch-size", type=int, default=8)
    parser.add_argument("--answer", action="store_true", help="Send evidence to the configured reader API.")
    parser.add_argument("--reader-model", default=READER_MODEL)
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.limit, args.budget, args.reranker_batch_size)):
        parser.error("Limits, budgets, and batch sizes must be positive.")

    cases = iter_examples(args.input, args.profile)
    if args.question_id:
        cases = (case for case in cases if case[0]["question_id"] == args.question_id)
    cases = islice(cases, args.limit)
    first = next(cases, None)
    if first is None:
        parser.error("No matching questions were found in the input.")

    pipeline = Event2Source(
        MiniLM(args.encoder), EvidenceTokenizer(args.tokenizer),
        QwenReranker(args.reranker, args.reranker_device, batch_size=args.reranker_batch_size),
    )

    for question, scope, turns in chain((first,), cases):
        result = pipeline.retrieve(
            turns, question["question"], profile=args.profile, scope=scope, budget=args.budget,
        )
        if args.answer:
            messages = reader_messages(question["question"], question["question_date"],
                                       result["evidence"], args.profile)
            result["hypothesis"] = answer(messages, args.reader_model)
        print(json.dumps({**question, **result}, ensure_ascii=False), flush=True)
