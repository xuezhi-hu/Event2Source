# Event2Source

[English](README.md) · [简体中文](README.zh-CN.md)

Event2Source is a lightweight memory system for long-term conversational question answering. It uses dependency-guided event indexing to locate relevant parts of a conversation and recovers the original dialogue excerpts for the answer model.

## Repository scope

This repository contains only the current Event2Source pipeline. It does not include legacy retrieval branches, trajectory memory, benchmark run outputs, datasets, model weights, or API credentials. The retrieval path implemented here is the paper configuration described below: dense event retrieval followed by Qwen reranking and source recovery.

## Method

1. Build source-linked event records using spaCy dependencies, calendar rules, and local context completion. Memory construction makes no generative model calls.
2. Embed event entries with all-MiniLM-L6-v2. Entries begin with the speaker label and the event's original sentence, with optional context and date information. The encoder receives at most 256 tokens per input.
3. Retrieve up to 200 entries by cosine similarity and rerank them with Qwen3-Reranker-4B. Merge repeated event IDs and prefer events that introduce a new source turn.
4. Recover and group dialogue excerpts by turn, then pack them under the evidence cap and pass them to the optional reader.

## Installation

Create an environment with Python 3.9 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

The first run downloads model and tokenizer files unless local directories are supplied with `--encoder`, `--tokenizer`, and `--reranker`. The default reranker device is CUDA. Use `--reranker-device cpu` if needed and allow sufficient memory for the 4B model. See the [Qwen3-Reranker model card](https://huggingface.co/Qwen/Qwen3-Reranker-4B) for its scoring protocol.

## Quick start

```bash
event2source --profile locomo --input examples/backpack.json
```

The command prints one JSON line per question with the selected events, source turn IDs, packed evidence, and evidence token count. Normalized input is a JSON object or array whose items include `question_id`, `question`, an optional `question_date`, and a visible conversation in `turns`. Each turn has `id`, `session`, `role`, `date`, and `text`. Supply turns in dialogue order and use only history visible to the question. For the LongMemEval-S profile, role values identify user and assistant turns as `user` and `assistant`.

To generate an answer, set `EVENT2SOURCE_READER_BASE_URL` and `EVENT2SOURCE_READER_API_KEY` for an OpenAI-compatible Qwen deployment and add `--answer`. The base URL should include the provider's API prefix, such as `/v1`. The default model is Qwen3-30B-A3B-Instruct-2507. The provider must support the Qwen chat-template options used to disable thinking. Store credentials outside the repository.

## Paper configurations

| Profile | Ranked event selection | Default evidence cap | Overflow policy |
|---|---|---:|---|
| LoCoMo | Up to 15 distinct-source events across both participants | 1,024 | Clip the first overflowing source if a header and some text fit, then stop |
| LongMemEval-S | Up to 15 user events and up to 3 assistant events from separately reranked views | 4,096 | Skip overflowing blocks |

The LoCoMo budget sweep also uses 512 and 2,048 tokens via `--budget`. A prepared LoCoMo directory contains `questions.json` and `histories/<history_id>.json`. The loader applies the per-question cutoff and date filter. For LongMemEval-S, pass the benchmark JSON containing the supplied sessions, dates, and session IDs. Benchmark datasets and model weights are obtained separately. Use `--limit` or `--question-id` for a smoke run.

```bash
event2source --profile locomo --input data/locomo-prepared --budget 1024 --answer
event2source --profile longmemeval --input data/longmemeval_s.json --answer
```

The standalone runner writes hypotheses when answering is enabled. Paper scores use benchmark-specific LightMem scoring prompts with GPT-4o-mini. Run that evaluation separately. The included reranker adapter follows the official Qwen yes/no scoring prompt. Exact score reproduction also depends on the data preparation, checkpoint, runtime, and model responses.

## Citation

**Event2Source: Lightweight Long-Term Conversational Memory via Dependency-Guided Event Indexing and Source Recovery.**
