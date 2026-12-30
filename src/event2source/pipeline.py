"""Apply the paper's dense retrieval, source selection, and evidence packing."""

import numpy as np

from .memory import MemoryBuilder
from .retrieval import assemble, ranked_hits, select_distinct_sources


PROFILES = {"locomo": 1024, "longmemeval": 4096}
CANDIDATE_LIMIT = 200


class Event2Source:
    def __init__(self, encoder, tokenizer, reranker):
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.reranker = reranker
        self.builder = MemoryBuilder(tokenizer, encoder)

    def _rank(self, scope, turns, profile, question, query_vector, *, include_assistant=False):
        rows, entries = self.builder.construct(scope, turns, profile, include_assistant)
        events = {row["event_id"]: row for row in rows}
        if not entries:
            return events, []
        vectors = np.asarray(self.encoder.embed([entry["text"] for entry in entries]), dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        dense_scores = vectors @ query_vector
        order = sorted(range(len(entries)), key=lambda i: (-float(dense_scores[i]), entries[i]["id"]))
        candidates = [entries[i] for i in order[:CANDIDATE_LIMIT]]
        scores = self.reranker.score(question, [entry["text"] for entry in candidates])
        if len(scores) != len(candidates) or not np.all(np.isfinite(scores)):
            raise ValueError("The reranker must return one finite score per candidate.")
        ranked = ranked_hits([entry["id"] for entry in candidates], scores,
                             {entry["id"]: entry for entry in candidates})
        return events, ranked

    def retrieve(self, turns, question, *, profile, scope, budget=None):
        """Retrieve evidence from an already visible, chronologically ordered archive."""
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile: {profile}")
        if not question.strip():
            raise ValueError("The question must be nonempty.")
        if len({turn["id"] for turn in turns}) != len(turns):
            raise ValueError("Turn IDs must be unique within the conversation.")
        budget = PROFILES[profile] if budget is None else budget
        if budget < 1:
            raise ValueError("The evidence budget must be at least one token.")
        query_vector = np.asarray(self.encoder.embed_query(question), dtype=np.float32)
        norm = np.linalg.norm(query_vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("The encoder returned an invalid query vector.")
        query_vector /= norm

        self.builder.parsed.clear()
        events, ranked = self._rank(scope, turns, profile, question, query_vector)
        selected = select_distinct_sources(ranked, events, 15)
        if profile == "longmemeval":
            mixed, mixed_ranked = self._rank(scope, turns, profile, question, query_vector,
                                            include_assistant=True)
            assistant_ranked = [hit for hit in mixed_ranked
                                if mixed[hit["event_id"]]["speaker_id"] == "assistant"]
            assistant = select_distinct_sources(assistant_ranked, mixed, 3)
            events = {**_namespace(events, "u:"), **_namespace(mixed, "a:")}
            selected = [dict(hit, event_id="u:" + hit["event_id"]) for hit in selected]
            selected.extend(dict(hit, event_id="a:" + hit["event_id"]) for hit in assistant)

        text, turn_ids = assemble(selected, events, turns, self.builder.parser, self.tokenizer,
                                  budget, clip_overflow=profile == "locomo")
        return {
            "evidence": text,
            "evidence_tokens": self.tokenizer.count(text),
            "turn_ids": turn_ids,
            "selected_events": selected,
        }


def _namespace(events, prefix):
    return {
        prefix + event_id: dict(row, reference_event_id=(
            prefix + row["reference_event_id"] if row["reference_event_id"] else None
        ))
        for event_id, row in events.items()
    }
