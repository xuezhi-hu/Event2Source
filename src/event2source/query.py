"""Question routing helpers used by the current Event2Source reader.

The current Event2Source retrieval path is dense-only candidate retrieval followed
by the configured Qwen reranker.  This module intentionally contains no BM25 or
RRF implementation.
"""

import re


AGGREGATE_RE = re.compile(
    r"\b(?:how many|how much|how long|how often|what is the total|what was the total|"
    r"total amount|in total|combined|altogether|overall|average|mean|"
    r"all of|across all|different|each|number of|most|least|compare|"
    r"more than|less than|how many times)\b",
    re.I,
)


def is_aggregate_question(question: str) -> bool:
    """Return whether a question requires enumeration or aggregation."""
    return bool(AGGREGATE_RE.search(question or ""))
