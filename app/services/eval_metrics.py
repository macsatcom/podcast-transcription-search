"""Pure helpers for the offline search evaluation harness (scripts/eval_search.py)."""

import json
import uuid
from pathlib import Path


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = len(set(ranked_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def mrr(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, eid in enumerate(ranked_ids, start=1):
        if eid in relevant_ids:
            return 1 / rank
    return 0.0


def load_queries(path: str | Path) -> list[dict]:
    """Load eval queries, skipping `_comment`-only entries and filling defaults."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    queries = []
    for entry in raw:
        if "query" not in entry:
            continue
        queries.append(
            {
                "query": entry["query"],
                "mode": entry.get("mode", "auto"),
                "language": entry.get("language", "danish"),
                "relevant_episode_ids": [str(e) for e in entry.get("relevant_episode_ids", [])],
            }
        )
    return queries


def has_placeholder_ids(query: dict) -> bool:
    """True if the query has no relevant ids or any id is not a UUID (e.g. a template placeholder)."""
    ids = query.get("relevant_episode_ids") or []
    if not ids:
        return True
    for eid in ids:
        try:
            uuid.UUID(str(eid))
        except ValueError:
            return True
    return False
