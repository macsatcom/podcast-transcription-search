import json

from app.services.eval_metrics import load_queries, mrr, recall_at_k


def test_recall_at_k_counts_hits_in_top_k():
    assert recall_at_k(["a", "b", "c"], {"a", "c", "z"}, k=2) == 1 / 3
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=3) == 1.0


def test_recall_empty_relevant_is_zero():
    assert recall_at_k(["a"], set(), k=5) == 0.0


def test_mrr_uses_first_relevant_rank():
    assert mrr(["x", "y", "a"], {"a"}) == 1 / 3
    assert mrr(["x"], {"a"}) == 0.0


def test_load_queries_skips_comment_entries_and_defaults(tmp_path):
    path = tmp_path / "q.json"
    path.write_text(
        json.dumps(
            [
                {"_comment": "replace me"},
                {"query": "æblekage", "relevant_episode_ids": ["e1"]},
                {"query": "ai", "mode": "fts", "language": "english", "relevant_episode_ids": []},
            ]
        )
    )
    queries = load_queries(path)
    assert [q["query"] for q in queries] == ["æblekage", "ai"]
    assert queries[0]["mode"] == "auto"
    assert queries[0]["language"] == "danish"
    assert queries[1]["mode"] == "fts"


def test_has_placeholder_ids_detects_non_uuid_ids():
    from app.services.eval_metrics import has_placeholder_ids

    assert has_placeholder_ids({"relevant_episode_ids": ["REPLACE-WITH-EPISODE-UUID"]})
    assert has_placeholder_ids({"relevant_episode_ids": []})
    assert not has_placeholder_ids({"relevant_episode_ids": ["0b6f3a1e-8a7c-4d52-9a55-3c2f1e0d9b11"]})
