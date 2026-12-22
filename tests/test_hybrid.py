from app.services.hybrid import rrf_fuse


def _r(eid, t, **kw):
    return {"episode_id": eid, "type": t, "snippet": f"{t}-{eid}", **kw}


def test_item_in_both_lists_ranks_first_and_is_hybrid():
    out = rrf_fuse([_r("a", "fts"), _r("b", "fts")], [_r("c", "semantic"), _r("b", "semantic", chunks=[1], score=0.8)])
    assert [o["episode_id"] for o in out][0] == "b"
    assert out[0]["type"] == "hybrid"
    assert out[0]["snippet"] == "fts-b" and out[0]["chunks"] == [1] and out[0]["score"] == 0.8


def test_rrf_score_formula():
    out = rrf_fuse([_r("a", "fts")], [], k=60)
    assert out[0]["rrf_score"] == 1 / 61


def test_empty_inputs():
    assert rrf_fuse([], []) == []


def test_merge_keeps_fields_from_both_sides():
    out = rrf_fuse([_r("a", "fts", rank=0.5)], [_r("a", "semantic", chunk_index=3)])
    assert out[0]["rank"] == 0.5 and out[0]["chunk_index"] == 3


def test_semantic_duplicate_stays_semantic_with_semantic_snippet():
    out = rrf_fuse([], [_r("a", "semantic"), _r("a", "semantic", score=0.5)])
    assert len(out) == 1
    assert out[0]["type"] == "semantic"
    assert out[0]["snippet"] == "semantic-a"


def test_fts_duplicate_stays_fts():
    out = rrf_fuse([_r("a", "fts"), _r("a", "fts")], [])
    assert out[0]["type"] == "fts"
