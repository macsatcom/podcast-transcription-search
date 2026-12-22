"""Offline search evaluation: recall@k and MRR over eval/queries.json.

Usage: python scripts/eval_search.py [--file eval/queries.json] [--k 10] [--label NAME] [--rerank]

Runs each query through the admin search logic (app.services.hybrid.hybrid_search) against
the database in DATABASE_URL, and appends a summary line to eval/results.jsonl.
Reranking (a paid LLM call per query) is off unless --rerank is given.
"""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


from app.database import async_session  # noqa: E402
from app.services.embedder import get_embedding_config  # noqa: E402
from app.services.eval_metrics import has_placeholder_ids, load_queries, mrr, recall_at_k  # noqa: E402
from app.services.hybrid import hybrid_search  # noqa: E402

RESULTS_PATH = Path(__file__).resolve().parent.parent / "eval" / "results.jsonl"


async def main(file: str, k: int, label: str, use_rerank: bool = False) -> int:
    queries = load_queries(file)
    runnable = [q for q in queries if not has_placeholder_ids(q)]
    skipped = len(queries) - len(runnable)
    if skipped:
        print(
            f"Note: skipping {skipped} quer{'y' if skipped == 1 else 'ies'} with placeholder or missing "
            f"relevant_episode_ids. Fill in real episode UUIDs in {file}."
        )
    if not runnable:
        print("No runnable queries; nothing evaluated and no results written.")
        return 0

    recalls: list[float] = []
    rrs: list[float] = []
    reranked_count = 0
    async with async_session() as session:
        config = await get_embedding_config(session)
        model, dims = config.model, config.dimensions
        for q in runnable:
            payload = await hybrid_search(
                session,
                q=q["query"],
                nq="",
                mode=q["mode"],
                language=q["language"],
                podcast_ids=None,
                episode_ids=None,
                media_type=None,
                limit=max(k, 20),
                rerank_source="admin" if use_rerank else "none",
            )
            reranked_count += bool(payload.get("reranked"))
            ranked = [str(r["episode_id"]) for r in payload["results"]]
            relevant = set(q["relevant_episode_ids"])
            rec = recall_at_k(ranked, relevant, k)
            rr = mrr(ranked, relevant)
            recalls.append(rec)
            rrs.append(rr)
            print(f"{q['query']!r:50} recall@{k}={rec:.3f}  rr={rr:.3f}")

    mean_recall = sum(recalls) / len(recalls)
    mean_mrr = sum(rrs) / len(rrs)
    print(f"\n[{label}] queries={len(runnable)}  mean recall@{k}={mean_recall:.3f}  mean MRR={mean_mrr:.3f}")
    print(f"model={model} dims={dims}")
    print(f"reranked: {reranked_count}/{len(runnable)} queries" + ("" if use_rerank else " (--no-rerank)"))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = {
        "label": label,
        "timestamp": datetime.now(UTC).isoformat(),
        "model": model,
        "dims": dims,
        "k": k,
        "recall": mean_recall,
        "mrr": mean_mrr,
        "reranked": reranked_count,
    }
    with RESULTS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", default="eval/queries.json")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--label", default="run")
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="rerank with the configured rerank_model (paid call per query); default off",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(main(args.file, args.k, args.label, args.rerank)))
