"""Topic clustering over episodes.

Architectural notes
-------------------
Each episode is represented by the mean of its L2-normalized chunk embeddings
(re-normalized), so HDBSCAN's euclidean metric stays monotonic with cosine
distance. Episode vectors are reduced with PCA (at most 50 components) before
HDBSCAN, which keeps memory and CPU bounded by the episode count rather than
the chunk count.

We only use chunks whose ``embedding_model`` and ``embedding_dim`` match the
current configuration — mixing dimensions or embedding spaces produces meaningless geometry.

Outputs:
    * ``TopicCluster.embedding`` — centroid in the ORIGINAL embedding space
      (normalized mean of member episode vectors).
    * ``TopicCluster.representative_chunks`` — JSONB list of
      ``{episode_id, podcast_id, chunk_id, text, start_time, end_time}``:
      the member chunks closest to the centroid (top 5), fetched only for
      the final clusters.
    * ``EpisodeTopic`` rows — every HDBSCAN member, plus any other episode whose
      cosine to the centroid clears the topic threshold (see ``assign_topics``),
      so an episode can belong to several topics. ``score`` is that cosine,
      clipped to [0, 1].
"""

import asyncio
import logging
import math
import uuid

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sqlalchemy import delete, select

from app.database import async_session
from app.models.episode import Episode
from app.models.topic import EpisodeTopic, TopicCluster
from app.models.transcript import Transcript, TranscriptChunk
from app.services import cutover
from app.services.embedder import get_embedding_config
from app.services.openrouter import OpenRouterClient, get_api_key

logger = logging.getLogger(__name__)

ABSOLUTE_MIN = 3
LABEL_MODEL = "openai/gpt-4o-mini"
REPRESENTATIVES_PER_CLUSTER = 5
LABEL_CONTEXT_CHARS = 2400
PCA_COMPONENTS = 50
MIN_EXTRA_SCORE = 0.5
_clustering_lock = asyncio.Lock()


def is_clustering_running() -> bool:
    return _clustering_lock.locked()


def compute_clusters(matrix: np.ndarray, min_size: int) -> np.ndarray:
    hdbscan = HDBSCAN(
        min_cluster_size=min_size,
        metric="euclidean",
        algorithm="brute",
        copy=True,
    )
    return hdbscan.fit_predict(matrix)


def reduce_dimensions(matrix: np.ndarray) -> np.ndarray:
    n_samples, n_features = matrix.shape
    n_components = min(PCA_COMPONENTS, n_samples - 1, n_features)
    return PCA(n_components=n_components, random_state=0).fit_transform(matrix)


def assign_topics(matrix: np.ndarray, centroids: np.ndarray, labels: np.ndarray) -> list[tuple[int, int, float]]:
    """Members keep their cluster; any other episode (noise included) joins
    topic k when its cosine to centroid k is at least
    max(MIN_EXTRA_SCORE, 10th percentile of cluster k's member scores)."""
    sims = np.clip(matrix @ centroids.T, 0.0, 1.0)
    result: list[tuple[int, int, float]] = []
    for k in range(centroids.shape[0]):
        members = labels == k
        threshold = max(MIN_EXTRA_SCORE, float(np.percentile(sims[members, k], 10)))
        for e in np.where(members | (sims[:, k] >= threshold))[0]:
            result.append((int(e), k, float(sims[e, k])))
    return result


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


async def run_clustering():
    if _clustering_lock.locked():
        logger.info("Clustering: skipped, a run is already in progress")
        return
    async with _clustering_lock:
        await _run_clustering_locked()


async def _run_clustering_locked():
    async with async_session() as session:
        if await cutover.get_previous(session) is not None:
            logger.info("Clustering: skipped until the embedding cutover finishes")
            return
        config = await get_embedding_config(session)
        target_model, target_dim = config.model, config.dimensions

        # Stream only ids + embeddings and fold them into per-episode sums.
        sums: dict[uuid.UUID, np.ndarray] = {}
        podcast_of: dict[uuid.UUID, uuid.UUID] = {}
        stream = await session.stream(
            select(TranscriptChunk.embedding, Episode.id, Episode.podcast_id)
            .join(Transcript, Transcript.id == TranscriptChunk.transcript_id)
            .join(Episode, Episode.id == Transcript.episode_id)
            .where(TranscriptChunk.embedding.is_not(None))
            .where(TranscriptChunk.embedding_model == target_model)
            .where(TranscriptChunk.embedding_dim == target_dim)
            .execution_options(yield_per=1000)
        )
        async for embedding, episode_id, podcast_id in stream:
            vec = _normalize(np.asarray(embedding, dtype=np.float32))
            if episode_id in sums:
                sums[episode_id] += vec
            else:
                sums[episode_id] = vec.copy()
                podcast_of[episode_id] = podcast_id

        if len(sums) < ABSOLUTE_MIN:
            logger.info(
                "Clustering: too few episodes at target model %s (%d), skipping",
                target_model,
                len(sums),
            )
            return

        episode_ids = list(sums)
        matrix = np.stack([_normalize(sums[e]) for e in episode_ids])
        del sums

        # Adaptive min_cluster_size — sqrt(N)/4 floored at ABSOLUTE_MIN.
        min_size = max(ABSOLUTE_MIN, int(math.sqrt(len(matrix)) / 4))
        reduced = await asyncio.to_thread(reduce_dimensions, matrix)
        labels = await asyncio.to_thread(compute_clusters, reduced, min_size)

        noise = int((labels == -1).sum())
        valid_label_set = sorted(set(int(label) for label in labels) - {-1})
        logger.info(
            "Clustering: %d episodes (model=%s), min_cluster_size=%d, %d clusters, %d noise",
            len(matrix),
            target_model,
            min_size,
            len(valid_label_set),
            noise,
        )

        # Wipe prior auto results.
        await session.execute(
            delete(EpisodeTopic).where(
                EpisodeTopic.topic_id.in_(select(TopicCluster.id).where(TopicCluster.source == "auto"))
            )
        )
        await session.execute(delete(TopicCluster).where(TopicCluster.source == "auto"))
        await session.flush()

        topic_index = {label_id: k for k, label_id in enumerate(valid_label_set)}
        topic_labels = np.array([topic_index.get(int(label), -1) for label in labels])
        centroids = [_normalize(matrix[topic_labels == k].mean(axis=0)) for k in range(len(valid_label_set))]
        if not centroids:
            await session.commit()
            logger.info("Clustering: saved 0 topics")
            return
        assignments: dict[int, list[tuple[int, float]]] = {k: [] for k in range(len(centroids))}
        for e, k, score in assign_topics(matrix, np.stack(centroids), topic_labels):
            assignments[k].append((e, score))

        for k, centroid in enumerate(centroids):
            member_ids = [episode_ids[i] for i in np.where(topic_labels == k)[0]]

            rep_rows = await session.execute(
                select(
                    TranscriptChunk.id,
                    TranscriptChunk.text,
                    TranscriptChunk.start_time,
                    TranscriptChunk.end_time,
                    Episode.id,
                    Episode.podcast_id,
                )
                .join(Transcript, Transcript.id == TranscriptChunk.transcript_id)
                .join(Episode, Episode.id == Transcript.episode_id)
                .where(Episode.id.in_(member_ids))
                .where(TranscriptChunk.embedding.is_not(None))
                .where(TranscriptChunk.embedding_model == target_model)
                .where(TranscriptChunk.embedding_dim == target_dim)
                .order_by(TranscriptChunk.embedding.cosine_distance(centroid.tolist()))
                .limit(REPRESENTATIVES_PER_CLUSTER)
            )
            representatives = [
                {
                    "chunk_id": str(r[0]),
                    "episode_id": str(r[4]),
                    "podcast_id": str(r[5]),
                    "text": r[1],
                    "start_time": r[2],
                    "end_time": r[3],
                }
                for r in rep_rows.all()
            ]

            label_text = await _generate_label(session, representatives)

            topic = TopicCluster(
                label=label_text,
                embedding=centroid.tolist(),
                representative_chunks=representatives,
                source="auto",
            )
            session.add(topic)
            await session.flush()

            for e, score in assignments[k]:
                session.add(EpisodeTopic(topic_id=topic.id, episode_id=episode_ids[e], score=round(score, 4)))

        await session.commit()
        logger.info("Clustering: saved %d topics", len(valid_label_set))


async def _generate_label(session, representatives: list[dict]) -> str:
    if not representatives:
        return "Unnamed Topic"
    excerpts = "\n---\n".join(r["text"] for r in representatives)[:LABEL_CONTEXT_CHARS]
    try:
        api_key = await get_api_key(session)
        async with OpenRouterClient(api_key=api_key) as client:
            result = await client._post(
                "chat/completions",
                {
                    "model": LABEL_MODEL,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You generate concise topic labels (2-5 words, Title Case) "
                                "from podcast transcript excerpts. Respond with ONLY the label."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Generate a topic label for these excerpts:\n\n{excerpts}",
                        },
                    ],
                },
            )
            choices = result.get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content", "")
                cleaned = content.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned[:80]
    except Exception as exc:  # noqa: BLE001 — label is best-effort
        logger.warning("Label generation failed: %s", exc)
    return "Unnamed Topic"
