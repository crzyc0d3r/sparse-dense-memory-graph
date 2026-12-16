"""Multi-hop associative episode benchmark fixture and Recall@k / NDCG@k metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

from .embeddings import DeterministicEmbedder
from .fusion import CalibrationExample
from .graph import TopicGraph
from .models import Chunk, TopicBasin, validate_identifier


def _validate_id_sequence(ids: Sequence[str], field_name: str) -> list[str]:
    if isinstance(ids, (str, bytes, bytearray, Mapping)) or not isinstance(ids, Iterable):
        raise ValueError(f"{field_name} must be a sequence of chunk ID strings, not a bare string.")
    return [validate_identifier(cid, f"{field_name}[{idx}]") for idx, cid in enumerate(ids)]


def recall_at_k(
    ranked_chunk_ids: Sequence[str],
    gold_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """Compute Recall@k over unique gold evidence chunks."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}.")
    ranked_clean = _validate_id_sequence(ranked_chunk_ids, "ranked_chunk_ids")
    gold_clean = _validate_id_sequence(gold_chunk_ids, "gold_chunk_ids")
    gold_set = set(gold_clean)
    if not gold_set:
        return 0.0
    hits = len(set(ranked_clean[:k]) & gold_set)
    return float(hits) / float(len(gold_set))


def ndcg_at_k(
    ranked_chunk_ids: Sequence[str],
    gold_chunk_ids: Sequence[str],
    k: int,
) -> float:
    """Compute binary-relevance NDCG@k over ranked chunk IDs."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}.")
    ranked_clean = _validate_id_sequence(ranked_chunk_ids, "ranked_chunk_ids")
    gold_clean = _validate_id_sequence(gold_chunk_ids, "gold_chunk_ids")
    gold_set = set(gold_clean)
    if not gold_set:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for rank_idx, cid in enumerate(ranked_clean[:k]):
        if cid in gold_set and cid not in seen:
            dcg += 1.0 / math.log2(float(rank_idx + 2))
            seen.add(cid)

    ideal_hits = min(k, len(gold_set))
    idcg = math.fsum(1.0 / math.log2(float(i + 2)) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0.0 else 0.0


@dataclass(frozen=True)
class MultiHopBenchmark:
    """Self-contained multi-hop associative memory benchmark fixture."""

    graph: TopicGraph
    embedder: DeterministicEmbedder
    default_query: str
    gold_chunk_ids: tuple[str, ...]
    bridge_chunk_id: str
    bridge_basin_id: str
    calibration_examples: tuple[CalibrationExample, ...]


def build_multihop_benchmark(dim: int = 64) -> MultiHopBenchmark:
    """Build a 6-basin episodic memory bank with lexical distractors and an associative bridge."""
    embedder = DeterministicEmbedder(dim=dim)

    def _chunk(cid: str, bid: str, text: str, meta: dict[str, object] | None = None) -> Chunk:
        return Chunk(
            chunk_id=cid,
            basin_id=bid,
            text=text,
            embedding=embedder.embed(text),
            metadata=meta or {},
        )

    # Basin 1: Symptom session (lexically aligned with user query)
    b1_id = "topic_checkout_latency"
    b1_chunks = (
        _chunk(
            "chk_atlas_symptom",
            b1_id,
            "Project Atlas checkout API experienced a p99 tail latency spike to 4.2 seconds "
            "during flash-sale traffic, tracked under incident-408.",
            {"session_id": "sess_2026_09_14", "turn": 4},
        ),
        _chunk(
            "chk_atlas_triage",
            b1_id,
            "Initial checkout API triage during flash-sale load ruled out ingress TLS handshake "
            "and Kubernetes pod CPU throttling.",
            {"session_id": "sess_2026_09_14", "turn": 9},
        ),
    )
    b1_summary = (
        "Project Atlas checkout API p99 tail latency spike during flash-sale traffic "
        "recorded under incident-408."
    )
    basin_1 = TopicBasin(
        basin_id=b1_id,
        summary=b1_summary,
        embedding=embedder.embed(b1_summary),
        chunks=b1_chunks,
        confidence=0.94,
        metadata={
            "session_id": "sess_2026_09_14",
            "entities": ["project-atlas", "incident-408", "checkout-api"],
            "events": ["incident-408-postmortem"],
        },
    )

    # Basin 2: Next-day database root-cause & resolution session (zero surface phrasing overlap
    # with "Project Atlas checkout API p99 tail latency spike flash-sale", linked via episodic
    # metadata: incident-408 + prev_session=sess_2026_09_14).
    b2_id = "topic_pgbouncer_pool"
    b2_chunks = (
        _chunk(
            "chk_ledger_root_cause",
            b2_id,
            "Root cause isolated to PgBouncer transaction pool saturation on ledger-db replica "
            "(max_client_conn capped at 64); resolved by raising default_pool_size to 192 and "
            "setting idle_transaction_timeout to 1500ms.",
            {"session_id": "sess_2026_09_15", "turn": 6},
        ),
        _chunk(
            "chk_ledger_replay",
            b2_id,
            "Synthetic shadow replay confirmed zero stalled transactions on ledger-db PgBouncer "
            "pools after raising pool limits.",
            {"session_id": "sess_2026_09_15", "turn": 12},
        ),
    )
    b2_summary = (
        "PgBouncer transaction pool saturation on ledger-db replica resolved by raising "
        "default_pool_size to 192 and configuring idle_transaction_timeout."
    )
    basin_2 = TopicBasin(
        basin_id=b2_id,
        summary=b2_summary,
        embedding=embedder.embed(b2_summary),
        chunks=b2_chunks,
        confidence=0.95,
        metadata={
            "session_id": "sess_2026_09_15",
            "prev_session": "sess_2026_09_14",
            "entities": ["incident-408", "ledger-db", "pgbouncer"],
            "events": ["incident-408-postmortem"],
        },
    )

    # Basin 3: Lexical distractor #1 (high overlap on "API p99 tail latency spike traffic")
    b3_id = "topic_search_gc_distractor"
    b3_chunks = (
        _chunk(
            "chk_search_gc",
            b3_id,
            "Catalog search API p99 tail latency spikes during peak traffic were caused by "
            "Elasticsearch JVM G1GC stop-the-world pauses on hot data nodes.",
            {"session_id": "sess_2026_08_03", "turn": 5},
        ),
        _chunk(
            "chk_search_heap",
            b3_id,
            "Capping Elasticsearch JVM heap at 30GB eliminated compressed-oops pointer inflation "
            "and stabilized catalog search API p99 tail latency.",
            {"session_id": "sess_2026_08_03", "turn": 11},
        ),
    )
    b3_summary = (
        "Catalog search API p99 tail latency spike under peak traffic caused by "
        "Elasticsearch JVM garbage collection pauses."
    )
    basin_3 = TopicBasin(
        basin_id=b3_id,
        summary=b3_summary,
        embedding=embedder.embed(b3_summary),
        chunks=b3_chunks,
        confidence=0.88,
        metadata={
            "session_id": "sess_2026_08_03",
            "entities": ["catalog-search", "elasticsearch"],
        },
    )

    # Basin 4: Lexical distractor #2 (high overlap on "Project Atlas flash-sale traffic latency")
    b4_id = "topic_cdn_banner_distractor"
    b4_chunks = (
        _chunk(
            "chk_cdn_banner",
            b4_id,
            "Project Atlas storefront hero banner latency during flash-sale traffic rehearsals "
            "dropped after increasing CDN edge cache max-age to 86400 seconds.",
            {"session_id": "sess_2026_08_19", "turn": 3},
        ),
        _chunk(
            "chk_cdn_avif",
            b4_id,
            "Converting Project Atlas promotional images to AVIF cut flash-sale egress bandwidth "
            "by 41 percent.",
            {"session_id": "sess_2026_08_19", "turn": 7},
        ),
    )
    b4_summary = (
        "Project Atlas storefront image CDN cache tuning for flash-sale traffic rehearsals."
    )
    basin_4 = TopicBasin(
        basin_id=b4_id,
        summary=b4_summary,
        embedding=embedder.embed(b4_summary),
        chunks=b4_chunks,
        confidence=0.86,
        metadata={
            "session_id": "sess_2026_08_19",
            "entities": ["storefront-cdn", "edge-cache"],
        },
    )

    # Basin 5: Background episode (OAuth key rotation)
    b5_id = "topic_oauth_rotation"
    b5_chunks = (
        _chunk(
            "chk_oauth_jwks",
            b5_id,
            "Periodic 30-day Ed25519 JWKS signing key rotation with a 24-hour verification "
            "overlap window on the internal OAuth gateway.",
            {"session_id": "sess_2026_07_11", "turn": 2},
        ),
    )
    b5_summary = "Ed25519 JWKS key rotation policy for the internal OAuth gateway."
    basin_5 = TopicBasin(
        basin_id=b5_id,
        summary=b5_summary,
        embedding=embedder.embed(b5_summary),
        chunks=b5_chunks,
        confidence=0.91,
        metadata={
            "session_id": "sess_2026_07_11",
            "entities": ["oauth-gateway", "jwks"],
        },
    )

    # Basin 6: Background episode (Webhook deduplication)
    b6_id = "topic_webhook_dedup"
    b6_chunks = (
        _chunk(
            "chk_webhook_redis",
            b6_id,
            "Asynchronous payment webhook consumers enforce 72-hour idempotency deduplication "
            "windows using Redis SETNX locks.",
            {"session_id": "sess_2026_10_01", "turn": 8},
        ),
        _chunk(
            "chk_webhook_dlq",
            b6_id,
            "Dead-letter webhook payloads replay with exponential jitter capped at 15 minutes.",
            {"session_id": "sess_2026_10_01", "turn": 14},
        ),
    )
    b6_summary = "Redis idempotency window and dead-letter replay policy for payment webhooks."
    basin_6 = TopicBasin(
        basin_id=b6_id,
        summary=b6_summary,
        embedding=embedder.embed(b6_summary),
        chunks=b6_chunks,
        confidence=0.90,
        metadata={
            "session_id": "sess_2026_10_01",
            "entities": ["payment-webhook", "redis-idempotency"],
        },
    )

    graph = TopicGraph((basin_1, basin_2, basin_3, basin_4, basin_5, basin_6))

    default_query = (
        "What caused the Project Atlas checkout API p99 tail latency spike during "
        "flash-sale traffic and how was it resolved?"
    )

    # Calibration queries combining multi-hop associative evidence and standalone precision
    cal_queries = (
        CalibrationExample(
            query_embedding=embedder.embed(
                "Why did Project Atlas checkout API latency jump during flash-sale load "
                "under incident-408 and which pool setting fixed it?"
            ),
            gold_chunk_ids=("chk_atlas_symptom", "chk_ledger_root_cause"),
            alpha=0.75,
            is_associative_query=True,
        ),
        CalibrationExample(
            query_embedding=embedder.embed(
                "checkout API triage ruling out CPU throttling alongside ledger-db PgBouncer "
                "default_pool_size 192 shadow replay"
            ),
            is_associative_query=True,
        ),
        CalibrationExample(
            query_embedding=embedder.embed(
                "Dead-letter webhook exponential jitter capped at 15 minutes and Redis SETNX locks"
            ),
            is_associative_query=False,
        ),
    )

    return MultiHopBenchmark(
        graph=graph,
        embedder=embedder,
        default_query=default_query,
        gold_chunk_ids=("chk_atlas_symptom", "chk_ledger_root_cause"),
        bridge_chunk_id="chk_ledger_root_cause",
        bridge_basin_id=b2_id,
        calibration_examples=cal_queries,
    )
