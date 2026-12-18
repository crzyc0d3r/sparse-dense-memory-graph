"""Use Case 3: Offline Dense-to-Sparse Calibration & Cross-Graph Transfer for Support Memory.

Demonstrates offline reverse-mode KL calibration (`SparseDenseRetriever.calibrate`)
recovering multi-hop escalation retrieval from miscalibrated initial `AdapterParameters`,
evaluated strictly on disjoint held-out clusters and an independent cross-graph
transfer topology while preserving standalone single-hop precision.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from sparse_dense_memory import (
    AdapterParameters,
    CalibrationExample,
    Chunk,
    DeterministicEmbedder,
    SparseAttractor,
    SparseDenseRetriever,
    TopicBasin,
    TopicGraph,
    l2_norm,
    ndcg_at_k,
    recall_at_k,
)
from sparse_dense_memory.models import validate_finite_float, validate_identifier

USE_CASE_SLUG = "adaptive_support_calibration"
USE_CASE_TITLE = "Offline Dense-to-Sparse Support Memory Calibration & Transfer"
USE_CASE_SUMMARY = (
    "Calibrates misconfigured Sparse Attractor adapter weights offline via analytical "
    "dense-to-sparse KL gradients and validates generalization on strictly disjoint "
    "held-out support escalations and a separate cross-graph topology."
)


def _validate_int_bound(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return value


@dataclass(frozen=True)
class SupportEvalQuery:
    """Evaluation query for held-out or cross-graph transfer support retrieval."""

    query_id: str
    query: str
    gold_chunk_ids: tuple[str, ...]
    query_type: str
    bridge_chunk_id: str | None = None
    bridge_basin_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "query_id", validate_identifier(self.query_id, "query_id"))
        object.__setattr__(self, "query", validate_identifier(self.query, "query"))
        if self.query_type not in ("associative", "standalone"):
            raise ValueError(
                f"query_type must be 'associative' or 'standalone', got {self.query_type!r}."
            )
        if isinstance(self.gold_chunk_ids, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.gold_chunk_ids, Sequence
        ):
            raise ValueError("gold_chunk_ids must be a non-empty sequence of chunk IDs.")
        clean_gold = tuple(
            validate_identifier(cid, f"gold_chunk_ids[{idx}]")
            for idx, cid in enumerate(self.gold_chunk_ids)
        )
        if not clean_gold:
            raise ValueError("gold_chunk_ids cannot be empty.")
        object.__setattr__(self, "gold_chunk_ids", clean_gold)

        if self.query_type == "associative":
            if self.bridge_chunk_id is None or self.bridge_basin_id is None:
                raise ValueError(
                    "Associative SupportEvalQuery requires bridge_chunk_id and bridge_basin_id."
                )
            object.__setattr__(
                self,
                "bridge_chunk_id",
                validate_identifier(self.bridge_chunk_id, "bridge_chunk_id"),
            )
            object.__setattr__(
                self,
                "bridge_basin_id",
                validate_identifier(self.bridge_basin_id, "bridge_basin_id"),
            )
        else:
            if self.bridge_chunk_id is not None:
                object.__setattr__(
                    self,
                    "bridge_chunk_id",
                    validate_identifier(self.bridge_chunk_id, "bridge_chunk_id"),
                )
            if self.bridge_basin_id is not None:
                object.__setattr__(
                    self,
                    "bridge_basin_id",
                    validate_identifier(self.bridge_basin_id, "bridge_basin_id"),
                )


@dataclass(frozen=True)
class SupportCalibrationScenario:
    """Immutable support calibration split, held-out split, and cross-graph transfer topology."""

    primary_graph: TopicGraph
    transfer_graph: TopicGraph
    embedder: DeterministicEmbedder
    initial_params: AdapterParameters
    calibration_examples: tuple[CalibrationExample, ...]
    calibration_query_texts: tuple[str, ...]
    heldout_queries: tuple[SupportEvalQuery, ...]
    transfer_queries: tuple[SupportEvalQuery, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.primary_graph, TopicGraph):
            raise ValueError("primary_graph must be a TopicGraph instance.")
        if not isinstance(self.transfer_graph, TopicGraph):
            raise ValueError("transfer_graph must be a TopicGraph instance.")
        if not isinstance(self.embedder, DeterministicEmbedder):
            raise ValueError("embedder must be a DeterministicEmbedder instance.")
        if not isinstance(self.initial_params, AdapterParameters):
            raise ValueError("initial_params must be an AdapterParameters instance.")
        if self.primary_graph.num_basins == 0 or self.primary_graph.num_chunks == 0:
            raise ValueError("primary_graph must contain basins and chunks.")
        if self.transfer_graph.num_basins == 0 or self.transfer_graph.num_chunks == 0:
            raise ValueError("transfer_graph must contain basins and chunks.")
        if self.primary_graph.dim != self.embedder.dim or self.transfer_graph.dim != self.embedder.dim:
            raise ValueError("primary_graph, transfer_graph, and embedder dimensions must match.")

        if isinstance(self.calibration_examples, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.calibration_examples, Sequence
        ):
            raise ValueError("calibration_examples must be a non-empty sequence.")
        cal_ex = tuple(self.calibration_examples)
        if not cal_ex:
            raise ValueError("calibration_examples cannot be empty.")
        for idx, ex in enumerate(cal_ex):
            if not isinstance(ex, CalibrationExample):
                raise ValueError(f"calibration_examples[{idx}] must be a CalibrationExample.")
            if len(ex.query_embedding) != self.primary_graph.dim:
                raise ValueError(
                    f"calibration_examples[{idx}].query_embedding dimension "
                    f"({len(ex.query_embedding)}) must match primary_graph.dim "
                    f"({self.primary_graph.dim})."
                )
        object.__setattr__(self, "calibration_examples", cal_ex)

        if isinstance(self.calibration_query_texts, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.calibration_query_texts, Sequence
        ):
            raise ValueError("calibration_query_texts must be a sequence of strings.")
        cal_texts = tuple(
            validate_identifier(txt, f"calibration_query_texts[{idx}]")
            for idx, txt in enumerate(self.calibration_query_texts)
        )
        if len(cal_texts) != len(cal_ex):
            raise ValueError(
                "calibration_query_texts must have the same length as calibration_examples."
            )
        object.__setattr__(self, "calibration_query_texts", cal_texts)

        for field_name, graph_ref in (
            ("heldout_queries", self.primary_graph),
            ("transfer_queries", self.transfer_graph),
        ):
            raw_qs = getattr(self, field_name)
            if isinstance(raw_qs, (str, bytes, bytearray, Mapping)) or not isinstance(
                raw_qs, Sequence
            ):
                raise ValueError(f"{field_name} must be a non-empty sequence of SupportEvalQuery.")
            q_tuple = tuple(raw_qs)
            if not q_tuple:
                raise ValueError(f"{field_name} cannot be empty.")
            seen_ids: set[str] = set()
            known_chunks = {c.chunk_id for c in graph_ref.chunks}
            known_basins = {b.basin_id for b in graph_ref.basins}
            for idx, qspec in enumerate(q_tuple):
                if not isinstance(qspec, SupportEvalQuery):
                    raise ValueError(f"{field_name}[{idx}] must be a SupportEvalQuery.")
                if qspec.query_id in seen_ids:
                    raise ValueError(f"Duplicate query_id {qspec.query_id!r} in {field_name}.")
                seen_ids.add(qspec.query_id)
                for cid in qspec.gold_chunk_ids:
                    if cid not in known_chunks:
                        raise ValueError(f"Unknown gold chunk_id {cid!r} in {field_name}.")
                if qspec.bridge_chunk_id is not None and qspec.bridge_chunk_id not in known_chunks:
                    raise ValueError(
                        f"Unknown bridge_chunk_id {qspec.bridge_chunk_id!r} in {field_name}."
                    )
                if qspec.bridge_basin_id is not None and qspec.bridge_basin_id not in known_basins:
                    raise ValueError(
                        f"Unknown bridge_basin_id {qspec.bridge_basin_id!r} in {field_name}."
                    )
            object.__setattr__(self, field_name, q_tuple)

        # Enforce strict train/held-out disjointness: zero overlap in normalized query text,
        # gold chunks, or ANY basin owning a held-out gold/bridge chunk vs. calibration basins.
        cal_text_norm = {" ".join(t.split()).lower() for t in cal_texts}
        cal_gold_chunks: set[str] = set()
        cal_gold_basins: set[str] = set()
        for ex in cal_ex:
            for cid in ex.gold_chunk_ids:
                if cid not in {c.chunk_id for c in self.primary_graph.chunks}:
                    raise ValueError(f"Calibration gold chunk_id {cid!r} not in primary_graph.")
                cal_gold_chunks.add(cid)
                for b_idx in self.primary_graph.source_basin_indices(cid):
                    cal_gold_basins.add(self.primary_graph.basins[b_idx].basin_id)

        for qspec in self.heldout_queries:
            if " ".join(qspec.query.split()).lower() in cal_text_norm:
                raise ValueError(
                    f"Data leakage: held-out query {qspec.query_id!r} duplicates a calibration query."
                )
            overlap_chunks = set(qspec.gold_chunk_ids) & cal_gold_chunks
            if overlap_chunks:
                raise ValueError(
                    f"Data leakage: held-out query {qspec.query_id!r} overlaps calibration "
                    f"gold chunks {sorted(overlap_chunks)}."
                )
            heldout_basins: set[str] = set()
            for cid in qspec.gold_chunk_ids:
                for b_idx in self.primary_graph.source_basin_indices(cid):
                    heldout_basins.add(self.primary_graph.basins[b_idx].basin_id)
            if qspec.bridge_chunk_id is not None:
                for b_idx in self.primary_graph.source_basin_indices(qspec.bridge_chunk_id):
                    heldout_basins.add(self.primary_graph.basins[b_idx].basin_id)
            if qspec.bridge_basin_id is not None:
                heldout_basins.add(qspec.bridge_basin_id)
            overlap_basins = heldout_basins & cal_gold_basins
            if overlap_basins:
                raise ValueError(
                    f"Data leakage: held-out query {qspec.query_id!r} targets calibration "
                    f"basin(s) {sorted(overlap_basins)}."
                )

        # Verify transfer graph has disjoint basin IDs and chunk IDs from primary graph.
        primary_basins = {b.basin_id for b in self.primary_graph.basins}
        transfer_basins = {b.basin_id for b in self.transfer_graph.basins}
        shared_basins = primary_basins & transfer_basins
        if shared_basins:
            raise ValueError(
                f"Transfer graph must be disjoint from primary graph, shared basins: "
                f"{sorted(shared_basins)}."
            )
        primary_chunks = {c.chunk_id for c in self.primary_graph.chunks}
        transfer_chunks = {c.chunk_id for c in self.transfer_graph.chunks}
        shared_chunks = primary_chunks & transfer_chunks
        if shared_chunks:
            raise ValueError(
                f"Transfer graph must be disjoint from primary graph, shared chunks: "
                f"{sorted(shared_chunks)}."
            )


def build_miscalibrated_initial_params() -> AdapterParameters:
    """Return a cold-start adapter that under-weights associative graph links relative to cue logits."""
    return AdapterParameters(
        w_reliability=(0.80, 0.35, 1.00, 0.15, 0.10, 0.20),
        w_sem_gain=(0.25, 0.15, 0.30, 0.45, 0.00, -0.50),
        w_assoc_gain=(0.10, 0.10, 0.20, 0.00, 0.20, -0.50),
        w_threshold=(-1.10, -0.45, -0.15, 0.05, -0.05, 0.25),
        raw_eta_sem=-2.8,
        raw_eta_assoc=-2.0,
        raw_beta=1.5,
        theta_scale=1.90,
    )


def build_support_calibration_scenario(
    *,
    dim: int = 64,
    include_transfer_edges: bool = True,
) -> SupportCalibrationScenario:
    """Build primary (train + held-out) and independent transfer support memory graphs."""
    dim = _validate_int_bound(dim, "dim", 2)
    if not isinstance(include_transfer_edges, bool):
        raise ValueError("include_transfer_edges must be a boolean.")

    embedder = DeterministicEmbedder(dim=dim)

    def _chk(cid: str, bid: str, text: str, meta: dict[str, Any] | None = None) -> Chunk:
        return Chunk(
            chunk_id=cid,
            basin_id=bid,
            text=text,
            embedding=embedder.embed(text),
            metadata=meta or {},
        )

    # ---------------- PRIMARY GRAPH (8 basins) ----------------
    # Cluster A (CALIBRATION TRAINING ONLY): Mobile push-notification delivery stall -> APNs cert
    t_b1 = "sup_train_push_ticket"
    basin_t1 = TopicBasin(
        basin_id=t_b1,
        summary=(
            "Enterprise mobile push delivery alerts stopped arriving for iOS field agents "
            "during shift dispatch under case-801."
        ),
        embedding=embedder.embed(
            "Enterprise mobile push delivery alerts stopped arriving for iOS field agents "
            "during shift dispatch under case-801."
        ),
        chunks=(
            _chk(
                "chk_train_push_symptom",
                t_b1,
                "Enterprise mobile push delivery alerts stopped arriving for iOS field "
                "agents during morning shift dispatch under case-801.",
                {"session_id": "tkt_801"},
            ),
            _chk(
                "chk_train_push_triage",
                t_b1,
                "Tier-1 dispatch triage confirmed Android Firebase delivery remained healthy "
                "while iOS field alerts queued silently.",
                {"session_id": "tkt_801"},
            ),
        ),
        confidence=0.94,
        metadata={"session_id": "tkt_801", "entities": ["case-801", "dispatch-mobile"]},
    )

    t_b2 = "sup_train_apns_advisory"
    basin_t2 = TopicBasin(
        basin_id=t_b2,
        summary=(
            "L3 certificate bulletin: expired HTTP/2 token-signing .p8 credential rotated "
            "and stale persistent gateway sockets drained."
        ),
        embedding=embedder.embed(
            "L3 certificate bulletin: expired HTTP/2 token-signing .p8 credential rotated "
            "and stale persistent gateway sockets drained."
        ),
        chunks=(
            _chk(
                "chk_train_apns_rootcause",
                t_b2,
                "L3 certificate bulletin isolated rejected HTTP/2 bearer JWT signatures from "
                "an expired .p8 signing key; rotating the key pair and draining persistent "
                "gateway sockets restored throughput.",
                {"session_id": "tkt_802"},
            ),
            _chk(
                "chk_train_apns_verify",
                t_b2,
                "Post-rotation probe verified 200 OK gateway acknowledgements across all "
                "worker shards.",
                {"session_id": "tkt_802"},
            ),
        ),
        confidence=0.96,
        metadata={
            "session_id": "tkt_802",
            "prev_session": "tkt_801",
            "entities": ["case-801", "http2-gateway"],
        },
    )

    # Cluster B (HELD-OUT EVALUATION ONLY): Bulk CSV report export timeouts -> Read-replica vacuum
    h_b1 = "sup_heldout_export_ticket"
    basin_h1 = TopicBasin(
        basin_id=h_b1,
        summary=(
            "Enterprise billing portal bulk CSV report export downloads timed out after "
            "30 seconds for finance analysts under case-914."
        ),
        embedding=embedder.embed(
            "Enterprise billing portal bulk CSV report export downloads timed out after "
            "30 seconds for finance analysts under case-914."
        ),
        chunks=(
            _chk(
                "chk_heldout_export_symptom",
                h_b1,
                "Enterprise billing portal bulk CSV report export downloads timed out after "
                "30 seconds for finance analysts closing month-end ledgers under case-914.",
                {"session_id": "tkt_914"},
            ),
            _chk(
                "chk_heldout_export_triage",
                h_b1,
                "Tier-1 support reproduced 504 gateway timeout on large month-end export "
                "downloads while single-invoice lookups succeeded.",
                {"session_id": "tkt_914"},
            ),
        ),
        confidence=0.94,
        metadata={"session_id": "tkt_914", "entities": ["case-914", "billing-portal"]},
    )

    h_b2 = "sup_heldout_replica_advisory"
    basin_h2 = TopicBasin(
        basin_id=h_b2,
        summary=(
            "L3 storage engineering note: autovacuum freeze dead-tuple bloat on analytics "
            "standby fixed by reindexing partitioned journal tables and bumping work_mem."
        ),
        embedding=embedder.embed(
            "L3 storage engineering note: autovacuum freeze dead-tuple bloat on analytics "
            "standby fixed by reindexing partitioned journal tables and bumping work_mem."
        ),
        chunks=(
            _chk(
                "chk_heldout_replica_rootcause",
                h_b2,
                "L3 storage engineering isolated autovacuum freeze dead-tuple bloat on the "
                "analytics standby shard; concurrent REINDEX on partitioned journal tables "
                "and raising work_mem to 128MB cut scan latency by 94 percent.",
                {"session_id": "tkt_915"},
            ),
            _chk(
                "chk_heldout_replica_verify",
                h_b2,
                "Standby query planner reverted from sequential heap scans back to index-only "
                "scans after table maintenance completed.",
                {"session_id": "tkt_915"},
            ),
        ),
        confidence=0.96,
        metadata={
            "session_id": "tkt_915",
            "prev_session": "tkt_914",
            "entities": ["case-914", "analytics-standby"],
        },
    )

    # Distractor 1: Mimics Cluster A push alerts wording
    d_b1 = "sup_dist_push_preferences"
    basin_d1 = TopicBasin(
        basin_id=d_b1,
        summary=(
            "User settings guide for mobile push delivery alerts mute schedules and "
            "iOS quiet-hours banner preferences."
        ),
        embedding=embedder.embed(
            "User settings guide for mobile push delivery alerts mute schedules and "
            "iOS quiet-hours banner preferences."
        ),
        chunks=(
            _chk(
                "chk_dist_push_mute",
                d_b1,
                "Enterprise mobile push delivery alerts can be paused per shift via iOS "
                "quiet-hours notification preferences.",
                {"session_id": "kb_104"},
            ),
        ),
        confidence=0.80,
        metadata={"session_id": "kb_104", "entities": ["notification-ui"]},
    )

    # Distractor 2: Mimics Cluster B CSV export wording
    d_b2 = "sup_dist_csv_formatting"
    basin_d2 = TopicBasin(
        basin_id=d_b2,
        summary=(
            "Enterprise billing portal bulk CSV report export column delimiter formatting "
            "and Excel UTF-8 BOM download tips for finance analysts."
        ),
        embedding=embedder.embed(
            "Enterprise billing portal bulk CSV report export column delimiter formatting "
            "and Excel UTF-8 BOM download tips for finance analysts."
        ),
        chunks=(
            _chk(
                "chk_dist_csv_bom",
                d_b2,
                "Enterprise billing portal bulk CSV report export downloads include a UTF-8 "
                "BOM header so Excel preserves currency decimals for finance analysts.",
                {"session_id": "kb_219"},
            ),
            _chk(
                "chk_dist_csv_columns",
                d_b2,
                "Finance analysts can customize bulk CSV report export column order inside "
                "the billing portal report template drawer.",
                {"session_id": "kb_219"},
            ),
        ),
        confidence=0.82,
        metadata={"session_id": "kb_219", "entities": ["csv-template"]},
    )

    # Standalone Training Basin: API key scoping
    s_b1 = "sup_train_standalone_apikeys"
    basin_s1 = TopicBasin(
        basin_id=s_b1,
        summary=(
            "Workspace API bearer token scoping rules, read-only role grants, and "
            "automatic 90-day expiry reminders."
        ),
        embedding=embedder.embed(
            "Workspace API bearer token scoping rules, read-only role grants, and "
            "automatic 90-day expiry reminders."
        ),
        chunks=(
            _chk(
                "chk_train_apikey_scope",
                s_b1,
                "Workspace API bearer tokens enforce least-privilege read-only scopes and "
                "dispatch automated 90-day expiry rotation reminders.",
                {"session_id": "kb_305"},
            ),
        ),
        confidence=0.94,
        metadata={"session_id": "kb_305", "entities": ["api-tokens"]},
    )

    # Standalone Held-Out Basin: Seat proration policy (with sibling chunk to test intra-basin dense precision)
    s_b2 = "sup_heldout_standalone_seats"
    basin_s2 = TopicBasin(
        basin_id=s_b2,
        summary=(
            "Mid-cycle enterprise seat addition proration formula, annual true-up "
            "co-termination invoice reconciliation, and license transfer log retention."
        ),
        embedding=embedder.embed(
            "Mid-cycle enterprise seat addition proration formula, annual true-up "
            "co-termination invoice reconciliation, and license transfer log retention."
        ),
        chunks=(
            _chk(
                "chk_heldout_seat_proration",
                s_b2,
                "Mid-cycle enterprise seat additions are prorated daily to the primary "
                "annual contract co-termination date on the next true-up invoice.",
                {"session_id": "kb_412"},
            ),
            _chk(
                "chk_heldout_seat_transfer_log",
                s_b2,
                "Workspace admins reassigning idle seats between team members keep a "
                "30-day license transfer audit log inside the account settings tab.",
                {"session_id": "kb_412"},
            ),
        ),
        confidence=0.95,
        metadata={"session_id": "kb_412", "entities": ["seat-proration"]},
    )

    primary_graph = TopicGraph(
        (basin_t1, basin_t2, basin_h1, basin_h2, basin_d1, basin_d2, basin_s1, basin_s2),
        associative_edges=[(t_b1, t_b2, 2.0), (h_b1, h_b2, 2.0)],
    )

    # ---------------- DISJOINT TRANSFER GRAPH (5 basins) ----------------
    # Unseen tenant escalation: SSO login redirect loop -> Okta clock-skew / SAML cert pin
    x_b1 = "xfer_sso_login_ticket"
    x_meta1: dict[str, Any] = {"session_id": "x_tkt_501"}
    if include_transfer_edges:
        x_meta1["entities"] = ["case-501", "sso-login"]
    basin_x1 = TopicBasin(
        basin_id=x_b1,
        summary=(
            "Corporate SSO login portal trapped users in a continuous redirect loop "
            "after identity provider rollout under case-501."
        ),
        embedding=embedder.embed(
            "Corporate SSO login portal trapped users in a continuous redirect loop "
            "after identity provider rollout under case-501."
        ),
        chunks=(
            _chk(
                "chk_xfer_sso_symptom",
                x_b1,
                "Corporate SSO login portal trapped enterprise employees in a continuous "
                "browser redirect loop after Monday identity provider rollout under case-501.",
                {"session_id": "x_tkt_501"},
            ),
            _chk(
                "chk_xfer_sso_triage",
                x_b1,
                "Support confirmed clearing browser cookies did not stop the corporate SSO "
                "login redirect loop.",
                {"session_id": "x_tkt_501"},
            ),
        ),
        confidence=0.94,
        metadata=x_meta1,
    )

    x_b2 = "xfer_saml_cert_advisory"
    x_meta2: dict[str, Any] = {"session_id": "x_tkt_502"}
    if include_transfer_edges:
        x_meta2["prev_session"] = "x_tkt_501"
        x_meta2["entities"] = ["case-501", "saml-assertion"]
    basin_x2 = TopicBasin(
        basin_id=x_b2,
        summary=(
            "L3 identity engineering fix: pinned X.509 fingerprint mismatch rejecting "
            "signed XML assertions resolved by uploading secondary metadata bundle."
        ),
        embedding=embedder.embed(
            "L3 identity engineering fix: pinned X.509 fingerprint mismatch rejecting "
            "signed XML assertions resolved by uploading secondary metadata bundle."
        ),
        chunks=(
            _chk(
                "chk_xfer_saml_rootcause",
                x_b2,
                "L3 identity engineering traced assertion verification failures to a stale "
                "pinned X.509 thumbprint; uploading the dual-certificate XML metadata bundle "
                "and widening NTP clock-skew tolerance to 120 seconds eliminated loops.",
                {"session_id": "x_tkt_502"},
            ),
            _chk(
                "chk_xfer_saml_verify",
                x_b2,
                "Synthetic federated assertion verification passed across all regional "
                "authentication brokers.",
                {"session_id": "x_tkt_502"},
            ),
        ),
        confidence=0.97,
        metadata=x_meta2,
    )

    # Transfer Distractor: mimics SSO login redirect portal wording
    x_b3 = "xfer_dist_sso_branding"
    basin_x3 = TopicBasin(
        basin_id=x_b3,
        summary=(
            "Corporate SSO login portal custom logo upload, welcome banner CSS, and "
            "browser bookmark redirect guidance for enterprise employees."
        ),
        embedding=embedder.embed(
            "Corporate SSO login portal custom logo upload, welcome banner CSS, and "
            "browser bookmark redirect guidance for enterprise employees."
        ),
        chunks=(
            _chk(
                "chk_xfer_dist_branding",
                x_b3,
                "Corporate SSO login portal branding settings configure company logos and "
                "post-logout browser redirect URLs for enterprise employees.",
                {"session_id": "x_kb_11"},
            ),
            _chk(
                "chk_xfer_dist_bookmark",
                x_b3,
                "Enterprise employees should update saved browser bookmarks pointing to the "
                "legacy SSO login portal subdomain.",
                {"session_id": "x_kb_11"},
            ),
        ),
        confidence=0.81,
        metadata={"session_id": "x_kb_11", "entities": ["portal-branding"]},
    )

    # Transfer Standalone Basin: Sandbox data refresh schedule (with sibling chunk for intra-basin precision)
    x_b4 = "xfer_standalone_sandbox"
    basin_x4 = TopicBasin(
        basin_id=x_b4,
        summary=(
            "Staging sandbox database anonymized clone refresh cadence, 24-hour "
            "cooldown window between manual resets, and outbound webhook suppression."
        ),
        embedding=embedder.embed(
            "Staging sandbox database anonymized clone refresh cadence, 24-hour "
            "cooldown window between manual resets, and outbound webhook suppression."
        ),
        chunks=(
            _chk(
                "chk_xfer_sandbox_refresh",
                x_b4,
                "Staging sandbox environments refresh from anonymized production snapshots "
                "weekly with a 24-hour cooldown window between manual admin resets.",
                {"session_id": "x_kb_22"},
            ),
            _chk(
                "chk_xfer_sandbox_webhooks",
                x_b4,
                "Outbound customer email and billing webhooks are automatically sinkholed "
                "inside staging sandbox tenants to prevent accidental notifications.",
                {"session_id": "x_kb_22"},
            ),
        ),
        confidence=0.95,
        metadata={"session_id": "x_kb_22", "entities": ["sandbox-refresh"]},
    )

    # Transfer Background Basin: SCIM group sync rate limit
    x_b5 = "xfer_bg_scim_ratelimit"
    basin_x5 = TopicBasin(
        basin_id=x_b5,
        summary=(
            "Directory provisioning SCIM 2.0 patch endpoint throttling limit of 60 requests "
            "per minute with Retry-After headers."
        ),
        embedding=embedder.embed(
            "Directory provisioning SCIM 2.0 patch endpoint throttling limit of 60 requests "
            "per minute with Retry-After headers."
        ),
        chunks=(
            _chk(
                "chk_xfer_scim_limit",
                x_b5,
                "SCIM 2.0 directory provisioning endpoints enforce a 60 requests per minute "
                "quota and emit RFC-compliant Retry-After headers on 429 responses.",
                {"session_id": "x_kb_33"},
            ),
        ),
        confidence=0.92,
        metadata={"session_id": "x_kb_33", "entities": ["scim-quota"]},
    )

    xfer_edges = [(x_b1, x_b2, 2.0)] if include_transfer_edges else None
    transfer_graph = TopicGraph(
        (basin_x1, basin_x2, basin_x3, basin_x4, basin_x5),
        associative_edges=xfer_edges,
    )

    # Calibration training examples (Cluster A + Standalone A ONLY — strictly disjoint from Cluster B!)
    cal_q1 = (
        "Why did enterprise mobile push delivery alerts stop arriving for iOS field agents "
        "under case-801 and what L3 engineering fix restored delivery?"
    )
    cal_q2 = (
        "Tier-1 iOS push alert failure alongside rejected HTTP/2 JWT .p8 signing key "
        "rotation and persistent gateway socket drain"
    )
    cal_q3 = (
        "What least-privilege scoping rules and 90-day expiry reminders apply to workspace "
        "API bearer tokens?"
    )
    calibration_examples = (
        CalibrationExample(
            query_embedding=embedder.embed(cal_q1),
            gold_chunk_ids=("chk_train_push_symptom", "chk_train_apns_rootcause"),
            alpha=0.85,
            is_associative_query=True,
        ),
        CalibrationExample(
            query_embedding=embedder.embed(cal_q2),
            gold_chunk_ids=("chk_train_apns_rootcause",),
            alpha=0.80,
            is_associative_query=True,
        ),
        CalibrationExample(
            query_embedding=embedder.embed(cal_q3),
            gold_chunk_ids=("chk_train_apikey_scope",),
            alpha=0.75,
            is_associative_query=False,
        ),
    )

    # Held-out evaluation queries on primary_graph (Cluster B + Standalone B ONLY)
    heldout_queries = (
        SupportEvalQuery(
            query_id="q_heldout_export_timeout",
            query=(
                "Why did enterprise billing portal bulk CSV report export downloads time out "
                "after 30 seconds for finance analysts under case-914 and what backend action fixed it?"
            ),
            gold_chunk_ids=("chk_heldout_export_symptom", "chk_heldout_replica_rootcause"),
            query_type="associative",
            bridge_chunk_id="chk_heldout_replica_rootcause",
            bridge_basin_id=h_b2,
        ),
        SupportEvalQuery(
            query_id="q_heldout_standalone_seats",
            query=(
                "How are mid-cycle enterprise seat additions prorated to the annual contract "
                "co-termination true-up invoice?"
            ),
            gold_chunk_ids=("chk_heldout_seat_proration",),
            query_type="standalone",
        ),
    )

    # Cross-graph transfer evaluation queries on completely unseen transfer_graph
    transfer_queries = (
        SupportEvalQuery(
            query_id="q_xfer_sso_loop",
            query=(
                "Why did the corporate SSO login portal trap enterprise employees in a "
                "continuous browser redirect loop under case-501 and how was it resolved?"
            ),
            gold_chunk_ids=("chk_xfer_sso_symptom", "chk_xfer_saml_rootcause"),
            query_type="associative",
            bridge_chunk_id="chk_xfer_saml_rootcause",
            bridge_basin_id=x_b2,
        ),
        SupportEvalQuery(
            query_id="q_xfer_standalone_sandbox",
            query=(
                "How often do staging sandbox environments refresh from anonymized snapshots "
                "and what is the manual reset cooldown window?"
            ),
            gold_chunk_ids=("chk_xfer_sandbox_refresh",),
            query_type="standalone",
        ),
    )

    return SupportCalibrationScenario(
        primary_graph=primary_graph,
        transfer_graph=transfer_graph,
        embedder=embedder,
        initial_params=build_miscalibrated_initial_params(),
        calibration_examples=calibration_examples,
        calibration_query_texts=(cal_q1, cal_q2, cal_q3),
        heldout_queries=heldout_queries,
        transfer_queries=transfer_queries,
    )


def evaluate_support_query_set(
    graph: TopicGraph,
    embedder: DeterministicEmbedder,
    params: AdapterParameters,
    queries: Sequence[SupportEvalQuery],
    *,
    k_dr: int,
    k_basin: int,
    top_k: int,
    steps: int,
    tau_topic: float,
    tau_dense: float,
) -> dict[str, Any]:
    """Evaluate a support query split under fixed `AdapterParameters`.

    Note: Candidate dense pool size uses `max(k_dr, min(top_k, graph.num_chunks))`
    so dense-only Top-`k` baseline comparisons always have `eval_k` entries.
    """
    if not isinstance(graph, TopicGraph):
        raise ValueError("graph must be a TopicGraph instance.")
    if graph.num_basins == 0 or graph.num_chunks == 0:
        raise ValueError("graph must contain at least one basin and one chunk.")
    if not isinstance(embedder, DeterministicEmbedder):
        raise ValueError("embedder must be a DeterministicEmbedder instance.")
    if embedder.dim != graph.dim:
        raise ValueError(
            f"embedder.dim ({embedder.dim}) must match graph.dim ({graph.dim})."
        )
    if not isinstance(params, AdapterParameters):
        raise ValueError("params must be an AdapterParameters instance.")
    k_dr = _validate_int_bound(k_dr, "k_dr", 1)
    k_basin = _validate_int_bound(k_basin, "k_basin", 1)
    top_k = _validate_int_bound(top_k, "top_k", 1)
    steps = _validate_int_bound(steps, "steps", 0)
    tau_t = validate_finite_float(tau_topic, "tau_topic")
    if tau_t <= 0.0:
        raise ValueError(f"tau_topic must be > 0, got {tau_t}.")
    tau_d = validate_finite_float(tau_dense, "tau_dense")
    if tau_d <= 0.0:
        raise ValueError(f"tau_dense must be > 0, got {tau_d}.")

    if isinstance(queries, (str, bytes, bytearray, Mapping)) or not isinstance(queries, Sequence):
        raise ValueError("queries must be a non-empty sequence of SupportEvalQuery instances.")
    query_tuple = tuple(queries)
    if not query_tuple:
        raise ValueError("queries cannot be empty.")

    known_chunks = {c.chunk_id for c in graph.chunks}
    known_basins = {b.basin_id for b in graph.basins}
    for idx, qspec in enumerate(query_tuple):
        if not isinstance(qspec, SupportEvalQuery):
            raise ValueError(f"queries[{idx}] must be a SupportEvalQuery instance.")
        for cid in qspec.gold_chunk_ids:
            if cid not in known_chunks:
                raise ValueError(
                    f"Unknown gold chunk_id {cid!r} in queries[{idx}] ({qspec.query_id!r})."
                )
        if qspec.bridge_chunk_id is not None and qspec.bridge_chunk_id not in known_chunks:
            raise ValueError(
                f"Unknown bridge_chunk_id {qspec.bridge_chunk_id!r} in queries[{idx}]."
            )
        if qspec.bridge_basin_id is not None and qspec.bridge_basin_id not in known_basins:
            raise ValueError(
                f"Unknown bridge_basin_id {qspec.bridge_basin_id!r} in queries[{idx}]."
            )

    eval_k = min(top_k, graph.num_chunks)
    retriever = SparseDenseRetriever(
        graph,
        attractor=SparseAttractor(params=params, tau_topic=tau_t, steps=steps),
        embedder=embedder,
        k_dr=max(k_dr, eval_k),
        k_basin=k_basin,
        tau_dense=tau_d,
    )

    recalls: list[float] = []
    ndcgs: list[float] = []
    assoc_count = 0
    bridge_hits = 0
    bridge_posteriors: list[float] = []
    standalone_count = 0
    standalone_top1_hits = 0
    details: list[dict[str, Any]] = []

    for qspec in query_tuple:
        res = retriever.retrieve_text(qspec.query, top_k=None)
        fused_ids = [sc.chunk.chunk_id for sc in res.ranked_chunks[:eval_k]]
        dense_ids = [c.chunk_id for c in res.dense_only_topk[:eval_k]]
        rec = recall_at_k(fused_ids, qspec.gold_chunk_ids, eval_k)
        ndcg = ndcg_at_k(fused_ids, qspec.gold_chunk_ids, eval_k)
        recalls.append(rec)
        ndcgs.append(ndcg)

        post_map = res.attractor.posterior_dict()
        bridge_hit = False
        bridge_post = 0.0
        if qspec.query_type == "associative":
            assoc_count += 1
            assert qspec.bridge_chunk_id is not None and qspec.bridge_basin_id is not None
            bridge_hit = qspec.bridge_chunk_id in fused_ids
            if bridge_hit:
                bridge_hits += 1
            bridge_post = post_map[qspec.bridge_basin_id]
            bridge_posteriors.append(bridge_post)
        else:
            standalone_count += 1
            if fused_ids and fused_ids[0] in set(qspec.gold_chunk_ids):
                standalone_top1_hits += 1

        details.append(
            {
                "query_id": qspec.query_id,
                "query_type": qspec.query_type,
                "selected_basins": list(res.selected_basin_ids),
                "dense_topk_ids": dense_ids,
                "fused_topk_ids": fused_ids,
                "recall_at_k": round(rec, 6),
                "ndcg_at_k": round(ndcg, 6),
                "bridge_recovered": bridge_hit,
                "bridge_posterior": round(bridge_post, 6),
            }
        )

    n = float(len(query_tuple))
    return {
        "mean_recall_at_k": math.fsum(recalls) / n,
        "mean_ndcg_at_k": math.fsum(ndcgs) / n,
        "bridge_recovery_rate": float(bridge_hits) / float(assoc_count) if assoc_count > 0 else 0.0,
        "mean_bridge_posterior": (
            math.fsum(bridge_posteriors) / float(len(bridge_posteriors))
            if bridge_posteriors
            else 0.0
        ),
        "standalone_top1_accuracy": (
            float(standalone_top1_hits) / float(standalone_count)
            if standalone_count > 0
            else None
        ),
        "details": details,
    }


def run_adaptive_support_calibration(
    *,
    scenario: SupportCalibrationScenario | None = None,
    epochs: int = 20,
    learning_rate: float = 1.5,
    k_dr: int = 3,
    k_basin: int = 2,
    top_k: int = 3,
    steps: int = 3,
    tau_topic: float = 0.08,
    tau_dense: float = 0.05,
    dim: int = 64,
) -> dict[str, Any]:
    """Run offline D2S calibration on training tickets and measure held-out + cross-graph lift."""
    epochs = _validate_int_bound(epochs, "epochs", 1)
    k_dr = _validate_int_bound(k_dr, "k_dr", 1)
    k_basin = _validate_int_bound(k_basin, "k_basin", 1)
    top_k = _validate_int_bound(top_k, "top_k", 1)
    steps = _validate_int_bound(steps, "steps", 1)
    lr = validate_finite_float(learning_rate, "learning_rate")
    if lr <= 0.0:
        raise ValueError(f"learning_rate must be > 0, got {lr}.")
    tau_t = validate_finite_float(tau_topic, "tau_topic")
    if tau_t <= 0.0:
        raise ValueError(f"tau_topic must be > 0, got {tau_t}.")
    tau_d = validate_finite_float(tau_dense, "tau_dense")
    if tau_d <= 0.0:
        raise ValueError(f"tau_dense must be > 0, got {tau_d}.")

    if scenario is None:
        active_scenario = build_support_calibration_scenario(dim=dim)
    else:
        if not isinstance(scenario, SupportCalibrationScenario):
            raise ValueError("scenario must be a SupportCalibrationScenario instance or None.")
        active_scenario = scenario

    init_params = active_scenario.initial_params

    # 1. Pre-calibration baseline evaluation on disjoint held-out + unseen transfer graphs
    pre_heldout = evaluate_support_query_set(
        active_scenario.primary_graph,
        active_scenario.embedder,
        init_params,
        active_scenario.heldout_queries,
        k_dr=k_dr,
        k_basin=k_basin,
        top_k=top_k,
        steps=steps,
        tau_topic=tau_t,
        tau_dense=tau_d,
    )
    pre_transfer = evaluate_support_query_set(
        active_scenario.transfer_graph,
        active_scenario.embedder,
        init_params,
        active_scenario.transfer_queries,
        k_dr=k_dr,
        k_basin=k_basin,
        top_k=top_k,
        steps=steps,
        tau_topic=tau_t,
        tau_dense=tau_d,
    )

    # 2. Run offline Dense-to-Sparse calibration ONLY on training split
    trainer = SparseDenseRetriever(
        active_scenario.primary_graph,
        attractor=SparseAttractor(params=init_params, tau_topic=tau_t, steps=steps),
        embedder=active_scenario.embedder,
        k_dr=k_dr,
        k_basin=k_basin,
        tau_dense=tau_d,
    )
    cal_report = trainer.calibrate(
        active_scenario.calibration_examples,
        epochs=epochs,
        learning_rate=lr,
        steps=steps,
        tau_topic=tau_t,
        tau_dense=tau_d,
        k_dr=k_dr,
        k_basin=k_basin,
        use_uncertainty_weight=True,
    )
    cal_params = cal_report.calibrated_params

    # 3. Post-calibration evaluation on strictly disjoint held-out + unseen transfer graphs
    post_heldout = evaluate_support_query_set(
        active_scenario.primary_graph,
        active_scenario.embedder,
        cal_params,
        active_scenario.heldout_queries,
        k_dr=k_dr,
        k_basin=k_basin,
        top_k=top_k,
        steps=steps,
        tau_topic=tau_t,
        tau_dense=tau_d,
    )
    post_transfer = evaluate_support_query_set(
        active_scenario.transfer_graph,
        active_scenario.embedder,
        cal_params,
        active_scenario.transfer_queries,
        k_dr=k_dr,
        k_basin=k_basin,
        top_k=top_k,
        steps=steps,
        tau_topic=tau_t,
        tau_dense=tau_d,
    )

    kl_monotonic = all(
        nxt <= prev + 1e-12
        for prev, nxt in zip(cal_report.kl_history, cal_report.kl_history[1:])
    )
    flat_before = init_params.to_flat_vector()
    flat_after = cal_params.to_flat_vector()
    param_delta = l2_norm([a - b for a, b in zip(flat_after, flat_before)])

    pre_std_vals = [
        v
        for v in (pre_heldout["standalone_top1_accuracy"], pre_transfer["standalone_top1_accuracy"])
        if v is not None
    ]
    post_std_vals = [
        v
        for v in (
            post_heldout["standalone_top1_accuracy"],
            post_transfer["standalone_top1_accuracy"],
        )
        if v is not None
    ]
    standalone_before = (
        round(math.fsum(pre_std_vals) / float(len(pre_std_vals)), 6) if pre_std_vals else None
    )
    standalone_after = (
        round(math.fsum(post_std_vals) / float(len(post_std_vals)), 6) if post_std_vals else None
    )

    metrics = {
        "epochs_run": cal_report.epochs_run,
        "calibration_examples": len(active_scenario.calibration_examples),
        "initial_kl": round(cal_report.initial_kl, 6),
        "final_kl": round(cal_report.final_kl, 6),
        "kl_reduction": round(cal_report.initial_kl - cal_report.final_kl, 6),
        "kl_monotonic": kl_monotonic,
        "eta_assoc_before": round(init_params.eta_assoc, 6),
        "eta_assoc_after": round(cal_params.eta_assoc, 6),
        "param_l2_delta": round(param_delta, 6),
        "pre_cal_heldout_recall_at_k": round(pre_heldout["mean_recall_at_k"], 6),
        "post_cal_heldout_recall_at_k": round(post_heldout["mean_recall_at_k"], 6),
        "heldout_recall_gain": round(
            post_heldout["mean_recall_at_k"] - pre_heldout["mean_recall_at_k"], 6
        ),
        "pre_cal_heldout_ndcg_at_k": round(pre_heldout["mean_ndcg_at_k"], 6),
        "post_cal_heldout_ndcg_at_k": round(post_heldout["mean_ndcg_at_k"], 6),
        "pre_cal_heldout_bridge_rate": round(pre_heldout["bridge_recovery_rate"], 6),
        "post_cal_heldout_bridge_rate": round(post_heldout["bridge_recovery_rate"], 6),
        "pre_cal_transfer_recall_at_k": round(pre_transfer["mean_recall_at_k"], 6),
        "post_cal_transfer_recall_at_k": round(post_transfer["mean_recall_at_k"], 6),
        "transfer_recall_gain": round(
            post_transfer["mean_recall_at_k"] - pre_transfer["mean_recall_at_k"], 6
        ),
        "pre_cal_transfer_ndcg_at_k": round(pre_transfer["mean_ndcg_at_k"], 6),
        "post_cal_transfer_ndcg_at_k": round(post_transfer["mean_ndcg_at_k"], 6),
        "pre_cal_transfer_bridge_rate": round(pre_transfer["bridge_recovery_rate"], 6),
        "post_cal_transfer_bridge_rate": round(post_transfer["bridge_recovery_rate"], 6),
        "standalone_top1_before": standalone_before,
        "standalone_top1_after": standalone_after,
        "split_disjoint_verified": True,
    }

    return {
        "slug": USE_CASE_SLUG,
        "title": USE_CASE_TITLE,
        "summary": USE_CASE_SUMMARY,
        "metrics": metrics,
        "result": {
            "kl_history": [round(v, 6) for v in cal_report.kl_history],
            "heldout_before": pre_heldout["details"],
            "heldout_after": post_heldout["details"],
            "transfer_before": pre_transfer["details"],
            "transfer_after": post_transfer["details"],
        },
    }
