"""Use Case 1: Cross-Clause Enterprise Contract & Compliance Obligation Tracing.

Demonstrates dual semantic + episodic-metadata topic graphs, shared multi-basin
clause source normalization rho_i(c), recurrent Sparse Attractor settling across
negotiation chains, and standalone precision preservation on isolated clauses.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Mapping, Sequence

from sparse_dense_memory import (
    Chunk,
    DeterministicEmbedder,
    MemoryLLMAdapter,
    SparseAttractor,
    SparseDenseRetriever,
    TopicBasin,
    TopicGraph,
    ndcg_at_k,
    recall_at_k,
)
from sparse_dense_memory.models import validate_finite_float, validate_identifier

USE_CASE_SLUG = "contract_compliance_audit"
USE_CASE_TITLE = "Cross-Clause Enterprise Contract & Compliance Audit"
USE_CASE_SUMMARY = (
    "Traces multi-hop legal and compliance obligations across linked MSA, DPA, and "
    "indemnity negotiation basins with shared cross-referenced clauses while preserving "
    "exact single-hop precision on isolated policy terms."
)


def _validate_int_bound(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return value


@dataclass(frozen=True)
class ComplianceQuerySpec:
    """Single compliance audit query with ground-truth evidence expectations."""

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
                    "Associative ComplianceQuerySpec requires bridge_chunk_id and bridge_basin_id."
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
class ComplianceScenario:
    """Immutable enterprise contract memory graph and audit workload."""

    graph: TopicGraph
    embedder: DeterministicEmbedder
    queries: tuple[ComplianceQuerySpec, ...]
    shared_chunk_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.graph, TopicGraph):
            raise ValueError("graph must be a TopicGraph instance.")
        if not isinstance(self.embedder, DeterministicEmbedder):
            raise ValueError("embedder must be a DeterministicEmbedder instance.")
        if self.graph.num_basins == 0 or self.graph.num_chunks == 0:
            raise ValueError("ComplianceScenario requires a non-empty TopicGraph with chunks.")
        if self.graph.dim != self.embedder.dim:
            raise ValueError(
                f"embedder.dim ({self.embedder.dim}) must match graph.dim ({self.graph.dim})."
            )
        if isinstance(self.queries, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.queries, Sequence
        ):
            raise ValueError("queries must be a non-empty sequence of ComplianceQuerySpec.")
        q_tuple = tuple(self.queries)
        if not q_tuple:
            raise ValueError("queries cannot be empty.")
        seen_qids: set[str] = set()
        known_chunks = {c.chunk_id for c in self.graph.chunks}
        known_basins = {b.basin_id for b in self.graph.basins}
        for idx, qspec in enumerate(q_tuple):
            if not isinstance(qspec, ComplianceQuerySpec):
                raise ValueError(f"queries[{idx}] must be a ComplianceQuerySpec.")
            if qspec.query_id in seen_qids:
                raise ValueError(f"Duplicate query_id {qspec.query_id!r}.")
            seen_qids.add(qspec.query_id)
            for cid in qspec.gold_chunk_ids:
                if cid not in known_chunks:
                    raise ValueError(f"Unknown gold chunk_id {cid!r} in query {qspec.query_id!r}.")
            if qspec.bridge_chunk_id is not None and qspec.bridge_chunk_id not in known_chunks:
                raise ValueError(
                    f"Unknown bridge_chunk_id {qspec.bridge_chunk_id!r} in query {qspec.query_id!r}."
                )
            if qspec.bridge_basin_id is not None and qspec.bridge_basin_id not in known_basins:
                raise ValueError(
                    f"Unknown bridge_basin_id {qspec.bridge_basin_id!r} in query {qspec.query_id!r}."
                )
        object.__setattr__(self, "queries", q_tuple)
        if self.shared_chunk_id is not None:
            scid = validate_identifier(self.shared_chunk_id, "shared_chunk_id")
            if scid not in known_chunks:
                raise ValueError(f"Unknown shared_chunk_id {scid!r} not found in graph.")
            object.__setattr__(self, "shared_chunk_id", scid)


_EXTRA_DOMAINS = (
    ("facilities", "office lease badge visitor escort lobby security access schedule"),
    ("procurement", "hardware laptop refresh depot shipment warranty customs clearance"),
    ("travel", "corporate airfare hotel per-diem receipt reimbursement expense policy"),
    ("training", "annual workplace ergonomics ethics completion certificate roster"),
    ("brand", "trademark logo typography color palette partner co-marketing guideline"),
    ("insurance", "commercial general liability certificate renewal endorsement broker"),
)


def build_contract_compliance_scenario(
    *,
    dim: int = 64,
    extra_distractor_basins: int = 0,
    seed: int = 42,
) -> ComplianceScenario:
    """Construct the Meridian Health multi-document compliance memory graph."""
    dim = _validate_int_bound(dim, "dim", 2)
    extra_distractor_basins = _validate_int_bound(
        extra_distractor_basins, "extra_distractor_basins", 0
    )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")

    embedder = DeterministicEmbedder(dim=dim)

    def _chk(cid: str, bid: str, text: str, meta: dict[str, Any] | None = None) -> Chunk:
        return Chunk(
            chunk_id=cid,
            basin_id=bid,
            text=text,
            embedding=embedder.embed(text),
            metadata=meta or {},
        )

    # Shared cross-referenced escalation clause owned by both MSA Residency and DPA basins.
    shared_notice_text = (
        "Formal compliance notices under Amendment-42 must be delivered to the Meridian "
        "General Counsel desk and logged in the joint governance register."
    )
    chk_shared_notice = _chk(
        "chk_shared_governance_notice",
        "basin_msa_residency",
        shared_notice_text,
        {"session_id": "neg_2026_03_01", "clause_ref": "MSA-14.2/DPA-6.1"},
    )

    # Basin 1: Commercial MSA EU data residency rollout (matches commercial query lexically)
    b1_id = "basin_msa_residency"
    b1_chunks = (
        _chk(
            "chk_msa_residency_scope",
            b1_id,
            "Meridian Health EU data residency commercial rollout order form locks primary "
            "clinical workloads to Frankfurt zones under Amendment-42.",
            {"session_id": "neg_2026_03_01", "clause_ref": "MSA-9.1"},
        ),
        chk_shared_notice,
    )
    b1_summary = (
        "Meridian Health EU data residency commercial rollout order form and Frankfurt "
        "region commitment under Amendment-42."
    )
    basin_1 = TopicBasin(
        basin_id=b1_id,
        summary=b1_summary,
        embedding=embedder.embed(b1_summary),
        chunks=b1_chunks,
        confidence=0.95,
        metadata={
            "session_id": "neg_2026_03_01",
            "entities": ["meridian-health", "amendment-42"],
            "events": ["eu-residency-review"],
        },
    )

    # Basin 2: Legal DPA Art. 28 subprocessor notice & opt-out bridge (disjoint vocabulary)
    b2_id = "basin_dpa_subprocessor"
    b2_chunks = (
        _chk(
            "chk_dpa_art28_optout",
            b2_id,
            "Article 28 controller mandate requires 48-hour advance written disclosure before "
            "subprocessor onboarding; timely objection grants a 30-day fee-free exit with "
            "pro-rata fee refund.",
            {"session_id": "neg_2026_03_04", "clause_ref": "DPA-7.4"},
        ),
        chk_shared_notice,
    )
    b2_summary = (
        "Article 28 controller subprocessor onboarding disclosure window and 30-day "
        "objection termination with pro-rata fee refund."
    )
    basin_2 = TopicBasin(
        basin_id=b2_id,
        summary=b2_summary,
        embedding=embedder.embed(b2_summary),
        chunks=b2_chunks,
        confidence=0.96,
        metadata={
            "session_id": "neg_2026_03_04",
            "prev_session": "neg_2026_03_01",
            "entities": ["meridian-health", "amendment-42", "gdpr-art28"],
            "events": ["eu-residency-review"],
        },
    )

    # Basin 3: Commercial security breach SLA intake (matches breach query lexically)
    b3_id = "basin_sec_breach_sla"
    b3_chunks = (
        _chk(
            "chk_sec_breach_window",
            b3_id,
            "Meridian Health enterprise security breach SLA intake commits to 24-hour "
            "initial incident notification to the CISO hotline under Audit-77.",
            {"session_id": "neg_2026_04_10", "clause_ref": "SEC-3.2"},
        ),
        _chk(
            "chk_sec_evidence_log",
            b3_id,
            "Enterprise security breach SLA intake covers audit trail exports and webhook "
            "status bulletins during active triage.",
            {"session_id": "neg_2026_04_10", "clause_ref": "SEC-3.5"},
        ),
    )
    b3_summary = (
        "Meridian Health enterprise security breach SLA intake notification timeline "
        "and CISO hotline reporting under Audit-77."
    )
    basin_3 = TopicBasin(
        basin_id=b3_id,
        summary=b3_summary,
        embedding=embedder.embed(b3_summary),
        chunks=b3_chunks,
        confidence=0.94,
        metadata={
            "session_id": "neg_2026_04_10",
            "entities": ["meridian-health", "audit-77"],
            "events": ["audit-77-closure"],
        },
    )

    # Basin 4: Cyber indemnity super-cap addendum (bridge with legal phrasing, low lexical overlap)
    b4_id = "basin_indemnity_carveout"
    b4_chunks = (
        _chk(
            "chk_indemnity_supercap",
            b4_id,
            "Super-cap pecuniary liability ceiling rises to 3x annual subscription fees for "
            "unauthorized PHI disclosure, coupled with mandatory independent forensic "
            "preservation for 180 calendar days.",
            {"session_id": "neg_2026_04_12", "clause_ref": "IND-11.3"},
        ),
        _chk(
            "chk_indemnity_escrow",
            b4_id,
            "Remediation credit-monitoring expenses for affected beneficiaries count outside "
            "ordinary consequential-damages exclusions.",
            {"session_id": "neg_2026_04_12", "clause_ref": "IND-11.6"},
        ),
    )
    b4_summary = (
        "Super-cap pecuniary liability ceiling of 3x annual fees for unauthorized PHI "
        "disclosure and 180-day independent forensic preservation."
    )
    basin_4 = TopicBasin(
        basin_id=b4_id,
        summary=b4_summary,
        embedding=embedder.embed(b4_summary),
        chunks=b4_chunks,
        confidence=0.95,
        metadata={
            "session_id": "neg_2026_04_12",
            "prev_session": "neg_2026_04_10",
            "entities": ["meridian-health", "audit-77", "indemnity-cap"],
            "events": ["audit-77-closure"],
        },
    )

    # Basin 5: Lexical distractor #1 (mimics EU data residency commercial rollout wording)
    b5_id = "basin_distractor_eu_marketing"
    b5_chunks = (
        _chk(
            "chk_dist_eu_cookies",
            b5_id,
            "Meridian Health EU data residency commercial rollout brochure requires localized "
            "cookie consent banners and German website translations.",
            {"session_id": "neg_2025_11_02", "clause_ref": "MKT-2.1"},
        ),
        _chk(
            "chk_dist_eu_press",
            b5_id,
            "Commercial rollout order form press-release approval for Meridian Health EU "
            "regional launch requires five business days review.",
            {"session_id": "neg_2025_11_02", "clause_ref": "MKT-2.4"},
        ),
    )
    b5_summary = (
        "Meridian Health EU data residency commercial rollout marketing brochure, "
        "localized cookie banners, and launch press approval."
    )
    basin_5 = TopicBasin(
        basin_id=b5_id,
        summary=b5_summary,
        embedding=embedder.embed(b5_summary),
        chunks=b5_chunks,
        confidence=0.84,
        metadata={
            "session_id": "neg_2025_11_02",
            "entities": ["marketing-portal", "cookie-banner"],
        },
    )

    # Basin 6: Lexical distractor #2 (mimics enterprise security breach SLA intake wording)
    b6_id = "basin_distractor_uptime_sla"
    b6_chunks = (
        _chk(
            "chk_dist_uptime_credits",
            b6_id,
            "Meridian Health enterprise security SLA intake summary grants 10 percent monthly "
            "uptime service credits if scheduled maintenance exceeds 99.9 percent target.",
            {"session_id": "neg_2025_09_18", "clause_ref": "SLA-4.1"},
        ),
        _chk(
            "chk_dist_sla_quarterly",
            b6_id,
            "Quarterly enterprise SLA intake scorecards summarize API availability and "
            "planned maintenance windows for Meridian Health.",
            {"session_id": "neg_2025_09_18", "clause_ref": "SLA-4.3"},
        ),
    )
    b6_summary = (
        "Meridian Health enterprise SLA intake uptime service credits and quarterly "
        "planned maintenance availability scorecards."
    )
    basin_6 = TopicBasin(
        basin_id=b6_id,
        summary=b6_summary,
        embedding=embedder.embed(b6_summary),
        chunks=b6_chunks,
        confidence=0.85,
        metadata={
            "session_id": "neg_2025_09_18",
            "entities": ["uptime-sla", "maintenance-window"],
        },
    )

    # Basin 7: Isolated standalone policy basin (zero associative links, 2 sibling chunks for intra-basin precision)
    b7_id = "basin_standalone_billing"
    b7_chunks = (
        _chk(
            "chk_billing_net45",
            b7_id,
            "Undisputed invoices are payable Net-45 via ACH wire remittance; late balances "
            "accrue simple interest capped at 1.0 percent monthly.",
            {"session_id": "neg_2025_06_01", "clause_ref": "FIN-5.1"},
        ),
        _chk(
            "chk_billing_po_format",
            b7_id,
            "Annual renewal purchase orders must reference the Meridian vendor cost-center "
            "code on the billing portal cover sheet.",
            {"session_id": "neg_2025_06_01", "clause_ref": "FIN-5.4"},
        ),
    )
    b7_summary = (
        "Net-45 ACH wire invoice payment schedule and 1.0 percent monthly late-balance "
        "interest cap."
    )
    basin_7 = TopicBasin(
        basin_id=b7_id,
        summary=b7_summary,
        embedding=embedder.embed(b7_summary),
        chunks=b7_chunks,
        confidence=0.92,
        metadata={
            "session_id": "neg_2025_06_01",
            "entities": ["accounts-payable", "ach-wire"],
        },
    )

    # Basin 8: Isolated standalone archival basin (zero associative links)
    b8_id = "basin_standalone_worm_archive"
    b8_chunks = (
        _chk(
            "chk_archive_worm",
            b8_id,
            "Immutable WORM ledger snapshots are retained for seven years under sovereign "
            "cold-vault custody followed by NIST 800-88 cryptographic erasure attestation.",
            {"session_id": "neg_2025_07_14", "clause_ref": "ARC-8.2"},
        ),
    )
    b8_summary = (
        "Immutable WORM ledger snapshots seven-year sovereign cold-vault retention "
        "policy and NIST 800-88 cryptographic erasure attestation."
    )
    basin_8 = TopicBasin(
        basin_id=b8_id,
        summary=b8_summary,
        embedding=embedder.embed(b8_summary),
        chunks=b8_chunks,
        confidence=0.95,
        metadata={
            "session_id": "neg_2025_07_14",
            "entities": ["worm-vault", "nist-800-88"],
        },
    )

    basins: list[TopicBasin] = [
        basin_1,
        basin_2,
        basin_3,
        basin_4,
        basin_5,
        basin_6,
        basin_7,
        basin_8,
    ]

    if extra_distractor_basins > 0:
        rng = random.Random(seed)
        for idx in range(extra_distractor_basins):
            domain_tag, vocab = _EXTRA_DOMAINS[idx % len(_EXTRA_DOMAINS)]
            words = vocab.split()
            rng.shuffle(words)
            bid = f"basin_archive_{idx:03d}"
            cid = f"chk_archive_{idx:03d}"
            text = (
                f"Archived schedule {idx:03d} ({domain_tag}) documents routine "
                f"{' '.join(words[:6])} compliance filing for subsidiary unit {idx + 10}."
            )
            basins.append(
                TopicBasin(
                    basin_id=bid,
                    summary=text,
                    embedding=embedder.embed(text),
                    chunks=(_chk(cid, bid, text, {"session_id": f"arch_{idx:03d}"}),),
                    confidence=0.80,
                    metadata={
                        "session_id": f"arch_{idx:03d}",
                        "entities": [f"arch-entity-{idx:03d}"],
                    },
                )
            )

    graph = TopicGraph(basins)

    queries = (
        ComplianceQuerySpec(
            query_id="q_eu_residency_optout",
            query=(
                "Under the Meridian Health EU data residency commercial rollout order form, "
                "what advance subprocessor disclosure and termination rights apply?"
            ),
            gold_chunk_ids=("chk_msa_residency_scope", "chk_dpa_art28_optout"),
            query_type="associative",
            bridge_chunk_id="chk_dpa_art28_optout",
            bridge_basin_id=b2_id,
        ),
        ComplianceQuerySpec(
            query_id="q_breach_liability_cap",
            query=(
                "For Meridian Health enterprise security breach SLA intake obligations under "
                "Audit-77, what monetary exposure ceiling and post-incident evidence retention apply?"
            ),
            gold_chunk_ids=("chk_sec_breach_window", "chk_indemnity_supercap"),
            query_type="associative",
            bridge_chunk_id="chk_indemnity_supercap",
            bridge_basin_id=b4_id,
        ),
        ComplianceQuerySpec(
            query_id="q_standalone_billing",
            query=(
                "What are the Net-45 ACH wire invoice payment schedule and monthly "
                "late-balance interest cap terms?"
            ),
            gold_chunk_ids=("chk_billing_net45",),
            query_type="standalone",
        ),
        ComplianceQuerySpec(
            query_id="q_standalone_worm",
            query=(
                "What is the seven-year sovereign cold-vault retention schedule for immutable "
                "WORM ledger snapshots and NIST 800-88 cryptographic erasure attestation?"
            ),
            gold_chunk_ids=("chk_archive_worm",),
            query_type="standalone",
        ),
    )

    return ComplianceScenario(
        graph=graph,
        embedder=embedder,
        queries=queries,
        shared_chunk_id=chk_shared_notice.chunk_id,
    )


def run_contract_compliance_audit(
    *,
    scenario: ComplianceScenario | None = None,
    k_dr: int = 3,
    k_basin: int = 2,
    top_k: int = 3,
    steps: int = 3,
    tau_topic: float = 0.08,
    tau_dense: float = 0.05,
    dim: int = 64,
    extra_distractor_basins: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run cross-clause contract obligation tracing and compare Dense vs. Sparse-Dense retrieval."""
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

    if scenario is None:
        active_scenario = build_contract_compliance_scenario(
            dim=dim,
            extra_distractor_basins=extra_distractor_basins,
            seed=seed,
        )
    else:
        if not isinstance(scenario, ComplianceScenario):
            raise ValueError("scenario must be a ComplianceScenario instance or None.")
        active_scenario = scenario

    graph = active_scenario.graph
    attractor = SparseAttractor(tau_topic=tau_t, steps=steps)
    retriever = SparseDenseRetriever(
        graph,
        attractor=attractor,
        embedder=active_scenario.embedder,
        k_dr=k_dr,
        k_basin=k_basin,
        tau_dense=tau_d,
    )
    llm = MemoryLLMAdapter(force_offline=True)

    eval_k = min(top_k, graph.num_chunks)
    dense_recalls: list[float] = []
    fused_recalls: list[float] = []
    dense_ndcgs: list[float] = []
    fused_ndcgs: list[float] = []

    assoc_count = 0
    assoc_dense_bridge_hits = 0
    assoc_fused_bridge_hits = 0
    assoc_posterior_gains: list[float] = []

    standalone_count = 0
    standalone_top1_hits = 0

    audit_records: list[dict[str, Any]] = []
    for qspec in active_scenario.queries:
        res = retriever.retrieve_text(qspec.query, k_dr=max(k_dr, eval_k), k_basin=k_basin, top_k=None)
        dense_ids = [c.chunk_id for c in res.dense_only_topk[:eval_k]]
        fused_ids = [sc.chunk.chunk_id for sc in res.ranked_chunks[:eval_k]]

        d_rec = recall_at_k(dense_ids, qspec.gold_chunk_ids, eval_k)
        f_rec = recall_at_k(fused_ids, qspec.gold_chunk_ids, eval_k)
        d_ndcg = ndcg_at_k(dense_ids, qspec.gold_chunk_ids, eval_k)
        f_ndcg = ndcg_at_k(fused_ids, qspec.gold_chunk_ids, eval_k)

        dense_recalls.append(d_rec)
        fused_recalls.append(f_rec)
        dense_ndcgs.append(d_ndcg)
        fused_ndcgs.append(f_ndcg)

        prior_map = dict(zip(res.attractor.basin_ids, res.attractor.initial_prior))
        post_map = res.attractor.posterior_dict()

        bridge_dense = False
        bridge_fused = False
        bridge_prior = 0.0
        bridge_post = 0.0

        if qspec.query_type == "associative":
            assoc_count += 1
            assert qspec.bridge_chunk_id is not None and qspec.bridge_basin_id is not None
            bridge_dense = qspec.bridge_chunk_id in dense_ids
            bridge_fused = qspec.bridge_chunk_id in fused_ids
            if bridge_dense:
                assoc_dense_bridge_hits += 1
            if bridge_fused:
                assoc_fused_bridge_hits += 1
            bridge_prior = prior_map[qspec.bridge_basin_id]
            bridge_post = post_map[qspec.bridge_basin_id]
            assoc_posterior_gains.append(bridge_post - bridge_prior)
        else:
            standalone_count += 1
            if fused_ids and fused_ids[0] in set(qspec.gold_chunk_ids):
                standalone_top1_hits += 1

        top_candidates = res.ranked_chunks[:eval_k]
        synth_candidates = top_candidates
        if res.selected_basin_ids and top_candidates:
            top_bid = res.selected_basin_ids[0]
            top_bidx = graph.basin_index(top_bid)
            if (
                graph.assoc_degrees[top_bidx] == 0.0
                and top_bid in top_candidates[0].source_basin_ids
            ):
                synth_candidates = (top_candidates[0],)

        synthesis = llm.synthesize_answer(
            qspec.query,
            synth_candidates,
            max_chunks=max(1, len(synth_candidates)),
        )

        audit_records.append(
            {
                "query_id": qspec.query_id,
                "query_type": qspec.query_type,
                "selected_basins": list(res.selected_basin_ids),
                "dense_topk_ids": dense_ids,
                "fused_topk_ids": fused_ids,
                "dense_recall_at_k": round(d_rec, 6),
                "fused_recall_at_k": round(f_rec, 6),
                "dense_ndcg_at_k": round(d_ndcg, 6),
                "fused_ndcg_at_k": round(f_ndcg, 6),
                "bridge_recovered_dense": bridge_dense,
                "bridge_recovered_fused": bridge_fused,
                "bridge_prior_prob": round(bridge_prior, 6),
                "bridge_posterior_prob": round(bridge_post, 6),
                "cited_chunk_ids": list(synthesis.cited_chunk_ids),
                "compliance_brief": synthesis.answer,
            }
        )

    shared_audit: dict[str, Any] = {
        "shared_chunk_id": active_scenario.shared_chunk_id,
        "source_basin_ids": [],
        "rho_weights": {},
        "rho_sum": 0.0,
    }
    if active_scenario.shared_chunk_id is not None:
        src_idxs = graph.source_basin_indices(active_scenario.shared_chunk_id)
        rho_map = {
            graph.basins[idx].basin_id: round(
                graph.source_weight(idx, active_scenario.shared_chunk_id), 6
            )
            for idx in src_idxs
        }
        shared_audit = {
            "shared_chunk_id": active_scenario.shared_chunk_id,
            "source_basin_ids": [graph.basins[idx].basin_id for idx in src_idxs],
            "rho_weights": rho_map,
            "rho_sum": round(
                math.fsum(
                    graph.source_weight(idx, active_scenario.shared_chunk_id) for idx in src_idxs
                ),
                6,
            ),
        }

    mean_dense_rec = math.fsum(dense_recalls) / float(len(dense_recalls))
    mean_fused_rec = math.fsum(fused_recalls) / float(len(fused_recalls))
    mean_dense_ndcg = math.fsum(dense_ndcgs) / float(len(dense_ndcgs))
    mean_fused_ndcg = math.fsum(fused_ndcgs) / float(len(fused_ndcgs))
    dense_bridge_rate = (
        float(assoc_dense_bridge_hits) / float(assoc_count) if assoc_count > 0 else 0.0
    )
    fused_bridge_rate = (
        float(assoc_fused_bridge_hits) / float(assoc_count) if assoc_count > 0 else 0.0
    )
    standalone_acc = (
        round(float(standalone_top1_hits) / float(standalone_count), 6)
        if standalone_count > 0
        else None
    )
    mean_post_gain = (
        math.fsum(assoc_posterior_gains) / float(len(assoc_posterior_gains))
        if assoc_posterior_gains
        else 0.0
    )

    metrics = {
        "num_basins": graph.num_basins,
        "num_chunks": graph.num_chunks,
        "eval_k": eval_k,
        "queries_evaluated": len(active_scenario.queries),
        "associative_queries": assoc_count,
        "standalone_queries": standalone_count,
        "dense_recall_at_k": round(mean_dense_rec, 6),
        "fused_recall_at_k": round(mean_fused_rec, 6),
        "recall_gain": round(mean_fused_rec - mean_dense_rec, 6),
        "dense_ndcg_at_k": round(mean_dense_ndcg, 6),
        "fused_ndcg_at_k": round(mean_fused_ndcg, 6),
        "ndcg_gain": round(mean_fused_ndcg - mean_dense_ndcg, 6),
        "dense_bridge_recovery_rate": round(dense_bridge_rate, 6),
        "fused_bridge_recovery_rate": round(fused_bridge_rate, 6),
        "standalone_top1_accuracy": standalone_acc,
        "mean_bridge_posterior_gain": round(mean_post_gain, 6),
        "shared_chunk_source_count": len(shared_audit["source_basin_ids"]),
    }

    return {
        "slug": USE_CASE_SLUG,
        "title": USE_CASE_TITLE,
        "summary": USE_CASE_SUMMARY,
        "metrics": metrics,
        "result": {
            "shared_clause_audit": shared_audit,
            "query_audits": audit_records,
        },
    }
