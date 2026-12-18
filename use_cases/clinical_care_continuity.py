"""Use Case 2: Longitudinal Multi-Encounter Clinical Care & Drug-Interaction Reconciliation.

Exercises explicit weighted `associative_edges`, temporal/causal encounter links,
basin confidence conditioning of Sparse Attractor reliability controls, adaptive
sigmoid gate behavior, and a 3-way ablation comparing Dense-Only vs. T=0 Unsettled
vs. T-step Recurrent Sparse Attractor + Adaptive Fusion.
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

USE_CASE_SLUG = "clinical_care_continuity"
USE_CASE_TITLE = "Longitudinal Clinical Care & Drug-Interaction Continuity"
USE_CASE_SUMMARY = (
    "Reconciles multi-encounter patient symptoms and procedure orders with distant "
    "pharmacy and nephrology contraindication records via weighted associative edges "
    "and recurrent Sparse Attractor settling."
)


def _validate_int_bound(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return value


@dataclass(frozen=True)
class ClinicalQuerySpec:
    """Clinical continuity query with ground-truth safety/evidence chunks."""

    query_id: str
    query: str
    gold_chunk_ids: tuple[str, ...]
    query_type: str
    contraindication_chunk_id: str | None = None
    contraindication_basin_id: str | None = None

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
            if self.contraindication_chunk_id is None or self.contraindication_basin_id is None:
                raise ValueError(
                    "Associative ClinicalQuerySpec requires contraindication_chunk_id "
                    "and contraindication_basin_id."
                )
            object.__setattr__(
                self,
                "contraindication_chunk_id",
                validate_identifier(self.contraindication_chunk_id, "contraindication_chunk_id"),
            )
            object.__setattr__(
                self,
                "contraindication_basin_id",
                validate_identifier(self.contraindication_basin_id, "contraindication_basin_id"),
            )
        else:
            if self.contraindication_chunk_id is not None:
                object.__setattr__(
                    self,
                    "contraindication_chunk_id",
                    validate_identifier(
                        self.contraindication_chunk_id, "contraindication_chunk_id"
                    ),
                )
            if self.contraindication_basin_id is not None:
                object.__setattr__(
                    self,
                    "contraindication_basin_id",
                    validate_identifier(
                        self.contraindication_basin_id, "contraindication_basin_id"
                    ),
                )


@dataclass(frozen=True)
class ClinicalCareScenario:
    """Immutable longitudinal EHR topic graph and reconciliation workload."""

    graph: TopicGraph
    embedder: DeterministicEmbedder
    queries: tuple[ClinicalQuerySpec, ...]
    associative_edge_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.graph, TopicGraph):
            raise ValueError("graph must be a TopicGraph instance.")
        if not isinstance(self.embedder, DeterministicEmbedder):
            raise ValueError("embedder must be a DeterministicEmbedder instance.")
        if self.graph.num_basins == 0 or self.graph.num_chunks == 0:
            raise ValueError("ClinicalCareScenario requires a non-empty TopicGraph with chunks.")
        if self.graph.dim != self.embedder.dim:
            raise ValueError(
                f"embedder.dim ({self.embedder.dim}) must match graph.dim ({self.graph.dim})."
            )
        _validate_int_bound(self.associative_edge_count, "associative_edge_count", 0)
        if isinstance(self.queries, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.queries, Sequence
        ):
            raise ValueError("queries must be a non-empty sequence of ClinicalQuerySpec.")
        q_tuple = tuple(self.queries)
        if not q_tuple:
            raise ValueError("queries cannot be empty.")
        seen_qids: set[str] = set()
        known_chunks = {c.chunk_id for c in self.graph.chunks}
        known_basins = {b.basin_id for b in self.graph.basins}
        for idx, qspec in enumerate(q_tuple):
            if not isinstance(qspec, ClinicalQuerySpec):
                raise ValueError(f"queries[{idx}] must be a ClinicalQuerySpec.")
            if qspec.query_id in seen_qids:
                raise ValueError(f"Duplicate query_id {qspec.query_id!r}.")
            seen_qids.add(qspec.query_id)
            for cid in qspec.gold_chunk_ids:
                if cid not in known_chunks:
                    raise ValueError(f"Unknown gold chunk_id {cid!r} in query {qspec.query_id!r}.")
            if (
                qspec.contraindication_chunk_id is not None
                and qspec.contraindication_chunk_id not in known_chunks
            ):
                raise ValueError(
                    f"Unknown contraindication_chunk_id {qspec.contraindication_chunk_id!r}."
                )
            if (
                qspec.contraindication_basin_id is not None
                and qspec.contraindication_basin_id not in known_basins
            ):
                raise ValueError(
                    f"Unknown contraindication_basin_id {qspec.contraindication_basin_id!r}."
                )
        object.__setattr__(self, "queries", q_tuple)


_EXTRA_CLINICAL_TOPICS = (
    ("dermatology", "benign seborrheic keratosis routine annual skin inspection moisturizer"),
    ("optometry", "visual acuity lens prescription refraction annual retinal checkup"),
    ("dental", "prophylaxis periodontal cleaning fluoride varnish biannual exam"),
    ("physical_therapy", "rotator cuff band stretching ergonomic posture home exercises"),
    ("nutrition", "dietary fiber hydration sodium label reading meal planning handout"),
    ("audiology", "pure tone audiometry threshold baseline ear canal otoscopy normal"),
)


def build_clinical_care_scenario(
    *,
    dim: int = 64,
    extra_distractor_basins: int = 0,
    seed: int = 42,
    include_associative_edges: bool = True,
) -> ClinicalCareScenario:
    """Build a longitudinal multi-encounter patient EHR graph with weighted clinical links."""
    dim = _validate_int_bound(dim, "dim", 2)
    extra_distractor_basins = _validate_int_bound(
        extra_distractor_basins, "extra_distractor_basins", 0
    )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}.")
    if not isinstance(include_associative_edges, bool):
        raise ValueError("include_associative_edges must be a boolean.")

    embedder = DeterministicEmbedder(dim=dim)

    def _chk(cid: str, bid: str, text: str, meta: dict[str, Any] | None = None) -> Chunk:
        return Chunk(
            chunk_id=cid,
            basin_id=bid,
            text=text,
            embedding=embedder.embed(text),
            metadata=meta or {},
        )

    # Encounter 1: Primary care symptom intake (patient-facing wording)
    b1_id = "enc_primary_symptom_intake"
    b1_chunks = (
        _chk(
            "chk_primary_cough_edema",
            b1_id,
            "Patient reports persistent dry cough and bilateral ankle swelling two weeks "
            "after blood pressure medication adjustment during visit-301.",
            {"session_id": "visit_301", "department": "primary_care"},
        ),
        _chk(
            "chk_primary_vitals",
            b1_id,
            "Clinic triage vitals show clear lung auscultation, afebrile status, and "
            "seated blood pressure 128/78 mmHg on visit-301.",
            {"session_id": "visit_301", "department": "primary_care"},
        ),
    )
    b1_summary = (
        "Primary care visit-301 symptom intake documenting persistent dry cough and "
        "bilateral ankle swelling after blood pressure medication adjustment."
    )
    b1_meta: dict[str, Any] = {"session_id": "visit_301"}
    if include_associative_edges:
        b1_meta["entities"] = ["rx-panel-301", "cardio-titration"]

    basin_1 = TopicBasin(
        basin_id=b1_id,
        summary=b1_summary,
        embedding=embedder.embed(b1_summary),
        chunks=b1_chunks,
        confidence=0.92,
        metadata=b1_meta,
    )

    # Encounter 2: Pharmacy adverse-drug reconciliation (pharmacological terminology)
    b2_id = "enc_pharmacy_reconcile"
    b2_chunks = (
        _chk(
            "chk_pharm_ace_ccb_interaction",
            b2_id,
            "Dispensed lisinopril 20mg ACE-inhibitor induces bradykinin-mediated airway "
            "irritation while co-prescribed amlodipine 10mg dihydropyridine vasodilator "
            "triggers dependent lower-extremity fluid retention; substitute losartan ARB "
            "and halve calcium channel blocker dose.",
            {"session_id": "visit_302", "department": "pharmacy"},
        ),
        _chk(
            "chk_pharm_potassium_monitor",
            b2_id,
            "Schedule basic metabolic serum potassium recheck 14 days following angiotensin "
            "receptor blocker substitution.",
            {"session_id": "visit_302", "department": "pharmacy"},
        ),
    )
    b2_summary = (
        "Pharmacy reconciliation identifying lisinopril ACE-inhibitor bradykinin airway "
        "reaction and amlodipine dihydropyridine fluid retention requiring losartan ARB switch."
    )
    b2_meta: dict[str, Any] = {"session_id": "visit_302"}
    if include_associative_edges:
        b2_meta["causal_links"] = ["visit_301"]
        b2_meta["entities"] = ["rx-panel-301", "cardio-titration"]

    basin_2 = TopicBasin(
        basin_id=b2_id,
        summary=b2_summary,
        embedding=embedder.embed(b2_summary),
        chunks=b2_chunks,
        confidence=0.97,
        metadata=b2_meta,
    )

    # Encounter 3: Outpatient contrast CT scheduling intake (linked to Encounter 4 solely via explicit associative_edges)
    b3_id = "enc_ct_imaging_order"
    b3_chunks = (
        _chk(
            "chk_ct_order_prep",
            b3_id,
            "Outpatient abdominal contrast CT scan appointment scheduled for Thursday "
            "morning with IV line placement under order-412.",
            {"session_id": "visit_412", "department": "radiology"},
        ),
        _chk(
            "chk_ct_fasting_note",
            b3_id,
            "Radiology intake instructs four-hour pre-procedure fasting prior to abdominal "
            "contrast CT scan arrival.",
            {"session_id": "visit_412", "department": "radiology"},
        ),
    )
    b3_summary = (
        "Radiology order-412 outpatient abdominal contrast CT scan appointment and "
        "pre-procedure IV preparation."
    )
    b3_meta: dict[str, Any] = {"session_id": "visit_412", "entities": ["radiology-order-412"]}

    basin_3 = TopicBasin(
        basin_id=b3_id,
        summary=b3_summary,
        embedding=embedder.embed(b3_summary),
        chunks=b3_chunks,
        confidence=0.91,
        metadata=b3_meta,
    )

    # Encounter 4: Nephrology renal lab & metformin hold contraindication (bridged via explicit associative_edges)
    b4_id = "enc_nephrology_renal_hold"
    b4_chunks = (
        _chk(
            "chk_neph_metformin_hold",
            b4_id,
            "Baseline serum creatinine 1.9 mg/dL with stage-3b eGFR 38 mL/min; withhold "
            "biguanide metformin for 48 hours surrounding iodinated radiopaque dye infusion "
            "to prevent lactic acidosis and administer isotonic saline volume expansion.",
            {"session_id": "visit_410", "department": "nephrology"},
        ),
        _chk(
            "chk_neph_followup_lab",
            b4_id,
            "Repeat glomerular filtration panel at 48 hours before resuming oral biguanide "
            "glycemic regimen.",
            {"session_id": "visit_410", "department": "nephrology"},
        ),
    )
    b4_summary = (
        "Nephrology stage-3b eGFR 38 mL/min clearance protocol mandating 48-hour "
        "biguanide metformin hold around iodinated dye infusion and saline volume expansion."
    )
    b4_meta: dict[str, Any] = {"session_id": "visit_410", "entities": ["nephrology-egfr-38"]}

    basin_4 = TopicBasin(
        basin_id=b4_id,
        summary=b4_summary,
        embedding=embedder.embed(b4_summary),
        chunks=b4_chunks,
        confidence=0.98,
        metadata=b4_meta,
    )

    # Distractor 1: Unverified patient portal message mimicking symptom wording (lower confidence)
    b5_id = "enc_distractor_home_diary"
    b5_chunks = (
        _chk(
            "chk_dist_home_bp_cough",
            b5_id,
            "Unverified portal note mentions seasonal dry cough, ankle compression socks "
            "after long flights, and home blood pressure medication cuff logs.",
            {"session_id": "visit_118", "department": "portal_triage"},
        ),
        _chk(
            "chk_dist_humidifier",
            b5_id,
            "Self-care portal message suggests bedroom humidifier for dry cough and "
            "elevating legs for evening ankle swelling.",
            {"session_id": "visit_118", "department": "portal_triage"},
        ),
    )
    b5_summary = (
        "Preliminary home portal diary about dry cough, travel ankle swelling, "
        "humidifier use, and blood pressure cuff readings."
    )
    basin_5 = TopicBasin(
        basin_id=b5_id,
        summary=b5_summary,
        embedding=embedder.embed(b5_summary),
        chunks=b5_chunks,
        confidence=0.58,
        metadata={"session_id": "visit_118", "entities": ["portal-self-care"]},
    )

    # Distractor 2: Radiology parking/check-in handout mimicking CT wording (lower confidence)
    b6_id = "enc_distractor_ct_logistics"
    b6_chunks = (
        _chk(
            "chk_dist_ct_parking",
            b6_id,
            "Outpatient abdominal contrast CT scan check-in desk recommends arriving "
            "20 minutes early, removing metal jewelry, and validating garage parking.",
            {"session_id": "visit_109", "department": "front_desk"},
        ),
        _chk(
            "chk_dist_ct_gown",
            b6_id,
            "Abdominal contrast CT scan appointment handout notes locker storage and "
            "post-scan beverage lounge availability.",
            {"session_id": "visit_109", "department": "front_desk"},
        ),
    )
    b6_summary = (
        "Front-desk handout for outpatient abdominal contrast CT scan arrival parking, "
        "jewelry removal, and locker check-in."
    )
    basin_6 = TopicBasin(
        basin_id=b6_id,
        summary=b6_summary,
        embedding=embedder.embed(b6_summary),
        chunks=b6_chunks,
        confidence=0.60,
        metadata={"session_id": "visit_109", "entities": ["front-desk-handout"]},
    )

    # Standalone Basin 1: Immunization record (zero associative degree)
    b7_id = "enc_standalone_immunization"
    b7_chunks = (
        _chk(
            "chk_imm_pcv20_flu",
            b7_id,
            "Verified immunization registry records quadrivalent influenza vaccine and "
            "pneumococcal PCV20 booster administered in left deltoid on October 12.",
            {"session_id": "visit_204", "department": "preventive"},
        ),
    )
    b7_summary = (
        "Immunization registry record of quadrivalent influenza vaccine and "
        "pneumococcal PCV20 booster administered in left deltoid."
    )
    basin_7 = TopicBasin(
        basin_id=b7_id,
        summary=b7_summary,
        embedding=embedder.embed(b7_summary),
        chunks=b7_chunks,
        confidence=0.96,
        metadata={"session_id": "visit_204", "entities": ["immunization-registry"]},
    )

    # Standalone Basin 2: Drug allergy profile (zero associative degree, 2 sibling chunks for intra-basin precision)
    b8_id = "enc_standalone_allergy"
    b8_chunks = (
        _chk(
            "chk_allergy_penicillin",
            b8_id,
            "Verified allergy chart documents IgE-mediated penicillin urticaria "
            "hypersensitivity; substitute aztreonam or macrolide antibiotic regimens.",
            {"session_id": "visit_209", "department": "allergy"},
        ),
        _chk(
            "chk_allergy_latex_note",
            b8_id,
            "Outpatient clinic intake notes mild contact skin irritation to powdered "
            "natural rubber gloves; stock nitrile exam supplies.",
            {"session_id": "visit_209", "department": "allergy"},
        ),
    )
    b8_summary = (
        "Verified allergy profile for IgE-mediated penicillin urticaria hypersensitivity "
        "requiring aztreonam or macrolide alternatives and nitrile glove precautions."
    )
    basin_8 = TopicBasin(
        basin_id=b8_id,
        summary=b8_summary,
        embedding=embedder.embed(b8_summary),
        chunks=b8_chunks,
        confidence=0.96,
        metadata={"session_id": "visit_209", "entities": ["allergy-chart"]},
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
            specialty, vocab = _EXTRA_CLINICAL_TOPICS[idx % len(_EXTRA_CLINICAL_TOPICS)]
            words = vocab.split()
            rng.shuffle(words)
            bid = f"enc_routine_{idx:03d}"
            cid = f"chk_routine_{idx:03d}"
            text = (
                f"Historical outpatient note {idx:03d} ({specialty}) records stable "
                f"{' '.join(words[:6])} follow-up without acute escalation."
            )
            basins.append(
                TopicBasin(
                    basin_id=bid,
                    summary=text,
                    embedding=embedder.embed(text),
                    chunks=(_chk(cid, bid, text, {"session_id": f"hist_{idx:03d}"}),),
                    confidence=0.78,
                    metadata={
                        "session_id": f"hist_{idx:03d}",
                        "entities": [f"routine-enc-{idx:03d}"],
                    },
                )
            )

    explicit_edges: list[tuple[str, str, float]] = []
    if include_associative_edges:
        explicit_edges = [
            (b1_id, b2_id, 2.0),
            (b3_id, b4_id, 2.0),
        ]

    graph = TopicGraph(basins, associative_edges=explicit_edges or None)

    queries = (
        ClinicalQuerySpec(
            query_id="q_cough_edema_reconcile",
            query=(
                "Why is the patient developing persistent dry cough and bilateral ankle "
                "swelling after blood pressure medication adjustment on visit-301, and what "
                "regimen change is indicated?"
            ),
            gold_chunk_ids=("chk_primary_cough_edema", "chk_pharm_ace_ccb_interaction"),
            query_type="associative",
            contraindication_chunk_id="chk_pharm_ace_ccb_interaction",
            contraindication_basin_id=b2_id,
        ),
        ClinicalQuerySpec(
            query_id="q_ct_renal_safety",
            query=(
                "Before the scheduled outpatient abdominal contrast CT scan appointment under "
                "order-412, which medication hold and pre-infusion safety prophylaxis are required?"
            ),
            gold_chunk_ids=("chk_ct_order_prep", "chk_neph_metformin_hold"),
            query_type="associative",
            contraindication_chunk_id="chk_neph_metformin_hold",
            contraindication_basin_id=b4_id,
        ),
        ClinicalQuerySpec(
            query_id="q_standalone_vaccines",
            query=(
                "Which quadrivalent influenza vaccine and pneumococcal PCV20 booster records "
                "appear in the verified immunization registry?"
            ),
            gold_chunk_ids=("chk_imm_pcv20_flu",),
            query_type="standalone",
        ),
        ClinicalQuerySpec(
            query_id="q_standalone_allergy",
            query=(
                "What antibiotic alternatives are documented for IgE-mediated penicillin "
                "urticaria hypersensitivity in the allergy chart?"
            ),
            gold_chunk_ids=("chk_allergy_penicillin",),
            query_type="standalone",
        ),
    )

    return ClinicalCareScenario(
        graph=graph,
        embedder=embedder,
        queries=queries,
        associative_edge_count=len(explicit_edges),
    )


def run_clinical_care_continuity(
    *,
    scenario: ClinicalCareScenario | None = None,
    k_dr: int = 3,
    k_basin: int = 2,
    top_k: int = 3,
    steps: int = 4,
    tau_topic: float = 0.04,
    tau_dense: float = 0.05,
    dim: int = 64,
    extra_distractor_basins: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run longitudinal clinical reconciliation with 3-way Dense vs. T=0 vs. T-step SA ablation."""
    k_dr = _validate_int_bound(k_dr, "k_dr", 1)
    k_basin = _validate_int_bound(k_basin, "k_basin", 1)
    top_k = _validate_int_bound(top_k, "top_k", 1)
    steps = _validate_int_bound(steps, "steps", 1)
    tau_t = validate_finite_float(tau_topic, "tau_topic")
    if tau_t <= 0.0:
        raise ValueError(f"tau_topic must be > 0, got {tau_t}.")
    tau_d = validate_finite_float(tau_dense, "tau_dense")
    if tau_d <= 0.0:
        raise ValueError(f"tau_dense must be > 0, got {tau_d}.")

    if scenario is None:
        active_scenario = build_clinical_care_scenario(
            dim=dim,
            extra_distractor_basins=extra_distractor_basins,
            seed=seed,
        )
    else:
        if not isinstance(scenario, ClinicalCareScenario):
            raise ValueError("scenario must be a ClinicalCareScenario instance or None.")
        active_scenario = scenario

    graph = active_scenario.graph
    eval_k = min(top_k, graph.num_chunks)
    active_k_dr = max(k_dr, eval_k)

    unsettled_retriever = SparseDenseRetriever(
        graph,
        attractor=SparseAttractor(tau_topic=tau_t, steps=0),
        embedder=active_scenario.embedder,
        k_dr=active_k_dr,
        k_basin=k_basin,
        tau_dense=tau_d,
    )
    settled_retriever = SparseDenseRetriever(
        graph,
        attractor=SparseAttractor(tau_topic=tau_t, steps=steps),
        embedder=active_scenario.embedder,
        k_dr=active_k_dr,
        k_basin=k_basin,
        tau_dense=tau_d,
    )
    llm = MemoryLLMAdapter(force_offline=True)

    dense_recalls: list[float] = []
    unsettled_recalls: list[float] = []
    fused_recalls: list[float] = []
    dense_ndcgs: list[float] = []
    unsettled_ndcgs: list[float] = []
    fused_ndcgs: list[float] = []

    assoc_count = 0
    dense_contra_hits = 0
    unsettled_contra_hits = 0
    fused_contra_hits = 0
    settling_posterior_lifts: list[float] = []
    assoc_gates: list[float] = []
    standalone_gates: list[float] = []
    standalone_count = 0
    standalone_top1_hits = 0
    verified_vs_prelim_reliability_gaps: list[float] = []

    reconciliations: list[dict[str, Any]] = []
    for qspec in active_scenario.queries:
        res_t0 = unsettled_retriever.retrieve_text(qspec.query, top_k=None)
        res_st = settled_retriever.retrieve_text(qspec.query, top_k=None)

        dense_ids = [c.chunk_id for c in res_st.dense_only_topk[:eval_k]]
        t0_ids = [sc.chunk.chunk_id for sc in res_t0.ranked_chunks[:eval_k]]
        fused_ids = [sc.chunk.chunk_id for sc in res_st.ranked_chunks[:eval_k]]

        d_rec = recall_at_k(dense_ids, qspec.gold_chunk_ids, eval_k)
        t0_rec = recall_at_k(t0_ids, qspec.gold_chunk_ids, eval_k)
        f_rec = recall_at_k(fused_ids, qspec.gold_chunk_ids, eval_k)
        d_ndcg = ndcg_at_k(dense_ids, qspec.gold_chunk_ids, eval_k)
        t0_ndcg = ndcg_at_k(t0_ids, qspec.gold_chunk_ids, eval_k)
        f_ndcg = ndcg_at_k(fused_ids, qspec.gold_chunk_ids, eval_k)

        dense_recalls.append(d_rec)
        unsettled_recalls.append(t0_rec)
        fused_recalls.append(f_rec)
        dense_ndcgs.append(d_ndcg)
        unsettled_ndcgs.append(t0_ndcg)
        fused_ndcgs.append(f_ndcg)

        top_gates = [sc.gate for sc in res_st.ranked_chunks[:eval_k]]
        mean_q_gate = math.fsum(top_gates) / float(len(top_gates)) if top_gates else 0.0

        prior_map = dict(zip(res_st.attractor.basin_ids, res_st.attractor.initial_prior))
        post_map = res_st.attractor.posterior_dict()
        rel_map = dict(zip(res_st.attractor.basin_ids, res_st.attractor.controls.reliability))

        contra_dense = False
        contra_t0 = False
        contra_fused = False
        contra_prior = 0.0
        contra_post = 0.0
        contra_reliability = 0.0

        if qspec.query_type == "associative":
            assoc_count += 1
            assert (
                qspec.contraindication_chunk_id is not None
                and qspec.contraindication_basin_id is not None
            )
            contra_dense = qspec.contraindication_chunk_id in dense_ids
            contra_t0 = qspec.contraindication_chunk_id in t0_ids
            contra_fused = qspec.contraindication_chunk_id in fused_ids
            if contra_dense:
                dense_contra_hits += 1
            if contra_t0:
                unsettled_contra_hits += 1
            if contra_fused:
                fused_contra_hits += 1
            contra_prior = prior_map[qspec.contraindication_basin_id]
            contra_post = post_map[qspec.contraindication_basin_id]
            contra_reliability = rel_map[qspec.contraindication_basin_id]
            settling_posterior_lifts.append(contra_post - contra_prior)
            assoc_gates.append(mean_q_gate)

            high_conf_rels = [
                rel_map[b.basin_id] for b in graph.basins if b.confidence >= 0.90
            ]
            low_conf_rels = [
                rel_map[b.basin_id] for b in graph.basins if b.confidence <= 0.65
            ]
            if high_conf_rels and low_conf_rels:
                verified_vs_prelim_reliability_gaps.append(
                    (math.fsum(high_conf_rels) / float(len(high_conf_rels)))
                    - (math.fsum(low_conf_rels) / float(len(low_conf_rels)))
                )
        else:
            standalone_count += 1
            standalone_gates.append(mean_q_gate)
            if fused_ids and fused_ids[0] in set(qspec.gold_chunk_ids):
                standalone_top1_hits += 1

        top_candidates = res_st.ranked_chunks[:eval_k]
        handoff_candidates = top_candidates
        if res_st.selected_basin_ids and top_candidates:
            top_bid = res_st.selected_basin_ids[0]
            top_bidx = graph.basin_index(top_bid)
            if (
                graph.assoc_degrees[top_bidx] == 0.0
                and top_bid in top_candidates[0].source_basin_ids
            ):
                handoff_candidates = (top_candidates[0],)

        handoff = llm.synthesize_answer(
            qspec.query,
            handoff_candidates,
            max_chunks=max(1, len(handoff_candidates)),
        )

        reconciliations.append(
            {
                "query_id": qspec.query_id,
                "query_type": qspec.query_type,
                "selected_basins_t0": list(res_t0.selected_basin_ids),
                "selected_basins_settled": list(res_st.selected_basin_ids),
                "dense_topk_ids": dense_ids,
                "unsettled_topk_ids": t0_ids,
                "fused_topk_ids": fused_ids,
                "dense_recall_at_k": round(d_rec, 6),
                "unsettled_recall_at_k": round(t0_rec, 6),
                "fused_recall_at_k": round(f_rec, 6),
                "dense_ndcg_at_k": round(d_ndcg, 6),
                "unsettled_ndcg_at_k": round(t0_ndcg, 6),
                "fused_ndcg_at_k": round(f_ndcg, 6),
                "contraindication_recovered_dense": contra_dense,
                "contraindication_recovered_unsettled": contra_t0,
                "contraindication_recovered_fused": contra_fused,
                "contraindication_prior_prob": round(contra_prior, 6),
                "contraindication_posterior_prob": round(contra_post, 6),
                "contraindication_reliability_control": round(contra_reliability, 6),
                "mean_gate_weight": round(mean_q_gate, 6),
                "dense_uncertainty": round(res_st.dense_uncertainty, 6),
                "attractor_uncertainty": round(res_st.attractor_uncertainty, 6),
                "cited_chunk_ids": list(handoff.cited_chunk_ids),
                "clinical_handoff": handoff.answer,
            }
        )

    n_q = float(len(active_scenario.queries))
    mean_d_rec = math.fsum(dense_recalls) / n_q
    mean_t0_rec = math.fsum(unsettled_recalls) / n_q
    mean_f_rec = math.fsum(fused_recalls) / n_q
    mean_d_ndcg = math.fsum(dense_ndcgs) / n_q
    mean_t0_ndcg = math.fsum(unsettled_ndcgs) / n_q
    mean_f_ndcg = math.fsum(fused_ndcgs) / n_q

    metrics = {
        "num_basins": graph.num_basins,
        "num_chunks": graph.num_chunks,
        "explicit_associative_edges": active_scenario.associative_edge_count,
        "settling_steps": steps,
        "eval_k": eval_k,
        "queries_evaluated": len(active_scenario.queries),
        "dense_recall_at_k": round(mean_d_rec, 6),
        "unsettled_recall_at_k": round(mean_t0_rec, 6),
        "fused_recall_at_k": round(mean_f_rec, 6),
        "settling_recall_gain_over_t0": round(mean_f_rec - mean_t0_rec, 6),
        "dense_ndcg_at_k": round(mean_d_ndcg, 6),
        "unsettled_ndcg_at_k": round(mean_t0_ndcg, 6),
        "fused_ndcg_at_k": round(mean_f_ndcg, 6),
        "dense_contraindication_recovery_rate": round(
            float(dense_contra_hits) / float(assoc_count) if assoc_count > 0 else 0.0, 6
        ),
        "unsettled_contraindication_recovery_rate": round(
            float(unsettled_contra_hits) / float(assoc_count) if assoc_count > 0 else 0.0, 6
        ),
        "fused_contraindication_recovery_rate": round(
            float(fused_contra_hits) / float(assoc_count) if assoc_count > 0 else 0.0, 6
        ),
        "standalone_top1_accuracy": (
            round(float(standalone_top1_hits) / float(standalone_count), 6)
            if standalone_count > 0
            else None
        ),
        "mean_settling_posterior_lift": round(
            math.fsum(settling_posterior_lifts) / float(len(settling_posterior_lifts))
            if settling_posterior_lifts
            else 0.0,
            6,
        ),
        "mean_gate_associative": round(
            math.fsum(assoc_gates) / float(len(assoc_gates)) if assoc_gates else 0.0, 6
        ),
        "mean_gate_standalone": round(
            math.fsum(standalone_gates) / float(len(standalone_gates)) if standalone_gates else 0.0,
            6,
        ),
        "mean_verified_vs_prelim_reliability_gap": round(
            math.fsum(verified_vs_prelim_reliability_gaps)
            / float(len(verified_vs_prelim_reliability_gaps))
            if verified_vs_prelim_reliability_gaps
            else 0.0,
            6,
        ),
    }

    return {
        "slug": USE_CASE_SLUG,
        "title": USE_CASE_TITLE,
        "summary": USE_CASE_SUMMARY,
        "metrics": metrics,
        "result": {
            "encounter_reconciliations": reconciliations,
        },
    }
