"""Sparse-to-dense activation, adaptive fusion gate, and dense-to-sparse calibration."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence

from .attractor import AdapterParameters, AttractorResult, SparseAttractor
from .embeddings import DeterministicEmbedder
from .graph import TopicGraph
from .models import (
    Chunk,
    Vector,
    cosine_similarity,
    dot_product,
    l2_norm,
    scaled_dot_product,
    sigmoid,
    stable_softmax,
    validate_finite_float,
    validate_identifier,
    validate_vector,
    zscore_normalize,
)


@dataclass(frozen=True)
class FusionParameters:
    """Parameters for sparse-to-dense mixture weights and adaptive fusion gate."""

    raw_s2d_weights: Vector = (1.10, 0.70, -0.35)
    gate_weights: Vector = (-0.25, 0.55, 0.65, 0.45, 0.20)
    gate_bias: float = -0.15
    eps: float = 1e-6

    def __post_init__(self) -> None:
        s2d = validate_vector(self.raw_s2d_weights, "raw_s2d_weights")
        if len(s2d) != 3:
            raise ValueError(f"raw_s2d_weights must have length 3, got {len(s2d)}.")
        gw = validate_vector(self.gate_weights, "gate_weights")
        if len(gw) != 5:
            raise ValueError(f"gate_weights must have length 5, got {len(gw)}.")
        gb = validate_finite_float(self.gate_bias, "gate_bias")
        ep = validate_finite_float(self.eps, "eps")
        if ep <= 0.0:
            raise ValueError(f"eps must be > 0, got {ep}.")
        object.__setattr__(self, "raw_s2d_weights", s2d)
        object.__setattr__(self, "gate_weights", gw)
        object.__setattr__(self, "gate_bias", gb)
        object.__setattr__(self, "eps", ep)

    @property
    def s2d_mixture_weights(self) -> Vector:
        """Non-negative normalized mixture weights w = softmax(w_raw)."""
        return stable_softmax(self.raw_s2d_weights, temperature=1.0)


@dataclass(frozen=True)
class ScoredChunk:
    """Candidate chunk annotated with dense, sparse-to-dense, gate, and fused scores."""

    chunk: Chunk
    fused_score: float
    dr_raw: float
    dr_norm: float
    s2d_score: float
    gate: float
    dense_posterior: float
    psi_dir: float
    psi_assoc: float
    psi_coherence: float
    in_dense_topk: bool
    in_basin_topk: bool
    source_basin_ids: tuple[str, ...]


@dataclass(frozen=True)
class RetrievalResult:
    """End-to-end retrieval output including attractor posterior and D2S feedback."""

    ranked_chunks: tuple[ScoredChunk, ...]
    dense_only_topk: tuple[Chunk, ...]
    attractor: AttractorResult
    candidate_chunk_ids: tuple[str, ...]
    selected_basin_ids: tuple[str, ...]
    dense_basin_feedback: Vector
    dense_uncertainty: float
    attractor_uncertainty: float

    def dense_feedback_dict(self) -> dict[str, float]:
        """Return {basin_id: D_i(q)} mapping."""
        return dict(zip(self.attractor.basin_ids, self.dense_basin_feedback))


@dataclass(frozen=True)
class CalibrationExample:
    """Query specification for offline dense-to-sparse attractor calibration."""

    query_embedding: Vector
    gold_chunk_ids: tuple[str, ...] = ()
    alpha: float = 0.80
    is_associative_query: bool = True

    def __post_init__(self) -> None:
        q_vec = validate_vector(self.query_embedding, "query_embedding")
        alpha_val = validate_finite_float(self.alpha, "alpha")
        if alpha_val < 0.0 or alpha_val > 1.0:
            raise ValueError(f"alpha must lie in [0, 1], got {alpha_val}.")
        if isinstance(self.gold_chunk_ids, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.gold_chunk_ids, Iterable
        ):
            raise ValueError(
                "gold_chunk_ids must be a sequence of chunk ID strings, not a bare string."
            )
        gold_ids = tuple(
            validate_identifier(cid, f"gold_chunk_ids[{idx}]")
            for idx, cid in enumerate(self.gold_chunk_ids)
        )
        if not isinstance(self.is_associative_query, bool):
            raise ValueError("is_associative_query must be a boolean.")
        object.__setattr__(self, "query_embedding", q_vec)
        object.__setattr__(self, "alpha", alpha_val)
        object.__setattr__(self, "gold_chunk_ids", gold_ids)


@dataclass(frozen=True)
class CalibrationReport:
    """Summary of offline dense-to-sparse KL calibration across epochs."""

    initial_kl: float
    final_kl: float
    kl_history: Vector
    initial_params: AdapterParameters
    calibrated_params: AdapterParameters
    epochs_run: int


class SparseDenseRetriever:
    """Bidirectional Sparse Attractor + Dense Chunk Fusion & Calibration engine."""

    def __init__(
        self,
        graph: TopicGraph,
        *,
        attractor: SparseAttractor | None = None,
        fusion_params: FusionParameters | None = None,
        embedder: DeterministicEmbedder | None = None,
        k_dr: int = 5,
        k_basin: int = 2,
        tau_dense: float = 0.05,
    ) -> None:
        if not isinstance(graph, TopicGraph):
            raise ValueError("graph must be a TopicGraph instance.")
        if isinstance(k_dr, bool) or not isinstance(k_dr, int) or k_dr < 1:
            raise ValueError(f"k_dr must be an integer >= 1, got {k_dr!r}.")
        if isinstance(k_basin, bool) or not isinstance(k_basin, int) or k_basin < 1:
            raise ValueError(f"k_basin must be an integer >= 1, got {k_basin!r}.")
        td = validate_finite_float(tau_dense, "tau_dense")
        if td <= 0.0:
            raise ValueError(f"tau_dense must be > 0, got {td}.")

        self._graph = graph
        self._attractor = attractor if attractor is not None else SparseAttractor()
        if not isinstance(self._attractor, SparseAttractor):
            raise ValueError("attractor must be a SparseAttractor instance.")
        self._fusion_params = fusion_params if fusion_params is not None else FusionParameters()
        if not isinstance(self._fusion_params, FusionParameters):
            raise ValueError("fusion_params must be a FusionParameters instance.")
        if embedder is not None:
            if not isinstance(embedder, DeterministicEmbedder):
                raise ValueError("embedder must be a DeterministicEmbedder or None.")
            if graph.num_basins > 0 and embedder.dim != graph.dim:
                raise ValueError(
                    f"embedder.dim ({embedder.dim}) does not match graph.dim ({graph.dim})."
                )
        self._embedder = embedder
        self._k_dr = k_dr
        self._k_basin = k_basin
        self._tau_dense = td

    @property
    def graph(self) -> TopicGraph:
        return self._graph

    @property
    def attractor(self) -> SparseAttractor:
        return self._attractor

    @property
    def fusion_params(self) -> FusionParameters:
        return self._fusion_params

    @property
    def k_dr(self) -> int:
        return self._k_dr

    @property
    def k_basin(self) -> int:
        return self._k_basin

    @property
    def tau_dense(self) -> float:
        return self._tau_dense

    @staticmethod
    def dense_raw_score(query_embedding: Sequence[float], chunk: Chunk) -> float:
        """Compute DR_raw(c, q) = e_q^T e_c / sqrt(d)."""
        return scaled_dot_product(query_embedding, chunk.embedding)

    def compute_dense_feedback(
        self,
        candidate_chunks: Sequence[Chunk],
        dense_posteriors: Sequence[float],
    ) -> Vector:
        """Aggregate chunk dense posteriors back to basins: D_i(q) = sum_{c in C_q} rho_i(c) P_dense(c | q)."""
        if len(candidate_chunks) != len(dense_posteriors):
            raise ValueError("candidate_chunks and dense_posteriors must have equal length.")
        k = self._graph.num_basins
        if k == 0:
            return ()
        if not candidate_chunks:
            return tuple(0.0 for _ in range(k))

        d_vec = [0.0] * k
        for chk, p_dense in zip(candidate_chunks, dense_posteriors):
            p_val = validate_finite_float(p_dense, f"P_dense({chk.chunk_id})")
            if p_val < -1e-9:
                raise ValueError(f"Dense posterior must be non-negative, got {p_val}.")
            src_indices = self._graph.source_basin_indices(chk.chunk_id)
            rho = 1.0 / float(len(src_indices))
            for idx in src_indices:
                d_vec[idx] += rho * max(0.0, p_val)

        total = math.fsum(d_vec)
        if total <= 0.0:
            return tuple(1.0 / float(k) for _ in range(k))
        return tuple(v / total for v in d_vec)

    @staticmethod
    def _attractor_uncertainty(posterior: Sequence[float]) -> float:
        """Normalized entropy u_att(q) = -sum_i P_att(i) log P_att(i) / log K in [0, 1]."""
        k = len(posterior)
        if k <= 1:
            return 0.0
        entropy = -math.fsum(
            p * math.log(max(p, 1e-15)) for p in posterior if p > 1e-15
        )
        return max(0.0, min(1.0, entropy / math.log(float(k))))

    @staticmethod
    def _dense_uncertainty(sorted_raw_dr_desc: Sequence[float]) -> float:
        """Dense score margin uncertainty u_DR(q) = sigma(1 - (s_1^DR - s_5^DR)) in (0, 1)."""
        if len(sorted_raw_dr_desc) <= 1:
            return 0.5
        ref_idx = min(4, len(sorted_raw_dr_desc) - 1)
        margin = sorted_raw_dr_desc[0] - sorted_raw_dr_desc[ref_idx]
        return sigmoid(1.0 - margin)

    def retrieve(
        self,
        query_embedding: Sequence[float],
        *,
        k_dr: int | None = None,
        k_basin: int | None = None,
        top_k: int | None = None,
        steps: int | None = None,
        tau_topic: float | None = None,
        tau_dense: float | None = None,
    ) -> RetrievalResult:
        """Execute Algorithm 1: SA settling -> candidate union -> S2D activation -> adaptive fusion."""
        q_vec = validate_vector(query_embedding, "query_embedding")
        active_k_dr = self._k_dr if k_dr is None else k_dr
        active_k_basin = self._k_basin if k_basin is None else k_basin
        active_tau_dense = (
            self._tau_dense
            if tau_dense is None
            else validate_finite_float(tau_dense, "tau_dense")
        )

        if isinstance(active_k_dr, bool) or not isinstance(active_k_dr, int) or active_k_dr < 1:
            raise ValueError(f"k_dr must be an integer >= 1, got {active_k_dr!r}.")
        if (
            isinstance(active_k_basin, bool)
            or not isinstance(active_k_basin, int)
            or active_k_basin < 1
        ):
            raise ValueError(f"k_basin must be an integer >= 1, got {active_k_basin!r}.")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1
        ):
            raise ValueError(f"top_k must be an integer >= 1 or None, got {top_k!r}.")
        if active_tau_dense <= 0.0:
            raise ValueError(f"tau_dense must be > 0, got {active_tau_dense}.")

        att_res = self._attractor.settle(
            self._graph,
            q_vec,
            steps=steps,
            tau_topic=tau_topic,
        )

        k_basins_total = self._graph.num_basins
        if k_basins_total == 0:
            return RetrievalResult(
                ranked_chunks=(),
                dense_only_topk=(),
                attractor=att_res,
                candidate_chunk_ids=(),
                selected_basin_ids=(),
                dense_basin_feedback=(),
                dense_uncertainty=0.5,
                attractor_uncertainty=0.0,
            )

        # Deterministic Top-K basins by (-P_att(i | q), basin_id)
        ranked_basin_indices = sorted(
            range(k_basins_total),
            key=lambda idx: (-att_res.posterior[idx], self._graph.basins[idx].basin_id),
        )
        top_basin_indices = ranked_basin_indices[: min(active_k_basin, k_basins_total)]
        selected_basin_ids = tuple(self._graph.basins[idx].basin_id for idx in top_basin_indices)

        all_chunks = self._graph.chunks
        if not all_chunks:
            u_att = self._attractor_uncertainty(att_res.posterior)
            return RetrievalResult(
                ranked_chunks=(),
                dense_only_topk=(),
                attractor=att_res,
                candidate_chunk_ids=(),
                selected_basin_ids=selected_basin_ids,
                dense_basin_feedback=tuple(0.0 for _ in range(k_basins_total)),
                dense_uncertainty=0.5,
                attractor_uncertainty=u_att,
            )

        # Compute raw dense scores over all unique chunks with deterministic tie-breaking
        raw_dr_by_id: dict[str, float] = {
            chk.chunk_id: self.dense_raw_score(q_vec, chk) for chk in all_chunks
        }
        dense_sorted_chunks = sorted(
            all_chunks,
            key=lambda chk: (-raw_dr_by_id[chk.chunk_id], chk.chunk_id),
        )
        dense_topk_chunks = tuple(dense_sorted_chunks[: min(active_k_dr, len(all_chunks))])
        dense_topk_ids = {chk.chunk_id for chk in dense_topk_chunks}

        basin_topk_ids: set[str] = set()
        for b_idx in top_basin_indices:
            for chk in self._graph.basins[b_idx].chunks:
                basin_topk_ids.add(chk.chunk_id)

        # Candidate union C_q (Eq. 4), ordered deterministically by chunk_id
        candidate_ids = sorted(dense_topk_ids | basin_topk_ids)
        candidate_chunks = [self._graph.get_chunk(cid) for cid in candidate_ids]

        cand_raw_dr = [raw_dr_by_id[cid] for cid in candidate_ids]
        cand_dr_norm = zscore_normalize(cand_raw_dr)
        cand_dense_posterior = stable_softmax(cand_raw_dr, temperature=active_tau_dense)

        # Sparse-to-dense direct, normalized associative, and coherence signals
        # Uses normalized W_assoc inside a unified direct + associative log support so isolated
        # basins with strong direct P_att incur zero log(eps) cliff and scaling raw edge weights
        # leaves S2D invariant.
        eps = self._fusion_params.eps
        w_s2d = self._fusion_params.s2d_mixture_weights
        w_assoc = self._graph.w_assoc
        p_att = att_res.posterior

        psi_dir_list: list[float] = []
        psi_assoc_list: list[float] = []
        psi_coh_list: list[float] = []
        s2d_raw_list: list[float] = []
        src_basin_ids_per_cand: list[tuple[str, ...]] = []

        for chk in candidate_chunks:
            src_indices = self._graph.source_basin_indices(chk.chunk_id)
            src_basin_ids_per_cand.append(
                tuple(self._graph.basins[idx].basin_id for idx in src_indices)
            )
            direct_mass = math.fsum(p_att[idx] for idx in src_indices)
            norm_assoc_mass = math.fsum(
                w_assoc[idx][j] * p_att[j]
                for idx in src_indices
                for j in range(k_basins_total)
            )
            coherence = (
                math.fsum(
                    cosine_similarity(chk.embedding, self._graph.basins[idx].embedding)
                    for idx in src_indices
                )
                / float(len(src_indices))
            )

            psi_dir = math.log(eps + direct_mass)
            psi_assoc = math.log(eps + direct_mass + 0.65 * norm_assoc_mass)

            psi_dir_list.append(psi_dir)
            psi_assoc_list.append(psi_assoc)
            psi_coh_list.append(coherence)
            s2d_raw_list.append(
                w_s2d[0] * psi_dir + w_s2d[1] * psi_assoc + w_s2d[2] * coherence
            )

        cand_s2d_norm = zscore_normalize(s2d_raw_list)

        u_att = self._attractor_uncertainty(p_att)
        u_dr = self._dense_uncertainty([raw_dr_by_id[c.chunk_id] for c in dense_sorted_chunks])
        gw = self._fusion_params.gate_weights
        gb = self._fusion_params.gate_bias
        single_candidate = len(candidate_chunks) == 1

        scored_candidates: list[ScoredChunk] = []
        for idx, chk in enumerate(candidate_chunks):
            dr_z = cand_dr_norm[idx]
            s2d_z = cand_s2d_norm[idx]
            f_qc = (dr_z, s2d_z, u_dr, 1.0 - u_att, psi_coh_list[idx])
            gate_val = sigmoid(dot_product(gw, f_qc) + gb)

            if single_candidate:
                fused = (1.0 - gate_val) * cand_raw_dr[idx] + gate_val * s2d_raw_list[idx]
            else:
                fused = (1.0 - gate_val) * dr_z + gate_val * s2d_z

            scored_candidates.append(
                ScoredChunk(
                    chunk=chk,
                    fused_score=fused,
                    dr_raw=cand_raw_dr[idx],
                    dr_norm=dr_z,
                    s2d_score=s2d_z,
                    gate=gate_val,
                    dense_posterior=cand_dense_posterior[idx],
                    psi_dir=psi_dir_list[idx],
                    psi_assoc=psi_assoc_list[idx],
                    psi_coherence=psi_coh_list[idx],
                    in_dense_topk=(chk.chunk_id in dense_topk_ids),
                    in_basin_topk=(chk.chunk_id in basin_topk_ids),
                    source_basin_ids=src_basin_ids_per_cand[idx],
                )
            )

        scored_candidates.sort(key=lambda sc: (-sc.fused_score, sc.chunk.chunk_id))
        if top_k is not None:
            final_ranked = tuple(scored_candidates[:top_k])
        else:
            final_ranked = tuple(scored_candidates)

        dense_feedback = self.compute_dense_feedback(candidate_chunks, cand_dense_posterior)

        return RetrievalResult(
            ranked_chunks=final_ranked,
            dense_only_topk=dense_topk_chunks,
            attractor=att_res,
            candidate_chunk_ids=tuple(candidate_ids),
            selected_basin_ids=selected_basin_ids,
            dense_basin_feedback=dense_feedback,
            dense_uncertainty=u_dr,
            attractor_uncertainty=u_att,
        )

    def _resolve_text_embedder(self) -> DeterministicEmbedder:
        if self._embedder is not None:
            return self._embedder
        if self._graph.num_basins > 0:
            if self._graph.dim < 2:
                raise ValueError(
                    f"Cannot auto-construct DeterministicEmbedder for graph.dim={self._graph.dim} "
                    "(DeterministicEmbedder requires dim >= 2)."
                )
            return DeterministicEmbedder(dim=self._graph.dim)
        return DeterministicEmbedder(dim=64)

    def retrieve_text(self, query_text: str, **kwargs: object) -> RetrievalResult:
        """Embed a natural-language query deterministically and run `retrieve`."""
        if not isinstance(query_text, str) or not query_text.strip():
            raise ValueError("query_text must be a non-empty string.")
        embedder = self._resolve_text_embedder()
        q_vec = embedder.embed(query_text)
        return self.retrieve(q_vec, **kwargs)  # type: ignore[arg-type]

    def _coerce_calibration_example(
        self,
        item: CalibrationExample | Sequence[float] | str,
    ) -> CalibrationExample:
        if isinstance(item, CalibrationExample):
            return item
        if isinstance(item, str):
            if not item.strip():
                raise ValueError("Calibration query string must be non-empty.")
            embedder = self._resolve_text_embedder()
            return CalibrationExample(query_embedding=embedder.embed(item))
        return CalibrationExample(query_embedding=validate_vector(item, "query_embedding"))

    def calibrate(
        self,
        examples: Sequence[CalibrationExample | Sequence[float] | str],
        *,
        epochs: int = 15,
        learning_rate: float = 0.6,
        steps: int | None = None,
        tau_topic: float | None = None,
        tau_dense: float | None = None,
        k_dr: int | None = None,
        k_basin: int | None = None,
        use_full_pool_feedback: bool = False,
        use_uncertainty_weight: bool = False,
    ) -> CalibrationReport:
        """Offline dense-to-sparse KL calibration updating Sparse Attractor adapter weights."""
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError(f"epochs must be an integer >= 1, got {epochs!r}.")
        lr = validate_finite_float(learning_rate, "learning_rate")
        if lr <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {lr}.")
        if isinstance(examples, (str, bytes, bytearray, Mapping)) or not isinstance(
            examples, Iterable
        ):
            raise ValueError(
                "examples must be a sequence of calibration queries, not a bare string."
            )
        example_list = list(examples)
        if not example_list:
            raise ValueError("examples cannot be empty for calibration.")
        if self._graph.num_basins == 0 or self._graph.num_chunks == 0:
            raise ValueError("Cannot calibrate on an empty memory bank or zero-chunk graph.")

        num_steps = self._attractor.steps if steps is None else steps
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError(f"Calibration requires steps >= 1, got {num_steps!r}.")

        active_tau_dense = (
            self._tau_dense
            if tau_dense is None
            else validate_finite_float(tau_dense, "tau_dense")
        )
        if active_tau_dense <= 0.0:
            raise ValueError(f"tau_dense must be > 0, got {active_tau_dense}.")

        coerced = [self._coerce_calibration_example(item) for item in example_list]
        k_basins_total = self._graph.num_basins
        known_chunk_ids = {c.chunk_id for c in self._graph.chunks}

        # Build stop-gradient target distributions P_cal(. | q) and query weights gamma(q) (Eqs. 9-11)
        prepared_queries: list[tuple[Vector, Vector, float]] = []
        for ex in coerced:
            for cid in ex.gold_chunk_ids:
                if cid not in known_chunk_ids:
                    raise ValueError(
                        f"Unknown gold chunk_id {cid!r} not present in memory bank."
                    )

            init_res = self.retrieve(
                ex.query_embedding,
                k_dr=k_dr,
                k_basin=k_basin,
                steps=num_steps,
                tau_topic=tau_topic,
                tau_dense=active_tau_dense,
            )
            if use_full_pool_feedback:
                pool_chunks = list(self._graph.chunks)
                raw_scores = [self.dense_raw_score(ex.query_embedding, c) for c in pool_chunks]
                p_dense = stable_softmax(raw_scores, temperature=active_tau_dense)
                d_feedback = self.compute_dense_feedback(pool_chunks, p_dense)
            else:
                d_feedback = init_res.dense_basin_feedback

            if ex.gold_chunk_ids:
                g_ind = [0.0] * k_basins_total
                for cid in ex.gold_chunk_ids:
                    for b_idx in self._graph.source_basin_indices(cid):
                        g_ind[b_idx] = 1.0
                g_sum = math.fsum(g_ind)
                mixed = [
                    ex.alpha * (g_ind[i] / g_sum) + (1.0 - ex.alpha) * d_feedback[i]
                    for i in range(k_basins_total)
                ]
                m_tot = math.fsum(mixed)
                target_dist = tuple(v / m_tot for v in mixed)
            else:
                target_dist = d_feedback

            if use_uncertainty_weight:
                chi_task = 1.0 if ex.is_associative_query else 0.0
                gamma_q = max(
                    1e-3,
                    min(
                        1.0,
                        0.5 * init_res.dense_uncertainty
                        + 0.3 * init_res.attractor_uncertainty
                        + 0.2 * chi_task,
                    ),
                )
            else:
                gamma_q = 1.0

            prepared_queries.append((ex.query_embedding, target_dist, gamma_q))

        weight_sum = math.fsum(w for _, _, w in prepared_queries)

        def _eval_objective_and_grad(cand_params: AdapterParameters) -> tuple[float, Vector]:
            total_loss = 0.0
            agg_grad = [0.0] * len(cand_params.to_flat_vector())
            for q_vec, t_dist, w_q in prepared_queries:
                loss_q, grad_q, _ = self._attractor.kl_loss_and_gradients(
                    self._graph,
                    q_vec,
                    t_dist,
                    params=cand_params,
                    steps=num_steps,
                    tau_topic=tau_topic,
                )
                scale = w_q / weight_sum
                total_loss += scale * loss_q
                for p_idx, g_val in enumerate(grad_q):
                    agg_grad[p_idx] += scale * g_val
            return total_loss, tuple(agg_grad)

        initial_params = self._attractor.params
        curr_params = initial_params
        curr_loss, curr_grad = _eval_objective_and_grad(curr_params)
        kl_history: list[float] = [curr_loss]

        for _ in range(epochs):
            grad_norm = l2_norm(curr_grad)
            if grad_norm <= 1e-12:
                kl_history.append(curr_loss)
                continue

            # Clip max direction norm for numerical smoothness while preserving exact descent direction
            clip_scale = min(1.0, 5.0 / grad_norm)
            direction = [g * clip_scale for g in curr_grad]
            dir_dot_grad = math.fsum(d * g for d, g in zip(direction, curr_grad))

            flat_curr = curr_params.to_flat_vector()
            step_size = lr
            accepted = False
            next_params = curr_params
            next_loss = curr_loss

            for _ls in range(25):
                trial_flat = [x - step_size * d for x, d in zip(flat_curr, direction)]
                trial_params = AdapterParameters.from_flat_vector(
                    trial_flat, theta_scale=curr_params.theta_scale
                )
                trial_loss, _ = _eval_objective_and_grad(trial_params)
                if trial_loss <= curr_loss - 1e-4 * step_size * dir_dot_grad:
                    next_params = trial_params
                    next_loss = trial_loss
                    accepted = True
                    break
                step_size *= 0.5

            if accepted:
                curr_params = next_params
                curr_loss, curr_grad = _eval_objective_and_grad(curr_params)
            kl_history.append(curr_loss)

        self._attractor.params = curr_params
        return CalibrationReport(
            initial_kl=kl_history[0],
            final_kl=kl_history[-1],
            kl_history=tuple(kl_history),
            initial_params=initial_params,
            calibrated_params=curr_params,
            epochs_run=epochs,
        )
