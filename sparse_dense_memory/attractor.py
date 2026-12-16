"""Recurrent Sparse Attractor (SA) settling dynamics and analytical backpropagation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .graph import TopicGraph
from .models import (
    Vector,
    dot_product,
    scaled_dot_product,
    sigmoid,
    softplus,
    stable_softmax,
    validate_finite_float,
    validate_vector,
)

FEATURE_DIM = 6


def _inv_softplus(y: float) -> float:
    """Inverse of softplus for positive initialization values y > 0."""
    if y <= 0.0:
        raise ValueError("Inverse softplus requires y > 0.")
    if y > 30.0:
        return y
    return math.log(math.expm1(y))


@dataclass(frozen=True)
class AdapterParameters:
    """Trainable shared basin-conditioned adapter weights phi for Sparse Attractor."""

    w_reliability: Vector = (0.80, 0.40, 1.20, 0.20, 0.30, 0.20)
    w_sem_gain: Vector = (0.30, 0.20, 0.40, 0.60, 0.00, -0.50)
    w_assoc_gain: Vector = (0.30, 0.20, 0.60, 0.00, 0.95, -0.05)
    w_threshold: Vector = (-1.20, -0.50, -0.20, 0.05, -0.05, 0.25)
    raw_eta_sem: float = _inv_softplus(0.06)
    raw_eta_assoc: float = _inv_softplus(0.28)
    raw_beta: float = _inv_softplus(0.95)
    theta_scale: float = 1.90

    def __post_init__(self) -> None:
        for fname in ("w_reliability", "w_sem_gain", "w_assoc_gain", "w_threshold"):
            vec = validate_vector(getattr(self, fname), fname)
            if len(vec) != FEATURE_DIM:
                raise ValueError(f"{fname} must have length {FEATURE_DIM}, got {len(vec)}.")
            object.__setattr__(self, fname, vec)
        for sname in ("raw_eta_sem", "raw_eta_assoc", "raw_beta", "theta_scale"):
            val = validate_finite_float(getattr(self, sname), sname)
            object.__setattr__(self, sname, val)
        if self.theta_scale < 0.0:
            raise ValueError(f"theta_scale must be >= 0, got {self.theta_scale}.")

    @property
    def eta_sem(self) -> float:
        return softplus(self.raw_eta_sem)

    @property
    def eta_assoc(self) -> float:
        return softplus(self.raw_eta_assoc)

    @property
    def beta(self) -> float:
        return softplus(self.raw_beta)

    def to_flat_vector(self) -> Vector:
        """Flatten the 27 trainable parameters into a 1-D tuple."""
        return (
            *self.w_reliability,
            *self.w_sem_gain,
            *self.w_assoc_gain,
            *self.w_threshold,
            self.raw_eta_sem,
            self.raw_eta_assoc,
            self.raw_beta,
        )

    @classmethod
    def from_flat_vector(
        cls,
        flat: Sequence[float],
        *,
        theta_scale: float = 1.90,
    ) -> "AdapterParameters":
        """Reconstruct AdapterParameters from a 27-element flat vector."""
        vec = validate_vector(flat, "flat_parameters")
        expected = 4 * FEATURE_DIM + 3
        if len(vec) != expected:
            raise ValueError(f"Expected {expected} adapter parameters, got {len(vec)}.")
        return cls(
            w_reliability=vec[0:6],
            w_sem_gain=vec[6:12],
            w_assoc_gain=vec[12:18],
            w_threshold=vec[18:24],
            raw_eta_sem=vec[24],
            raw_eta_assoc=vec[25],
            raw_beta=vec[26],
            theta_scale=theta_scale,
        )


@dataclass(frozen=True)
class AttractorControls:
    """Query- and basin-conditioned Sparse Attractor control signals."""

    reliability: Vector
    sem_gain: Vector
    assoc_gain: Vector
    threshold: Vector


@dataclass(frozen=True)
class AttractorResult:
    """Output of Sparse Attractor recurrent settling over topic basins."""

    basin_ids: tuple[str, ...]
    initial_logits: Vector
    initial_prior: Vector
    posterior: Vector
    controls: AttractorControls
    trajectory: tuple[Vector, ...]
    step_deltas: Vector
    sparse_activations: tuple[Vector, ...]
    converged: bool

    def posterior_dict(self) -> dict[str, float]:
        """Return {basin_id: P_att(i | q)} mapping."""
        return dict(zip(self.basin_ids, self.posterior))


class SparseAttractor:
    """Query-conditioned recurrent Sparse Attractor over a dual topic graph."""

    def __init__(
        self,
        params: AdapterParameters | None = None,
        *,
        tau_topic: float = 0.08,
        steps: int = 3,
        damping: float = 0.65,
        convergence_tol: float = 1e-5,
    ) -> None:
        self._params = params if params is not None else AdapterParameters()
        if not isinstance(self._params, AdapterParameters):
            raise ValueError("params must be an AdapterParameters instance.")

        tau = validate_finite_float(tau_topic, "tau_topic")
        if tau <= 0.0:
            raise ValueError(f"tau_topic must be > 0, got {tau}.")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError(f"steps must be an integer >= 0, got {steps!r}.")
        lam = validate_finite_float(damping, "damping")
        if lam <= 0.0 or lam > 1.0:
            raise ValueError(f"damping must lie in (0, 1], got {lam}.")
        tol = validate_finite_float(convergence_tol, "convergence_tol")
        if tol < 0.0:
            raise ValueError(f"convergence_tol must be >= 0, got {tol}.")

        self._tau_topic = tau
        self._steps = steps
        self._damping = lam
        self._convergence_tol = tol

    @property
    def params(self) -> AdapterParameters:
        return self._params

    @params.setter
    def params(self, new_params: AdapterParameters) -> None:
        if not isinstance(new_params, AdapterParameters):
            raise ValueError("params must be an AdapterParameters instance.")
        self._params = new_params

    @property
    def tau_topic(self) -> float:
        return self._tau_topic

    @property
    def steps(self) -> int:
        return self._steps

    @property
    def damping(self) -> float:
        return self._damping

    @property
    def convergence_tol(self) -> float:
        return self._convergence_tol

    @staticmethod
    def _build_basin_features(graph: TopicGraph, ell0: Sequence[float]) -> list[Vector]:
        """Construct z_i(q) = [ell_i^0, sigma(ell_i^0), conf_i, d_sem/(1+d_sem), d_assoc/(1+d_assoc), 1]."""
        features: list[Vector] = []
        for i, basin in enumerate(graph.basins):
            d_sem = graph.sem_degrees[i]
            d_assoc = graph.assoc_degrees[i]
            features.append(
                (
                    ell0[i],
                    sigmoid(ell0[i]),
                    basin.confidence,
                    d_sem / (1.0 + d_sem),
                    d_assoc / (1.0 + d_assoc),
                    1.0,
                )
            )
        return features

    def settle(
        self,
        graph: TopicGraph,
        query_embedding: Sequence[float],
        *,
        steps: int | None = None,
        tau_topic: float | None = None,
        params: AdapterParameters | None = None,
    ) -> AttractorResult:
        """Run T recurrent Sparse Attractor settling steps to obtain P_att(i | q)."""
        q_vec = validate_vector(query_embedding, "query_embedding")
        num_steps = self._steps if steps is None else steps
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 0:
            raise ValueError(f"steps must be an integer >= 0, got {num_steps!r}.")

        tau = self._tau_topic if tau_topic is None else validate_finite_float(tau_topic, "tau_topic")
        if tau <= 0.0:
            raise ValueError(f"tau_topic must be > 0, got {tau}.")

        active_params = self._params if params is None else params
        k = graph.num_basins
        if k == 0:
            empty_ctrl = AttractorControls((), (), (), ())
            return AttractorResult(
                basin_ids=(),
                initial_logits=(),
                initial_prior=(),
                posterior=(),
                controls=empty_ctrl,
                trajectory=((),),
                step_deltas=(),
                sparse_activations=(),
                converged=True,
            )

        if len(q_vec) != graph.dim:
            raise ValueError(
                f"Query embedding dimension {len(q_vec)} does not match graph dimension {graph.dim}."
            )

        ell0 = tuple(scaled_dot_product(q_vec, b.embedding) for b in graph.basins)
        p0 = stable_softmax(ell0, temperature=tau)
        features = self._build_basin_features(graph, ell0)

        r_list: list[float] = []
        g_sem_list: list[float] = []
        g_assoc_list: list[float] = []
        theta_list: list[float] = []
        scale_thr = active_params.theta_scale / float(k)

        for z_i in features:
            r_list.append(sigmoid(dot_product(active_params.w_reliability, z_i)))
            g_sem_list.append(softplus(dot_product(active_params.w_sem_gain, z_i)))
            g_assoc_list.append(softplus(dot_product(active_params.w_assoc_gain, z_i)))
            theta_list.append(scale_thr * sigmoid(dot_product(active_params.w_threshold, z_i)))

        controls = AttractorControls(
            reliability=tuple(r_list),
            sem_gain=tuple(g_sem_list),
            assoc_gain=tuple(g_assoc_list),
            threshold=tuple(theta_list),
        )

        # Effective bilateral symmetric excitation matrix B(q) (Eq. 1)
        e_sem = [r_list[i] * g_sem_list[i] for i in range(k)]
        e_assoc = [r_list[i] * g_assoc_list[i] for i in range(k)]
        eta_sem = active_params.eta_sem
        eta_assoc = active_params.eta_assoc
        beta = active_params.beta

        b_mat = [[0.0] * k for _ in range(k)]
        w_sem = graph.w_sem
        w_assoc = graph.w_assoc
        for i in range(k):
            for j in range(i + 1, k):
                val = (
                    eta_sem * e_sem[i] * w_sem[i][j] * e_sem[j]
                    + eta_assoc * e_assoc[i] * w_assoc[i][j] * e_assoc[j]
                )
                b_mat[i][j] = val
                b_mat[j][i] = val

        trajectory: list[Vector] = [p0]
        step_deltas: list[float] = []
        sparse_acts: list[Vector] = []
        p_curr = p0
        lam = self._damping

        for _ in range(num_steps):
            raw_tilde = [max(0.0, p_curr[j] - theta_list[j]) for j in range(k)]
            if math.fsum(raw_tilde) > 1e-12:
                p_tilde = tuple(raw_tilde)
            else:
                p_tilde = p_curr
            sparse_acts.append(p_tilde)

            drive_logits: list[float] = []
            for i in range(k):
                prop = math.fsum(
                    b_mat[i][j] * (p_tilde[i] + p_tilde[j]) for j in range(k)
                )
                u_i = beta * r_list[i] * ell0[i] + prop - theta_list[i]
                drive_logits.append(u_i)

            q_step = stable_softmax(drive_logits, temperature=tau)
            p_next_raw = [(1.0 - lam) * p_curr[i] + lam * q_step[i] for i in range(k)]
            norm_p = math.fsum(p_next_raw)
            p_next = tuple(max(0.0, v / norm_p) for v in p_next_raw)

            delta = math.fsum(abs(p_next[i] - p_curr[i]) for i in range(k))
            step_deltas.append(delta)
            trajectory.append(p_next)
            p_curr = p_next

        converged = True if not step_deltas else (step_deltas[-1] <= self._convergence_tol)
        return AttractorResult(
            basin_ids=tuple(b.basin_id for b in graph.basins),
            initial_logits=ell0,
            initial_prior=p0,
            posterior=p_curr,
            controls=controls,
            trajectory=tuple(trajectory),
            step_deltas=tuple(step_deltas),
            sparse_activations=tuple(sparse_acts),
            converged=converged,
        )

    def kl_loss_and_gradients(
        self,
        graph: TopicGraph,
        query_embedding: Sequence[float],
        target_distribution: Sequence[float],
        *,
        params: AdapterParameters | None = None,
        steps: int | None = None,
        tau_topic: float | None = None,
        eps: float = 1e-12,
    ) -> tuple[float, Vector, AttractorResult]:
        """Compute KL(target || P_att) and exact reverse-mode analytical gradients wrt params."""
        q_vec = validate_vector(query_embedding, "query_embedding")
        target = validate_vector(target_distribution, "target_distribution")
        k = graph.num_basins
        if len(target) != k:
            raise ValueError(f"target_distribution length {len(target)} != num_basins {k}.")
        if k == 0:
            raise ValueError("Cannot compute calibration gradients on an empty memory bank.")
        if len(q_vec) != graph.dim:
            raise ValueError(
                f"Query embedding dimension {len(q_vec)} does not match graph dimension {graph.dim}."
            )
        for i, p_val in enumerate(target):
            if p_val < -1e-9:
                raise ValueError(f"target_distribution[{i}] must be non-negative, got {p_val}.")

        num_steps = self._steps if steps is None else steps
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError(f"Calibration requires steps >= 1, got {num_steps!r}.")

        tau = self._tau_topic if tau_topic is None else validate_finite_float(tau_topic, "tau_topic")
        if tau <= 0.0:
            raise ValueError(f"tau_topic must be > 0, got {tau}.")

        active_params = self._params if params is None else params
        lam = self._damping

        # Forward pass with tape storage
        ell0 = tuple(scaled_dot_product(q_vec, b.embedding) for b in graph.basins)
        p0 = stable_softmax(ell0, temperature=tau)
        features = self._build_basin_features(graph, ell0)

        a_r = [dot_product(active_params.w_reliability, z_i) for z_i in features]
        a_sem = [dot_product(active_params.w_sem_gain, z_i) for z_i in features]
        a_assoc = [dot_product(active_params.w_assoc_gain, z_i) for z_i in features]
        a_thr = [dot_product(active_params.w_threshold, z_i) for z_i in features]

        r_list = [sigmoid(x) for x in a_r]
        g_sem_list = [softplus(x) for x in a_sem]
        g_assoc_list = [softplus(x) for x in a_assoc]
        sig_thr = [sigmoid(x) for x in a_thr]
        scale_thr = active_params.theta_scale / float(k)
        theta_list = [scale_thr * s for s in sig_thr]

        e_sem = [r_list[i] * g_sem_list[i] for i in range(k)]
        e_assoc = [r_list[i] * g_assoc_list[i] for i in range(k)]

        eta_sem = active_params.eta_sem
        eta_assoc = active_params.eta_assoc
        beta = active_params.beta

        w_sem = graph.w_sem
        w_assoc = graph.w_assoc
        b_sem = [[0.0] * k for _ in range(k)]
        b_assoc = [[0.0] * k for _ in range(k)]
        b_mat = [[0.0] * k for _ in range(k)]
        for i in range(k):
            for j in range(i + 1, k):
                vs = e_sem[i] * w_sem[i][j] * e_sem[j]
                va = e_assoc[i] * w_assoc[i][j] * e_assoc[j]
                b_sem[i][j] = vs
                b_sem[j][i] = vs
                b_assoc[i][j] = va
                b_assoc[j][i] = va
                tot = eta_sem * vs + eta_assoc * va
                b_mat[i][j] = tot
                b_mat[j][i] = tot

        p_hist: list[Vector] = [p0]
        q_hist: list[Vector] = []
        ptilde_hist: list[Vector] = []
        active_masks: list[list[bool]] = []
        fallback_flags: list[bool] = []
        step_deltas: list[float] = []

        for _ in range(num_steps):
            p_curr = p_hist[-1]
            raw_tilde = [max(0.0, p_curr[j] - theta_list[j]) for j in range(k)]
            if math.fsum(raw_tilde) > 1e-12:
                fallback_flags.append(False)
                ptilde = tuple(raw_tilde)
                active_masks.append([p_curr[j] > theta_list[j] for j in range(k)])
            else:
                fallback_flags.append(True)
                ptilde = p_curr
                active_masks.append([False] * k)
            ptilde_hist.append(ptilde)

            u_step = [
                beta * r_list[i] * ell0[i]
                + math.fsum(b_mat[i][j] * (ptilde[i] + ptilde[j]) for j in range(k))
                - theta_list[i]
                for i in range(k)
            ]
            q_step = stable_softmax(u_step, temperature=tau)
            q_hist.append(q_step)

            p_next = tuple((1.0 - lam) * p_curr[i] + lam * q_step[i] for i in range(k))
            step_deltas.append(math.fsum(abs(p_next[i] - p_curr[i]) for i in range(k)))
            p_hist.append(p_next)

        p_final = p_hist[-1]
        loss = 0.0
        grad_p = [0.0] * k
        for i in range(k):
            t_i = max(0.0, target[i])
            if t_i > 1e-15:
                p_safe = max(p_final[i], eps)
                loss += t_i * math.log(t_i / p_safe)
                if p_final[i] > eps:
                    grad_p[i] = -t_i / p_final[i]
        loss = max(0.0, loss)

        # Reverse-mode analytical backpropagation through T steps
        grad_r = [0.0] * k
        grad_theta = [0.0] * k
        grad_b = [[0.0] * k for _ in range(k)]
        grad_beta = 0.0

        for t in range(num_steps - 1, -1, -1):
            grad_q = [lam * gp for gp in grad_p]
            grad_p_prev = [(1.0 - lam) * gp for gp in grad_p]

            q_t = q_hist[t]
            dot_qg = math.fsum(q_t[m] * grad_q[m] for m in range(k))
            grad_u = [q_t[i] * (grad_q[i] - dot_qg) / tau for i in range(k)]

            ptilde_t = ptilde_hist[t]
            b_row_sums = [math.fsum(b_mat[i]) for i in range(k)]
            for i in range(k):
                gu_i = grad_u[i]
                grad_beta += gu_i * r_list[i] * ell0[i]
                grad_r[i] += gu_i * beta * ell0[i]
                grad_theta[i] -= gu_i
                for j in range(k):
                    if i != j:
                        grad_b[i][j] += gu_i * (ptilde_t[i] + ptilde_t[j])

            grad_ptilde = [
                math.fsum(b_mat[i][j] * grad_u[i] for i in range(k))
                + grad_u[j] * b_row_sums[j]
                for j in range(k)
            ]
            if not fallback_flags[t]:
                mask_t = active_masks[t]
                for j in range(k):
                    if mask_t[j]:
                        grad_p_prev[j] += grad_ptilde[j]
                        grad_theta[j] -= grad_ptilde[j]
            else:
                for j in range(k):
                    grad_p_prev[j] += grad_ptilde[j]

            grad_p = grad_p_prev

        grad_eta_sem = math.fsum(
            grad_b[i][j] * b_sem[i][j] for i in range(k) for j in range(k)
        )
        grad_eta_assoc = math.fsum(
            grad_b[i][j] * b_assoc[i][j] for i in range(k) for j in range(k)
        )

        grad_e_sem = [
            eta_sem
            * math.fsum((grad_b[i][j] + grad_b[j][i]) * w_sem[i][j] * e_sem[j] for j in range(k))
            for i in range(k)
        ]
        grad_e_assoc = [
            eta_assoc
            * math.fsum(
                (grad_b[i][j] + grad_b[j][i]) * w_assoc[i][j] * e_assoc[j] for j in range(k)
            )
            for i in range(k)
        ]

        grad_g_sem = [0.0] * k
        grad_g_assoc = [0.0] * k
        for i in range(k):
            grad_r[i] += grad_e_sem[i] * g_sem_list[i] + grad_e_assoc[i] * g_assoc_list[i]
            grad_g_sem[i] = grad_e_sem[i] * r_list[i]
            grad_g_assoc[i] = grad_e_assoc[i] * r_list[i]

        grad_a_r = [grad_r[i] * r_list[i] * (1.0 - r_list[i]) for i in range(k)]
        grad_a_sem = [grad_g_sem[i] * sigmoid(a_sem[i]) for i in range(k)]
        grad_a_assoc = [grad_g_assoc[i] * sigmoid(a_assoc[i]) for i in range(k)]
        grad_a_thr = [
            grad_theta[i] * scale_thr * sig_thr[i] * (1.0 - sig_thr[i]) for i in range(k)
        ]

        grad_w_r = tuple(
            math.fsum(grad_a_r[i] * features[i][f] for i in range(k)) for f in range(FEATURE_DIM)
        )
        grad_w_sem = tuple(
            math.fsum(grad_a_sem[i] * features[i][f] for i in range(k)) for f in range(FEATURE_DIM)
        )
        grad_w_assoc = tuple(
            math.fsum(grad_a_assoc[i] * features[i][f] for i in range(k))
            for f in range(FEATURE_DIM)
        )
        grad_w_thr = tuple(
            math.fsum(grad_a_thr[i] * features[i][f] for i in range(k)) for f in range(FEATURE_DIM)
        )

        grad_raw_eta_sem = grad_eta_sem * sigmoid(active_params.raw_eta_sem)
        grad_raw_eta_assoc = grad_eta_assoc * sigmoid(active_params.raw_eta_assoc)
        grad_raw_beta = grad_beta * sigmoid(active_params.raw_beta)

        flat_grad: Vector = (
            *grad_w_r,
            *grad_w_sem,
            *grad_w_assoc,
            *grad_w_thr,
            grad_raw_eta_sem,
            grad_raw_eta_assoc,
            grad_raw_beta,
        )

        norm_final = math.fsum(p_final)
        p_clean = tuple(max(0.0, v / norm_final) for v in p_final)
        controls = AttractorControls(
            reliability=tuple(r_list),
            sem_gain=tuple(g_sem_list),
            assoc_gain=tuple(g_assoc_list),
            threshold=tuple(theta_list),
        )
        converged = step_deltas[-1] <= self._convergence_tol
        result = AttractorResult(
            basin_ids=tuple(b.basin_id for b in graph.basins),
            initial_logits=ell0,
            initial_prior=p0,
            posterior=p_clean,
            controls=controls,
            trajectory=tuple(p_hist[:-1] + [p_clean]),
            step_deltas=tuple(step_deltas),
            sparse_activations=tuple(ptilde_hist),
            converged=converged,
        )
        return loss, flat_grad, result
