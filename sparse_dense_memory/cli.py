"""Command-line interface for Sparse-Dense Memory Self-Organization demo and JSON evaluation."""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Sequence

from .attractor import SparseAttractor
from .benchmark import build_multihop_benchmark, ndcg_at_k, recall_at_k
from .fusion import CalibrationReport, SparseDenseRetriever
from .llm_adapter import MemoryLLMAdapter
from .models import validate_finite_float


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}.") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {val}.")
    return val


def _non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}.") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"Value must be >= 0, got {val}.")
    return val


def _positive_float(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected float, got {raw!r}.") from exc
    if not math.isfinite(val) or val <= 0.0:
        raise argparse.ArgumentTypeError(f"Value must be a finite float > 0, got {raw!r}.")
    return val


def _non_empty_str(raw: str) -> str:
    if not raw.strip():
        raise argparse.ArgumentTypeError("Query string must be non-empty.")
    return raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sparse_dense_memory",
        description=(
            "Bidirectional Sparse Attractor topic settling and Dense Chunk Calibration "
            "memory retrieval engine."
        ),
    )
    parser.add_argument(
        "--query",
        type=_non_empty_str,
        default=None,
        help="Natural-language query to run against the multi-hop episodic memory bank.",
    )
    parser.add_argument(
        "--steps",
        type=_non_negative_int,
        default=3,
        help="Number of recurrent Sparse Attractor settling steps T (default: 3).",
    )
    parser.add_argument(
        "--k-dr",
        type=_positive_int,
        default=3,
        help="Raw dense Top-K candidate pool size k_DR (default: 3).",
    )
    parser.add_argument(
        "--k-basin",
        type=_positive_int,
        default=2,
        help="Sparse Attractor Top-K activated topic basins k_basin (default: 2).",
    )
    parser.add_argument(
        "--top-k",
        type=_positive_int,
        default=4,
        help="Number of final ranked evidence chunks to display (default: 4).",
    )
    parser.add_argument(
        "--tau-topic",
        type=_positive_float,
        default=0.08,
        help="Topic softmax temperature tau_topic > 0 (default: 0.08).",
    )
    parser.add_argument(
        "--tau-dense",
        type=_positive_float,
        default=0.05,
        help="Dense chunk posterior temperature tau_dense > 0 (default: 0.05).",
    )
    parser.add_argument(
        "--calibrate-epochs",
        type=_non_negative_int,
        default=None,
        help="Offline dense-to-sparse calibration epochs (default: 10 when --steps >= 1, else 0).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force deterministic offline extractive QA synthesis even if API keys are set.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    return parser


def run_benchmark_pipeline(
    *,
    query: str | None = None,
    steps: int = 3,
    k_dr: int = 3,
    k_basin: int = 2,
    top_k: int = 4,
    tau_topic: float = 0.08,
    tau_dense: float = 0.05,
    calibrate_epochs: int | None = None,
    force_offline: bool = False,
) -> dict[str, Any]:
    """Execute the multi-hop episodic benchmark, optional calibration, and QA synthesis."""
    if query is not None and (not isinstance(query, str) or not query.strip()):
        raise ValueError("query must be None or a non-empty string.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError(f"steps must be an integer >= 0, got {steps!r}.")
    if isinstance(k_dr, bool) or not isinstance(k_dr, int) or k_dr < 1:
        raise ValueError(f"k_dr must be an integer >= 1, got {k_dr!r}.")
    if isinstance(k_basin, bool) or not isinstance(k_basin, int) or k_basin < 1:
        raise ValueError(f"k_basin must be an integer >= 1, got {k_basin!r}.")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}.")
    tau_t = validate_finite_float(tau_topic, "tau_topic")
    if tau_t <= 0.0:
        raise ValueError(f"tau_topic must be > 0, got {tau_t}.")
    tau_d = validate_finite_float(tau_dense, "tau_dense")
    if tau_d <= 0.0:
        raise ValueError(f"tau_dense must be > 0, got {tau_d}.")

    if calibrate_epochs is None:
        active_cal_epochs = 10 if steps >= 1 else 0
    else:
        if (
            isinstance(calibrate_epochs, bool)
            or not isinstance(calibrate_epochs, int)
            or calibrate_epochs < 0
        ):
            raise ValueError(f"calibrate_epochs must be an integer >= 0, got {calibrate_epochs!r}.")
        if calibrate_epochs > 0 and steps == 0:
            raise ValueError("calibrate_epochs > 0 requires steps >= 1.")
        active_cal_epochs = calibrate_epochs

    bench = build_multihop_benchmark(dim=64)
    active_query = bench.default_query if query is None else query
    eval_default_query = query is None or query.strip() == bench.default_query

    attractor = SparseAttractor(tau_topic=tau_t, steps=steps)
    retriever = SparseDenseRetriever(
        bench.graph,
        attractor=attractor,
        embedder=bench.embedder,
        k_dr=k_dr,
        k_basin=k_basin,
        tau_dense=tau_d,
    )

    cal_report: CalibrationReport | None = None
    if active_cal_epochs > 0:
        cal_report = retriever.calibrate(
            bench.calibration_examples,
            epochs=active_cal_epochs,
            learning_rate=0.5,
            steps=steps,
            tau_topic=tau_t,
            tau_dense=tau_d,
            k_dr=k_dr,
            k_basin=k_basin,
        )

    full_result = retriever.retrieve_text(active_query, top_k=None)
    displayed_chunks = full_result.ranked_chunks[:top_k]

    llm = MemoryLLMAdapter(force_offline=bool(force_offline))
    synthesis = llm.synthesize_answer(
        active_query,
        displayed_chunks,
        max_chunks=min(3, max(1, len(displayed_chunks))),
    )

    dense_only_ids = [c.chunk_id for c in full_result.dense_only_topk]
    full_fused_ids = [sc.chunk.chunk_id for sc in full_result.ranked_chunks]
    metric_k = min(k_dr, bench.graph.num_chunks)

    metrics: dict[str, Any] = {
        "candidate_pool_size": len(full_result.candidate_chunk_ids),
        "returned_chunks": len(displayed_chunks),
    }
    if eval_default_query:
        metrics.update(
            {
                "bridge_chunk_in_dense_topk": bench.bridge_chunk_id in dense_only_ids[:metric_k],
                "bridge_chunk_in_fused_topk": bench.bridge_chunk_id in full_fused_ids[:metric_k],
                f"dense_recall_at_{metric_k}": round(
                    recall_at_k(dense_only_ids, bench.gold_chunk_ids, metric_k), 4
                ),
                f"fused_recall_at_{metric_k}": round(
                    recall_at_k(full_fused_ids, bench.gold_chunk_ids, metric_k), 4
                ),
                f"dense_ndcg_at_{metric_k}": round(
                    ndcg_at_k(dense_only_ids, bench.gold_chunk_ids, metric_k), 4
                ),
                f"fused_ndcg_at_{metric_k}": round(
                    ndcg_at_k(full_fused_ids, bench.gold_chunk_ids, metric_k), 4
                ),
            }
        )

    calibration_payload: dict[str, Any] | None = None
    if cal_report is not None:
        calibration_payload = {
            "epochs": cal_report.epochs_run,
            "initial_kl": round(cal_report.initial_kl, 6),
            "final_kl": round(cal_report.final_kl, 6),
            "kl_reduction": round(cal_report.initial_kl - cal_report.final_kl, 6),
            "kl_history": [round(v, 6) for v in cal_report.kl_history],
        }

    return {
        "query": active_query,
        "config": {
            "num_basins": bench.graph.num_basins,
            "num_chunks": bench.graph.num_chunks,
            "embedding_dim": bench.graph.dim,
            "steps": steps,
            "k_dr": k_dr,
            "k_basin": k_basin,
            "top_k": top_k,
            "tau_topic": tau_t,
            "tau_dense": tau_d,
            "calibrate_epochs": active_cal_epochs,
        },
        "attractor": {
            "selected_basins": list(full_result.selected_basin_ids),
            "initial_prior": {
                bid: round(val, 6)
                for bid, val in zip(
                    full_result.attractor.basin_ids, full_result.attractor.initial_prior
                )
            },
            "posterior": {
                bid: round(val, 6)
                for bid, val in full_result.attractor.posterior_dict().items()
            },
            "dense_basin_feedback": {
                bid: round(val, 6)
                for bid, val in full_result.dense_feedback_dict().items()
            },
            "step_deltas": [round(d, 6) for d in full_result.attractor.step_deltas],
            "converged": full_result.attractor.converged,
        },
        "dense_only_topk": [
            {"chunk_id": c.chunk_id, "basin_id": c.basin_id, "text": c.text}
            for c in full_result.dense_only_topk
        ],
        "ranked_chunks": [
            {
                "rank": idx + 1,
                "chunk_id": sc.chunk.chunk_id,
                "basin_id": sc.chunk.basin_id,
                "source_basins": list(sc.source_basin_ids),
                "fused_score": round(sc.fused_score, 6),
                "dr_raw": round(sc.dr_raw, 6),
                "dr_norm": round(sc.dr_norm, 6),
                "s2d_score": round(sc.s2d_score, 6),
                "gate": round(sc.gate, 6),
                "dense_posterior": round(sc.dense_posterior, 6),
                "in_dense_topk": sc.in_dense_topk,
                "in_basin_topk": sc.in_basin_topk,
                "text": sc.chunk.text,
            }
            for idx, sc in enumerate(displayed_chunks)
        ],
        "calibration": calibration_payload,
        "metrics": metrics,
        "synthesis": {
            "provider": synthesis.provider,
            "model": synthesis.model,
            "used_live_api": synthesis.used_live_api,
            "cited_chunk_ids": list(synthesis.cited_chunk_ids),
            "answer": synthesis.answer,
        },
    }


def _format_human_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    cfg = payload["config"]
    att = payload["attractor"]
    lines.append("=== Bidirectional Sparse-Dense Memory Graph ===")
    lines.append(f"Query: {payload['query']}")
    lines.append(
        f"Memory Bank: {cfg['num_basins']} topic basins, {cfg['num_chunks']} chunks "
        f"(d={cfg['embedding_dim']}, T={cfg['steps']}, k_DR={cfg['k_dr']}, k_basin={cfg['k_basin']})"
    )
    lines.append("")
    lines.append("1. Sparse Attractor Topic Settling (Initial Prior -> Settled Posterior):")
    for bid, post_p in sorted(att["posterior"].items(), key=lambda kv: -kv[1]):
        prior_p = att["initial_prior"][bid]
        d_fb = att["dense_basin_feedback"][bid]
        marker = "*" if bid in att["selected_basins"] else " "
        lines.append(
            f"  {marker} {bid:<30} p^0={prior_p:.4f} -> P_att={post_p:.4f}  (D_i={d_fb:.4f})"
        )
    if att["step_deltas"]:
        deltas_str = ", ".join(f"{d:.4f}" for d in att["step_deltas"])
        lines.append(f"  Step L1 deltas: [{deltas_str}]")

    lines.append("")
    lines.append(f"2. Raw Dense Top-{cfg['k_dr']} Baseline (without Sparse Attractor):")
    for idx, item in enumerate(payload["dense_only_topk"], start=1):
        lines.append(f"  #{idx} [{item['chunk_id']}] ({item['basin_id']})")

    lines.append("")
    lines.append("3. Bidirectional Sparse-Dense Adaptive Fusion Ranking:")
    for item in payload["ranked_chunks"]:
        origin = []
        if item["in_dense_topk"]:
            origin.append("DR")
        if item["in_basin_topk"]:
            origin.append("SA")
        src_tag = "+".join(origin) if origin else "pool"
        lines.append(
            f"  #{item['rank']} [{item['chunk_id']}] ({item['basin_id']}) "
            f"score={item['fused_score']:+.4f} [DR_z={item['dr_norm']:+.3f}, "
            f"S2D_z={item['s2d_score']:+.3f}, gate={item['gate']:.3f}, via={src_tag}]"
        )
        lines.append(f"      {item['text']}")

    cal = payload["calibration"]
    if cal is not None:
        lines.append("")
        lines.append(
            f"4. Dense-to-Sparse Offline Calibration ({cal['epochs']} epochs): "
            f"KL(D || P_att) {cal['initial_kl']:.6f} -> {cal['final_kl']:.6f} "
            f"(delta={-cal['kl_reduction']:+.6f})"
        )

    syn = payload["synthesis"]
    lines.append("")
    lines.append(f"5. QA Synthesis ({syn['provider']} / {syn['model']}):")
    lines.append(f"  {syn['answer']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.calibrate_epochs is not None and args.calibrate_epochs > 0 and args.steps == 0:
        parser.error("--calibrate-epochs > 0 requires --steps >= 1.")

    try:
        report = run_benchmark_pipeline(
            query=args.query,
            steps=args.steps,
            k_dr=args.k_dr,
            k_basin=args.k_basin,
            top_k=args.top_k,
            tau_topic=args.tau_topic,
            tau_dense=args.tau_dense,
            calibrate_epochs=args.calibrate_epochs,
            force_offline=args.offline,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=False))
    else:
        print(_format_human_report(report))
    return 0
