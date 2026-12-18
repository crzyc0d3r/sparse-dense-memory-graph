"""Honest offline benchmark harness for `use_cases` with baselines and scaling sweeps.

Measures wall-clock latency (`time.perf_counter`) and peak Python allocation
(`tracemalloc`, isolated outside timed loops so profiling overhead never distorts
latency) for every practical use case, alongside apples-to-apples raw-dense and
uncalibrated baselines, multi-scale graph sweeps, and deterministic quality metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence

from sparse_dense_memory import (
    DeterministicEmbedder,
    SparseAttractor,
    SparseDenseRetriever,
    TopicGraph,
)
from use_cases.adaptive_support_calibration import (
    USE_CASE_SLUG as UC3_SLUG,
    build_support_calibration_scenario,
    evaluate_support_query_set,
    run_adaptive_support_calibration,
)
from use_cases.clinical_care_continuity import (
    USE_CASE_SLUG as UC2_SLUG,
    build_clinical_care_scenario,
    run_clinical_care_continuity,
)
from use_cases.contract_compliance_audit import (
    USE_CASE_SLUG as UC1_SLUG,
    build_contract_compliance_scenario,
    run_contract_compliance_audit,
)


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}.") from exc
    if val < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {val}.")
    return val


def _validate_int_arg(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile over a sorted non-empty numeric sequence."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence.")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * float(len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - float(lo)
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _time_callable(fn: Callable[[], Any], runs: int) -> tuple[list[float], Any]:
    """Run one warmup pass then collect `runs` wall-clock durations in milliseconds."""
    last_out = fn()
    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        last_out = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)
    return samples_ms, last_out


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure peak traced Python allocation in KiB for one isolated execution."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return float(peak_bytes) / 1024.0


def _summarize_timings(samples_ms: Sequence[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    mean_ms = math.fsum(ordered) / float(len(ordered))
    p50_ms = _percentile(ordered, 50.0)
    p95_ms = _percentile(ordered, 95.0)
    ops_per_sec = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _run_fair_dense_baseline(
    graph: TopicGraph,
    embedder: DeterministicEmbedder,
    queries: Sequence[str],
    top_k: int,
) -> list[list[str]]:
    """Fair raw-dense Top-K baseline using the exact same embedder and scaled dot product."""
    all_chunks = graph.chunks
    eval_k = min(top_k, len(all_chunks))
    rankings: list[list[str]] = []
    for q_text in queries:
        q_vec = embedder.embed(q_text)
        scored = [
            (-SparseDenseRetriever.dense_raw_score(q_vec, chk), chk.chunk_id)
            for chk in all_chunks
        ]
        scored.sort()
        rankings.append([cid for _, cid in scored[:eval_k]])
    return rankings


def _run_sparse_dense_retrieval_only(
    retriever: SparseDenseRetriever,
    queries: Sequence[str],
    top_k: int,
) -> list[list[str]]:
    """Single-pass SparseDenseRetriever workload for apples-to-apples latency comparison."""
    return [
        [sc.chunk.chunk_id for sc in retriever.retrieve_text(q_text, top_k=top_k).ranked_chunks]
        for q_text in queries
    ]


def _benchmark_contract_compliance(runs: int, seed: int) -> dict[str, Any]:
    t_build0 = time.perf_counter()
    scenario = build_contract_compliance_scenario(dim=64, seed=seed)
    graph_build_ms = (time.perf_counter() - t_build0) * 1000.0

    query_texts = tuple(q.query for q in scenario.queries)
    retriever = SparseDenseRetriever(
        scenario.graph,
        attractor=SparseAttractor(tau_topic=0.08, steps=3),
        embedder=scenario.embedder,
        k_dr=3,
        k_basin=2,
        tau_dense=0.05,
    )

    def _workload() -> dict[str, Any]:
        return run_contract_compliance_audit(scenario=scenario, k_dr=3, k_basin=2, top_k=3, steps=3)

    def _retrieval_only() -> list[list[str]]:
        return _run_sparse_dense_retrieval_only(retriever, query_texts, top_k=3)

    def _baseline() -> list[list[str]]:
        return _run_fair_dense_baseline(scenario.graph, scenario.embedder, query_texts, top_k=3)

    samples_ms, uc_out = _time_callable(_workload, runs=runs)
    ret_samples_ms, _ = _time_callable(_retrieval_only, runs=runs)
    base_samples_ms, _ = _time_callable(_baseline, runs=runs)
    peak_kb = _measure_peak_memory_kb(_workload)

    timing = _summarize_timings(samples_ms)
    ret_timing = _summarize_timings(ret_samples_ms)
    base_timing = _summarize_timings(base_samples_ms)
    m = uc_out["metrics"]

    return {
        "slug": UC1_SLUG,
        "runs": runs,
        "mean_ms": timing["mean_ms"],
        "p50_ms": timing["p50_ms"],
        "p95_ms": timing["p95_ms"],
        "ops_per_sec": timing["ops_per_sec"],
        "peak_memory_kb": round(peak_kb, 2),
        "setup_graph_build_ms": round(graph_build_ms, 4),
        "baseline": {
            "name": "raw_dense_topk",
            "mean_ms": base_timing["mean_ms"],
            "p50_ms": base_timing["p50_ms"],
            "p95_ms": base_timing["p95_ms"],
            "ops_per_sec": base_timing["ops_per_sec"],
            "sparse_dense_retrieval_only_mean_ms": ret_timing["mean_ms"],
            "retrieval_latency_ratio_vs_dense": round(
                ret_timing["mean_ms"] / base_timing["mean_ms"]
                if base_timing["mean_ms"] > 0.0
                else 0.0,
                3,
            ),
        },
        "quality_metrics": {
            "queries_evaluated": m["queries_evaluated"],
            "dense_recall_at_k": m["dense_recall_at_k"],
            "fused_recall_at_k": m["fused_recall_at_k"],
            "recall_gain": m["recall_gain"],
            "dense_ndcg_at_k": m["dense_ndcg_at_k"],
            "fused_ndcg_at_k": m["fused_ndcg_at_k"],
            "dense_bridge_recovery_rate": m["dense_bridge_recovery_rate"],
            "fused_bridge_recovery_rate": m["fused_bridge_recovery_rate"],
            "standalone_top1_accuracy": m["standalone_top1_accuracy"],
            "shared_chunk_source_count": m["shared_chunk_source_count"],
        },
    }


def _benchmark_clinical_continuity(runs: int, seed: int) -> dict[str, Any]:
    t_build0 = time.perf_counter()
    scenario = build_clinical_care_scenario(dim=64, seed=seed)
    graph_build_ms = (time.perf_counter() - t_build0) * 1000.0

    query_texts = tuple(q.query for q in scenario.queries)
    retriever = SparseDenseRetriever(
        scenario.graph,
        attractor=SparseAttractor(tau_topic=0.04, steps=4),
        embedder=scenario.embedder,
        k_dr=3,
        k_basin=2,
        tau_dense=0.05,
    )

    def _workload() -> dict[str, Any]:
        return run_clinical_care_continuity(
            scenario=scenario, k_dr=3, k_basin=2, top_k=3, steps=4, tau_topic=0.04
        )

    def _retrieval_only() -> list[list[str]]:
        return _run_sparse_dense_retrieval_only(retriever, query_texts, top_k=3)

    def _baseline() -> list[list[str]]:
        return _run_fair_dense_baseline(scenario.graph, scenario.embedder, query_texts, top_k=3)

    samples_ms, uc_out = _time_callable(_workload, runs=runs)
    ret_samples_ms, _ = _time_callable(_retrieval_only, runs=runs)
    base_samples_ms, _ = _time_callable(_baseline, runs=runs)
    peak_kb = _measure_peak_memory_kb(_workload)

    timing = _summarize_timings(samples_ms)
    ret_timing = _summarize_timings(ret_samples_ms)
    base_timing = _summarize_timings(base_samples_ms)
    m = uc_out["metrics"]

    # Multi-scale O(K^2 T) scaling sweep across 8, 24, and 48 encounter basins.
    scale_runs = runs
    scaling_sweep: list[dict[str, Any]] = []
    for extra in (0, 16, 40):
        sc_scaled = build_clinical_care_scenario(
            dim=64,
            extra_distractor_basins=extra,
            seed=seed,
        )
        sc_qtexts = tuple(q.query for q in sc_scaled.queries)
        sc_ret = SparseDenseRetriever(
            sc_scaled.graph,
            attractor=SparseAttractor(tau_topic=0.04, steps=4),
            embedder=sc_scaled.embedder,
            k_dr=3,
            k_basin=2,
            tau_dense=0.05,
        )
        r_ms, _ = _time_callable(
            lambda ret=sc_ret, qt=sc_qtexts: _run_sparse_dense_retrieval_only(ret, qt, top_k=3),
            runs=scale_runs,
        )
        b_ms, _ = _time_callable(
            lambda sc=sc_scaled, qt=sc_qtexts: _run_fair_dense_baseline(
                sc.graph, sc.embedder, qt, top_k=3
            ),
            runs=scale_runs,
        )
        sc_peak_kb = _measure_peak_memory_kb(
            lambda ret=sc_ret, qt=sc_qtexts: _run_sparse_dense_retrieval_only(ret, qt, top_k=3)
        )
        s_out = run_clinical_care_continuity(
            scenario=sc_scaled, k_dr=3, k_basin=2, top_k=3, steps=4, tau_topic=0.04
        )
        r_timing = _summarize_timings(r_ms)
        b_timing = _summarize_timings(b_ms)
        sm = s_out["metrics"]
        scaling_sweep.append(
            {
                "num_basins": sc_scaled.graph.num_basins,
                "num_chunks": sc_scaled.graph.num_chunks,
                "runs": scale_runs,
                "sparse_dense_mean_ms": r_timing["mean_ms"],
                "sparse_dense_p50_ms": r_timing["p50_ms"],
                "sparse_dense_p95_ms": r_timing["p95_ms"],
                "baseline_dense_mean_ms": b_timing["mean_ms"],
                "baseline_dense_p50_ms": b_timing["p50_ms"],
                "peak_memory_kb": round(sc_peak_kb, 2),
                "dense_recall_at_k": sm["dense_recall_at_k"],
                "unsettled_recall_at_k": sm["unsettled_recall_at_k"],
                "fused_recall_at_k": sm["fused_recall_at_k"],
                "fused_contraindication_recovery_rate": sm["fused_contraindication_recovery_rate"],
                "standalone_top1_accuracy": sm["standalone_top1_accuracy"],
            }
        )

    return {
        "slug": UC2_SLUG,
        "runs": runs,
        "mean_ms": timing["mean_ms"],
        "p50_ms": timing["p50_ms"],
        "p95_ms": timing["p95_ms"],
        "ops_per_sec": timing["ops_per_sec"],
        "peak_memory_kb": round(peak_kb, 2),
        "setup_graph_build_ms": round(graph_build_ms, 4),
        "baseline": {
            "name": "raw_dense_topk",
            "mean_ms": base_timing["mean_ms"],
            "p50_ms": base_timing["p50_ms"],
            "p95_ms": base_timing["p95_ms"],
            "ops_per_sec": base_timing["ops_per_sec"],
            "sparse_dense_retrieval_only_mean_ms": ret_timing["mean_ms"],
            "retrieval_latency_ratio_vs_dense": round(
                ret_timing["mean_ms"] / base_timing["mean_ms"]
                if base_timing["mean_ms"] > 0.0
                else 0.0,
                3,
            ),
        },
        "scaling_sweep": scaling_sweep,
        "quality_metrics": {
            "queries_evaluated": m["queries_evaluated"],
            "dense_recall_at_k": m["dense_recall_at_k"],
            "unsettled_recall_at_k": m["unsettled_recall_at_k"],
            "fused_recall_at_k": m["fused_recall_at_k"],
            "settling_recall_gain_over_t0": m["settling_recall_gain_over_t0"],
            "dense_contraindication_recovery_rate": m["dense_contraindication_recovery_rate"],
            "unsettled_contraindication_recovery_rate": m[
                "unsettled_contraindication_recovery_rate"
            ],
            "fused_contraindication_recovery_rate": m["fused_contraindication_recovery_rate"],
            "standalone_top1_accuracy": m["standalone_top1_accuracy"],
            "mean_gate_associative": m["mean_gate_associative"],
            "mean_gate_standalone": m["mean_gate_standalone"],
        },
    }


def _benchmark_support_calibration(runs: int) -> dict[str, Any]:
    t_build0 = time.perf_counter()
    scenario = build_support_calibration_scenario(dim=64)
    graph_build_ms = (time.perf_counter() - t_build0) * 1000.0

    def _workload() -> dict[str, Any]:
        return run_adaptive_support_calibration(
            scenario=scenario,
            epochs=20,
            learning_rate=1.5,
            k_dr=3,
            k_basin=2,
            top_k=3,
            steps=3,
        )

    def _eval_with_params(params: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        h = evaluate_support_query_set(
            scenario.primary_graph,
            scenario.embedder,
            params,
            scenario.heldout_queries,
            k_dr=3,
            k_basin=2,
            top_k=3,
            steps=3,
            tau_topic=0.08,
            tau_dense=0.05,
        )
        t = evaluate_support_query_set(
            scenario.transfer_graph,
            scenario.embedder,
            params,
            scenario.transfer_queries,
            k_dr=3,
            k_basin=2,
            top_k=3,
            steps=3,
            tau_topic=0.08,
            tau_dense=0.05,
        )
        return h, t

    def _calibration_only() -> Any:
        trainer = SparseDenseRetriever(
            scenario.primary_graph,
            attractor=SparseAttractor(params=scenario.initial_params, tau_topic=0.08, steps=3),
            embedder=scenario.embedder,
            k_dr=3,
            k_basin=2,
            tau_dense=0.05,
        )
        return trainer.calibrate(
            scenario.calibration_examples,
            epochs=20,
            learning_rate=1.5,
            steps=3,
            tau_topic=0.08,
            tau_dense=0.05,
            k_dr=3,
            k_basin=2,
            use_uncertainty_weight=True,
        )

    samples_ms, uc_out = _time_callable(_workload, runs=runs)
    cal_samples_ms, cal_rep = _time_callable(_calibration_only, runs=runs)
    base_samples_ms, _ = _time_callable(lambda: _eval_with_params(scenario.initial_params), runs=runs)
    post_eval_samples_ms, _ = _time_callable(
        lambda: _eval_with_params(cal_rep.calibrated_params), runs=runs
    )
    peak_kb = _measure_peak_memory_kb(_workload)

    timing = _summarize_timings(samples_ms)
    cal_timing = _summarize_timings(cal_samples_ms)
    base_timing = _summarize_timings(base_samples_ms)
    post_eval_timing = _summarize_timings(post_eval_samples_ms)
    m = uc_out["metrics"]

    return {
        "slug": UC3_SLUG,
        "runs": runs,
        "mean_ms": timing["mean_ms"],
        "p50_ms": timing["p50_ms"],
        "p95_ms": timing["p95_ms"],
        "ops_per_sec": timing["ops_per_sec"],
        "peak_memory_kb": round(peak_kb, 2),
        "setup_graph_build_ms": round(graph_build_ms, 4),
        "calibration_only_mean_ms": cal_timing["mean_ms"],
        "ms_per_epoch": round(cal_timing["mean_ms"] / 20.0, 4),
        "post_cal_eval_mean_ms": post_eval_timing["mean_ms"],
        "baseline": {
            "name": "uncalibrated_eval_only",
            "mean_ms": base_timing["mean_ms"],
            "p50_ms": base_timing["p50_ms"],
            "p95_ms": base_timing["p95_ms"],
            "ops_per_sec": base_timing["ops_per_sec"],
            "inference_latency_ratio_vs_uncalibrated": round(
                post_eval_timing["mean_ms"] / base_timing["mean_ms"]
                if base_timing["mean_ms"] > 0.0
                else 0.0,
                3,
            ),
        },
        "quality_metrics": {
            "epochs_run": m["epochs_run"],
            "initial_kl": m["initial_kl"],
            "final_kl": m["final_kl"],
            "kl_reduction": m["kl_reduction"],
            "kl_monotonic": m["kl_monotonic"],
            "pre_cal_heldout_recall_at_k": m["pre_cal_heldout_recall_at_k"],
            "post_cal_heldout_recall_at_k": m["post_cal_heldout_recall_at_k"],
            "pre_cal_transfer_recall_at_k": m["pre_cal_transfer_recall_at_k"],
            "post_cal_transfer_recall_at_k": m["post_cal_transfer_recall_at_k"],
            "pre_cal_heldout_bridge_rate": m["pre_cal_heldout_bridge_rate"],
            "post_cal_heldout_bridge_rate": m["post_cal_heldout_bridge_rate"],
            "pre_cal_transfer_bridge_rate": m["pre_cal_transfer_bridge_rate"],
            "post_cal_transfer_bridge_rate": m["post_cal_transfer_bridge_rate"],
            "standalone_top1_after": m["standalone_top1_after"],
        },
    }


def run_benchmarks(*, runs: int = 12, seed: int = 42) -> dict[str, Any]:
    """Execute offline benchmarks for all 3 use cases and return structured results."""
    runs = _validate_int_arg(runs, "runs", minimum=1)
    seed = _validate_int_arg(seed, "seed")

    entries = [
        _benchmark_contract_compliance(runs=runs, seed=seed),
        _benchmark_clinical_continuity(runs=runs, seed=seed),
        _benchmark_support_calibration(runs=runs),
    ]
    return {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "runs": runs,
            "seed": seed,
        },
        "benchmarks": entries,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline latency, memory, scaling, and quality benchmarks for use_cases.",
    )
    parser.add_argument(
        "--runs",
        type=_positive_int,
        default=12,
        help="Number of timed iterations per use case after warmup (default: 12).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed for scaling distractors (default: 42).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON benchmark output to stdout.",
    )
    return parser


def _format_human(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    lines = [
        "=== Offline Use-Case Benchmarks: sparse-dense-memory-graph ===",
        f"Python {env['python_version']} ({env['platform']}) | runs={env['runs']} | seed={env['seed']}",
        "",
    ]
    for b in payload["benchmarks"]:
        base = b["baseline"]
        ratio_note = ""
        if "retrieval_latency_ratio_vs_dense" in base:
            ratio_note = (
                f", ret_only={base['sparse_dense_retrieval_only_mean_ms']:.2f}ms "
                f"({base['retrieval_latency_ratio_vs_dense']:.2f}x dense)"
            )
        lines.append(
            f"- {b['slug']}: mean={b['mean_ms']:.2f}ms, p50={b['p50_ms']:.2f}ms, "
            f"p95={b['p95_ms']:.2f}ms, ops/s={b['ops_per_sec']:.1f}, "
            f"peak_mem={b['peak_memory_kb']:.1f} KiB "
            f"(baseline {base['name']}={base['mean_ms']:.2f}ms{ratio_note})"
        )
        if "scaling_sweep" in b:
            sweep_parts = [
                f"K={row['num_basins']}: SA={row['sparse_dense_mean_ms']:.2f}ms vs "
                f"dense={row['baseline_dense_mean_ms']:.2f}ms "
                f"(fused_R@3={row['fused_recall_at_k']:.2f}, contra={row['fused_contraindication_recovery_rate']:.2f})"
                for row in b["scaling_sweep"]
            ]
            lines.append("  scaling: " + " | ".join(sweep_parts))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = run_benchmarks(runs=args.runs, seed=args.seed)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=False))
    else:
        print(_format_human(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
