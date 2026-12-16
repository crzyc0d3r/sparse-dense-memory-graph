"""Tests for analytical gradients, dense-to-sparse calibration, offline LLM adapter, and CLI."""

from __future__ import annotations

import http.client
import io
import json
import math
import os
import subprocess
import sys
import unittest
from unittest.mock import patch
import urllib.error

from sparse_dense_memory import (
    AdapterParameters,
    CalibrationExample,
    Chunk,
    MemoryLLMAdapter,
    SparseAttractor,
    SparseDenseRetriever,
    TopicBasin,
    TopicGraph,
    build_multihop_benchmark,
    kl_divergence,
)
from sparse_dense_memory.cli import main as cli_main, run_benchmark_pipeline


class _FakeHTTPResponse:
    """Deterministic in-memory mock response for urllib.request.urlopen tests."""

    def __init__(
        self,
        body_bytes: bytes | None = None,
        read_exc: BaseException | None = None,
    ) -> None:
        self._body = body_bytes if body_bytes is not None else b""
        self._read_exc = read_exc

    def read(self) -> bytes:
        if self._read_exc is not None:
            raise self._read_exc
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


class TestDenseToSparseCalibration(unittest.TestCase):
    def _build_calibration_graph(self) -> tuple[TopicGraph, tuple[float, ...]]:
        c_a = Chunk("c_a", "basin_a", "Broad intake note", (0.8, 0.0, 0.6))
        basin_a = TopicBasin(
            "basin_a",
            "Intake topic",
            (0.98, 0.20, 0.0),
            chunks=(c_a,),
            confidence=0.85,
            metadata={"session_id": "s_cal_1", "entities": ["ticket-9"]},
        )

        c_b_gold = Chunk("c_b_gold", "basin_b", "Specific detail fix", (0.7071, 0.7071, 0.0))
        basin_b = TopicBasin(
            "basin_b",
            "Broad maintenance session",
            (0.05, 0.10, 0.99),
            chunks=(c_b_gold,),
            confidence=0.96,
            metadata={"prev_session": "s_cal_1", "entities": ["ticket-9"]},
        )

        c_c = Chunk("c_c", "basin_c", "Unrelated note", (-0.6, -0.2, 0.77))
        basin_c = TopicBasin(
            "basin_c",
            "Unrelated topic",
            (-0.6, -0.2, 0.77),
            chunks=(c_c,),
            confidence=0.50,
            metadata={"session_id": "s_other"},
        )

        graph = TopicGraph((basin_a, basin_b, basin_c))
        query = (0.7071, 0.7071, 0.0)
        return graph, query

    def test_analytical_gradients_match_central_finite_differences(self) -> None:
        graph, query = self._build_calibration_graph()
        target = (0.20, 0.75, 0.05)

        regimes = [
            AdapterParameters(),
            AdapterParameters(w_threshold=(0.0, 0.0, 0.0, 0.0, 0.0, 15.0), theta_scale=10.0),
        ]
        for params in regimes:
            att = SparseAttractor(params=params, tau_topic=0.12, steps=3, damping=0.65)
            loss, analytic_grad, _ = att.kl_loss_and_gradients(graph, query, target, params=params)
            self.assertGreater(loss, 0.0)

            base_flat = list(params.to_flat_vector())
            eps = 1e-6
            for idx in range(len(base_flat)):
                plus_flat = list(base_flat)
                minus_flat = list(base_flat)
                plus_flat[idx] += eps
                minus_flat[idx] -= eps

                loss_plus, _, _ = att.kl_loss_and_gradients(
                    graph,
                    query,
                    target,
                    params=AdapterParameters.from_flat_vector(
                        plus_flat, theta_scale=params.theta_scale
                    ),
                )
                loss_minus, _, _ = att.kl_loss_and_gradients(
                    graph,
                    query,
                    target,
                    params=AdapterParameters.from_flat_vector(
                        minus_flat, theta_scale=params.theta_scale
                    ),
                )
                fd_grad = (loss_plus - loss_minus) / (2.0 * eps)
                self.assertAlmostEqual(
                    analytic_grad[idx],
                    fd_grad,
                    places=5,
                    msg=f"Gradient mismatch at parameter index {idx}",
                )

    def test_dense_to_sparse_calibration_reduces_kl_and_aligns_evidence_basin(self) -> None:
        graph, query = self._build_calibration_graph()
        uncalibrated = AdapterParameters(
            raw_eta_assoc=-3.0,
            raw_beta=1.2,
        )
        att = SparseAttractor(params=uncalibrated, tau_topic=0.12, steps=3)
        retriever = SparseDenseRetriever(
            graph,
            attractor=att,
            k_dr=3,
            k_basin=2,
            tau_dense=0.05,
        )

        before = retriever.retrieve(query)
        d_feedback = before.dense_basin_feedback
        self.assertAlmostEqual(math.fsum(d_feedback), 1.0, places=12)
        self.assertGreater(d_feedback[1], d_feedback[0])
        self.assertGreater(d_feedback[1], d_feedback[2])

        p_b_before = before.attractor.posterior[1]
        kl_before = kl_divergence(d_feedback, before.attractor.posterior)

        report = retriever.calibrate(
            [query],
            epochs=15,
            learning_rate=0.8,
            steps=3,
            tau_topic=0.12,
            tau_dense=0.05,
        )

        for prev_kl, next_kl in zip(report.kl_history, report.kl_history[1:]):
            self.assertLessEqual(next_kl, prev_kl + 1e-12)
        self.assertLess(report.final_kl, report.initial_kl)

        after = retriever.retrieve(query)
        p_b_after = after.attractor.posterior[1]
        kl_after = kl_divergence(d_feedback, after.attractor.posterior)

        self.assertGreater(p_b_after, p_b_before)
        self.assertLess(kl_after, kl_before)

    def test_supervised_full_pool_string_coercion_and_invalid_calibration_inputs(self) -> None:
        graph, query = self._build_calibration_graph()
        retriever = SparseDenseRetriever(
            graph,
            attractor=SparseAttractor(tau_topic=0.12, steps=2),
            k_dr=3,
            k_basin=2,
        )
        ex = CalibrationExample(
            query_embedding=query,
            gold_chunk_ids=("c_b_gold",),
            alpha=0.8,
            is_associative_query=True,
        )
        report = retriever.calibrate(
            [ex, "Specific detail fix maintenance query"],
            epochs=8,
            learning_rate=0.5,
            use_full_pool_feedback=True,
            use_uncertainty_weight=True,
        )
        self.assertLess(report.final_kl, report.initial_kl)

        # Bare-string gold_chunk_ids rejected
        with self.assertRaises(ValueError):
            CalibrationExample(
                query_embedding=query,
                gold_chunk_ids="c_b_gold",  # type: ignore[arg-type]
            )

        # Bare-string examples rejected without mutating attractor.params
        params_snapshot = retriever.attractor.params
        with self.assertRaises(ValueError):
            retriever.calibrate("checkout_latency", epochs=2)  # type: ignore[arg-type]
        self.assertEqual(retriever.attractor.params, params_snapshot)

        # Unknown gold_chunk_ids rejected
        with self.assertRaises(ValueError):
            retriever.calibrate(
                [CalibrationExample(query_embedding=query, gold_chunk_ids=("DOES_NOT_EXIST",))],
                epochs=2,
            )


class TestOfflineLLMAdapterAndCLI(unittest.TestCase):
    def test_llm_adapter_timeout_validation_and_offline_stripped_keys(self) -> None:
        for invalid_timeout in (float("nan"), float("inf"), float("-inf"), True, False, 0.0, -2.5):
            with self.assertRaises(ValueError):
                MemoryLLMAdapter(timeout_seconds=invalid_timeout)  # type: ignore[arg-type]

        adapter = MemoryLLMAdapter(
            env={"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "   "},
        )
        self.assertEqual(
            adapter.active_provider(),
            ("offline-extractive", "deterministic-extractive-v1"),
        )

        c1 = Chunk("c1", "b1", "Project Atlas checkout API latency spiked to 4.2s.", (1.0, 0.0))
        c2 = Chunk("c2", "b2", "PgBouncer default_pool_size raised to 192 fixed stalls.", (0.0, 1.0))

        with patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("Network access must not occur in offline mode"),
        ):
            summary = adapter.summarize_basin([c1, c2])
            self.assertIn("Project Atlas", summary)

            syn = adapter.synthesize_answer("How was Project Atlas latency fixed?", [c1, c2])
            self.assertFalse(syn.used_live_api)
            self.assertEqual(syn.provider, "offline-extractive")
            self.assertEqual(syn.cited_chunk_ids, ("c1", "c2"))
            self.assertIn("[c1]", syn.answer)
            self.assertIn("[c2]", syn.answer)

    def test_llm_adapter_mocked_live_parsers_and_malformed_payload_fallback(self) -> None:
        c1 = Chunk("c1", "b1", "Fallback evidence statement.", (1.0, 0.0))

        oa_adapter = MemoryLLMAdapter(env={"OPENAI_API_KEY": "sk-unit-test"})
        self.assertEqual(oa_adapter.active_provider(), ("openai", "gpt-4o-mini"))

        ant_adapter = MemoryLLMAdapter(env={"ANTHROPIC_API_KEY": "sk-ant-unit-test"})
        self.assertEqual(ant_adapter.active_provider(), ("anthropic", "claude-3-5-sonnet-latest"))

        # Valid mocked OpenAI response path
        valid_oa = _FakeHTTPResponse(
            b'{"choices": [{"message": {"content": "OpenAI grounded synthesis [c1]."}}]}'
        )
        with patch("urllib.request.urlopen", return_value=valid_oa):
            self.assertEqual(oa_adapter.summarize_basin([c1]), "OpenAI grounded synthesis [c1].")
            syn_oa = oa_adapter.synthesize_answer("What happened?", [c1])
            self.assertTrue(syn_oa.used_live_api)
            self.assertEqual(syn_oa.provider, "openai")
            self.assertEqual(syn_oa.answer, "OpenAI grounded synthesis [c1].")

        # Valid mocked Anthropic response path
        valid_ant = _FakeHTTPResponse(
            b'{"content": [{"type": "text", "text": "Anthropic grounded synthesis [c1]."}]}'
        )
        with patch("urllib.request.urlopen", return_value=valid_ant):
            self.assertEqual(ant_adapter.summarize_basin([c1]), "Anthropic grounded synthesis [c1].")
            syn_ant = ant_adapter.synthesize_answer("What happened?", [c1])
            self.assertTrue(syn_ant.used_live_api)
            self.assertEqual(syn_ant.provider, "anthropic")
            self.assertEqual(syn_ant.answer, "Anthropic grounded synthesis [c1].")

        # Malformed payloads & mid-stream errors fall back cleanly when fallback_on_error=True,
        # and propagate exceptions when fallback_on_error=False
        oa_strict = MemoryLLMAdapter(
            env={"OPENAI_API_KEY": "sk-unit-test"},
            fallback_on_error=False,
        )
        ant_strict = MemoryLLMAdapter(
            env={"ANTHROPIC_API_KEY": "sk-ant-unit-test"},
            fallback_on_error=False,
        )
        faulty_cases = [
            (oa_adapter, oa_strict, _FakeHTTPResponse(b'{"choices": []}')),
            (
                oa_adapter,
                oa_strict,
                _FakeHTTPResponse(b'{"choices": [{"message": {"content": null}}]}'),
            ),
            (oa_adapter, oa_strict, _FakeHTTPResponse(b'{"choices": null}')),
            (oa_adapter, oa_strict, _FakeHTTPResponse(b"[]")),
            (ant_adapter, ant_strict, _FakeHTTPResponse(b'{"content": null}')),
            (ant_adapter, ant_strict, _FakeHTTPResponse(b"[]")),
            (
                oa_adapter,
                oa_strict,
                _FakeHTTPResponse(read_exc=http.client.IncompleteRead(b"partial", 64)),
            ),
            (
                oa_adapter,
                oa_strict,
                _FakeHTTPResponse(read_exc=ConnectionResetError("reset during read")),
            ),
            (
                ant_adapter,
                ant_strict,
                _FakeHTTPResponse(read_exc=urllib.error.URLError("simulated offline")),
            ),
        ]
        for safe_ad, strict_ad, fake_resp in faulty_cases:
            with patch("urllib.request.urlopen", return_value=fake_resp):
                syn_fb = safe_ad.synthesize_answer("What happened?", [c1])
                self.assertFalse(syn_fb.used_live_api)
                self.assertEqual(syn_fb.provider, "offline-extractive")
                self.assertIn("Fallback evidence statement", syn_fb.answer)

                sum_fb = safe_ad.summarize_basin([c1])
                self.assertIn("Fallback evidence statement", sum_fb)

                with self.assertRaises(Exception):
                    strict_ad.synthesize_answer("What happened?", [c1])

    def test_readme_command_3_preserves_multihop_bridge_after_calibration(self) -> None:
        """Regression test for exact README Command #3 (`--steps 5 --k-dr 3 --k-basin 2
        --calibrate-epochs 12`) and multi-step calibration sweep.
        """
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = cli_main(
                [
                    "--offline",
                    "--steps",
                    "5",
                    "--k-dr",
                    "3",
                    "--k-basin",
                    "2",
                    "--calibrate-epochs",
                    "12",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(
            set(payload["attractor"]["selected_basins"]),
            {"topic_checkout_latency", "topic_pgbouncer_pool"},
        )
        self.assertFalse(payload["metrics"]["bridge_chunk_in_dense_topk"])
        self.assertTrue(payload["metrics"]["bridge_chunk_in_fused_topk"])
        self.assertEqual(payload["metrics"]["fused_recall_at_3"], 1.0)
        self.assertLess(
            payload["calibration"]["final_kl"],
            payload["calibration"]["initial_kl"],
        )

        # Also verify across steps = 1, 3, 5, 8
        for step_val in (1, 3, 5, 8):
            rep = run_benchmark_pipeline(
                steps=step_val,
                k_dr=3,
                k_basin=2,
                calibrate_epochs=12,
                force_offline=True,
            )
            self.assertTrue(
                rep["metrics"]["bridge_chunk_in_fused_topk"],
                msg=f"Bridge lost at steps={step_val}",
            )
            self.assertEqual(rep["metrics"]["fused_recall_at_3"], 1.0)
            self.assertLess(rep["calibration"]["final_kl"], rep["calibration"]["initial_kl"])

    def test_cli_human_report_topk_truncation_custom_query_and_pipeline_validation(self) -> None:
        # 1. Human-readable non-JSON report formatting
        human_buf = io.StringIO()
        with patch("sys.stdout", human_buf):
            rc_human = cli_main(["--offline", "--calibrate-epochs", "4"])
        self.assertEqual(rc_human, 0)
        human_out = human_buf.getvalue()
        self.assertIn("=== Bidirectional Sparse-Dense Memory Graph ===", human_out)
        self.assertIn("1. Sparse Attractor Topic Settling", human_out)
        self.assertIn("3. Bidirectional Sparse-Dense Adaptive Fusion Ranking:", human_out)
        self.assertIn("4. Dense-to-Sparse Offline Calibration", human_out)
        self.assertIn("5. QA Synthesis", human_out)

        # 2. --top-k 1 display truncation must NOT truncate @3 retrieval metrics
        buf_topk1 = io.StringIO()
        with patch("sys.stdout", buf_topk1):
            rc_topk1 = cli_main(
                ["--offline", "--top-k", "1", "--k-dr", "3", "--calibrate-epochs", "0", "--json"]
            )
        self.assertEqual(rc_topk1, 0)
        p_topk1 = json.loads(buf_topk1.getvalue())
        self.assertEqual(len(p_topk1["ranked_chunks"]), 1)
        self.assertTrue(p_topk1["metrics"]["bridge_chunk_in_fused_topk"])
        self.assertEqual(p_topk1["metrics"]["fused_recall_at_3"], 1.0)

        # 3. Custom --query ranks target chunk #1 and omits default-benchmark gold bridge keys
        buf_custom = io.StringIO()
        with patch("sys.stdout", buf_custom):
            rc_custom = cli_main(
                [
                    "--offline",
                    "--query",
                    "How do payment webhooks handle dead-letter replay?",
                    "--top-k",
                    "2",
                    "--json",
                ]
            )
        self.assertEqual(rc_custom, 0)
        p_custom = json.loads(buf_custom.getvalue())
        self.assertEqual(p_custom["ranked_chunks"][0]["chunk_id"], "chk_webhook_dlq")
        self.assertNotIn("bridge_chunk_in_dense_topk", p_custom["metrics"])
        self.assertNotIn("bridge_chunk_in_fused_topk", p_custom["metrics"])

        # 4. Direct run_benchmark_pipeline validation
        rep_s0 = run_benchmark_pipeline(steps=0, force_offline=True)
        self.assertEqual(rep_s0["config"]["calibrate_epochs"], 0)
        self.assertIsNone(rep_s0["calibration"])

        with self.assertRaises(ValueError):
            run_benchmark_pipeline(calibrate_epochs=-5, force_offline=True)
        with self.assertRaises(ValueError):
            run_benchmark_pipeline(steps=0, calibrate_epochs=3, force_offline=True)
        with self.assertRaises(ValueError):
            run_benchmark_pipeline(query="   ", force_offline=True)

        # 5. Invalid CLI flags exit non-zero cleanly via argparse
        invalid_arg_sets = [
            ["--k-dr", "0"],
            ["--k-basin", "-1"],
            ["--tau-topic", "0"],
            ["--tau-dense", "-0.1"],
            ["--steps", "-2"],
            ["--calibrate-epochs", "-1"],
            ["--steps", "0", "--calibrate-epochs", "4"],
            ["--query", "   "],
        ]
        for bad_args in invalid_arg_sets:
            with patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(bad_args)
                self.assertNotEqual(ctx.exception.code, 0)

        # 6. Subprocess execution with stripped API keys
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        clean_env = dict(os.environ)
        clean_env["OPENAI_API_KEY"] = ""
        clean_env["ANTHROPIC_API_KEY"] = ""
        clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "sparse_dense_memory", "--json"],
            cwd=repo_root,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        sub_payload = json.loads(proc.stdout)
        self.assertEqual(sub_payload["synthesis"]["provider"], "offline-extractive")

    def test_pythonhashseed_determinism_and_empty_bank_retrieval(self) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        outputs: list[str] = []
        for seed in ("17", "99991"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = seed
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["OPENAI_API_KEY"] = ""
            env["ANTHROPIC_API_KEY"] = ""
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "sparse_dense_memory", "--json", "--offline"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])

        empty_retriever = SparseDenseRetriever(TopicGraph(()))
        empty_res = empty_retriever.retrieve((1.0, 0.0))
        self.assertEqual(empty_res.ranked_chunks, ())
        self.assertEqual(empty_res.dense_basin_feedback, ())

        chunkless_graph = TopicGraph((TopicBasin("b_empty", "no chunks", (1.0, 0.0)),))
        chunkless_res = SparseDenseRetriever(chunkless_graph).retrieve((1.0, 0.0))
        self.assertEqual(chunkless_res.ranked_chunks, ())
        self.assertEqual(chunkless_res.dense_basin_feedback, (0.0,))

        bench = build_multihop_benchmark(dim=64)
        self.assertEqual(bench.graph.num_basins, 6)


if __name__ == "__main__":
    unittest.main()
