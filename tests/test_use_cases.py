"""Comprehensive unit, causation, isolation, and benchmark tests for `use_cases` and `benchmarks`."""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from sparse_dense_memory import (
    CalibrationExample,
    Chunk,
    DeterministicEmbedder,
    SparseDenseRetriever,
    TopicBasin,
    TopicGraph,
    ndcg_at_k,
    recall_at_k,
)
from benchmarks.bench_use_cases import _percentile, main as bench_main, run_benchmarks
from use_cases import (
    ClinicalCareScenario,
    ClinicalQuerySpec,
    ComplianceQuerySpec,
    ComplianceScenario,
    SupportCalibrationScenario,
    SupportEvalQuery,
    build_clinical_care_scenario,
    build_contract_compliance_scenario,
    build_support_calibration_scenario,
    evaluate_support_query_set,
    run_adaptive_support_calibration,
    run_all_use_cases,
    run_clinical_care_continuity,
    run_contract_compliance_audit,
)
from use_cases.__main__ import main as use_cases_main


def _offline_env(hash_seed: str | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if hash_seed is not None:
        env["PYTHONHASHSEED"] = hash_seed
    return env


class TestContractComplianceAudit(unittest.TestCase):
    def test_end_to_end_metrics_shared_rho_and_independent_metric_oracle(self) -> None:
        scenario = build_contract_compliance_scenario(dim=64, seed=42)
        out = run_contract_compliance_audit(scenario=scenario, k_dr=3, k_basin=2, top_k=3, steps=3)

        self.assertEqual(out["slug"], "contract_compliance_audit")
        m = out["metrics"]
        self.assertEqual(m["num_basins"], 8)
        self.assertEqual(m["num_chunks"], 14)
        self.assertEqual(m["eval_k"], 3)
        self.assertEqual(m["queries_evaluated"], 4)
        self.assertEqual(m["associative_queries"], 2)
        self.assertEqual(m["standalone_queries"], 2)
        self.assertAlmostEqual(m["dense_bridge_recovery_rate"], 0.0, places=6)
        self.assertAlmostEqual(m["fused_bridge_recovery_rate"], 1.0, places=6)
        self.assertAlmostEqual(m["dense_recall_at_k"], 0.75, places=6)
        self.assertAlmostEqual(m["fused_recall_at_k"], 1.0, places=6)
        self.assertAlmostEqual(m["recall_gain"], 0.25, places=6)
        self.assertGreater(m["fused_ndcg_at_k"], m["dense_ndcg_at_k"])
        self.assertGreaterEqual(m["fused_ndcg_at_k"], 0.95)
        self.assertAlmostEqual(
            m["ndcg_gain"],
            round(m["fused_ndcg_at_k"] - m["dense_ndcg_at_k"], 6),
            places=6,
        )
        self.assertAlmostEqual(m["standalone_top1_accuracy"], 1.0, places=6)
        self.assertGreater(m["mean_bridge_posterior_gain"], 0.03)
        self.assertEqual(m["shared_chunk_source_count"], 2)

        # Shared multi-basin clause rho_i(c) verification
        shared = out["result"]["shared_clause_audit"]
        self.assertEqual(shared["shared_chunk_id"], "chk_shared_governance_notice")
        self.assertEqual(
            shared["source_basin_ids"],
            ["basin_msa_residency", "basin_dpa_subprocessor"],
        )
        self.assertEqual(
            shared["rho_weights"],
            {"basin_msa_residency": 0.5, "basin_dpa_subprocessor": 0.5},
        )
        self.assertAlmostEqual(shared["rho_sum"], 1.0, places=6)

        # Verify live D2S dense_basin_feedback splits mass non-uniformly across shared clause basins
        live_ret = SparseDenseRetriever(scenario.graph, embedder=scenario.embedder, k_dr=3, k_basin=2)
        live_shared_res = live_ret.retrieve_text(
            "Formal compliance notices under Amendment-42 Meridian General Counsel joint governance register"
        )
        fb_dict = live_shared_res.dense_feedback_dict()
        self.assertAlmostEqual(math.fsum(live_shared_res.dense_basin_feedback), 1.0, places=12)
        self.assertGreater(fb_dict["basin_msa_residency"], 0.25)
        self.assertGreater(fb_dict["basin_dpa_subprocessor"], 0.25)

        # Independently cross-check every per-query Recall@3, NDCG@3, citations, and bridge lift
        spec_by_id = {q.query_id: q for q in scenario.queries}
        audits = out["result"]["query_audits"]
        self.assertEqual(len(audits), 4)
        for rec in audits:
            qspec = spec_by_id[rec["query_id"]]
            self.assertAlmostEqual(
                rec["dense_recall_at_k"],
                round(recall_at_k(rec["dense_topk_ids"], qspec.gold_chunk_ids, 3), 6),
                places=6,
            )
            self.assertAlmostEqual(
                rec["fused_recall_at_k"],
                round(recall_at_k(rec["fused_topk_ids"], qspec.gold_chunk_ids, 3), 6),
                places=6,
            )
            self.assertAlmostEqual(
                rec["dense_ndcg_at_k"],
                round(ndcg_at_k(rec["dense_topk_ids"], qspec.gold_chunk_ids, 3), 6),
                places=6,
            )
            self.assertAlmostEqual(
                rec["fused_ndcg_at_k"],
                round(ndcg_at_k(rec["fused_topk_ids"], qspec.gold_chunk_ids, 3), 6),
                places=6,
            )
            if qspec.query_type == "associative":
                # Bidirectional dense+sparse fusion keeps direct gold clause at Rank #1
                self.assertEqual(rec["fused_topk_ids"][0], qspec.gold_chunk_ids[0])
                self.assertFalse(rec["bridge_recovered_dense"])
                self.assertTrue(rec["bridge_recovered_fused"])
                self.assertGreater(rec["bridge_posterior_prob"], rec["bridge_prior_prob"])
                self.assertIn(qspec.bridge_chunk_id, rec["cited_chunk_ids"])
                self.assertIn(f"[{qspec.bridge_chunk_id}]", rec["compliance_brief"])
            else:
                self.assertEqual(rec["fused_topk_ids"][0], qspec.gold_chunk_ids[0])
                self.assertEqual(rec["cited_chunk_ids"], [qspec.gold_chunk_ids[0]])
                self.assertFalse(rec["bridge_recovered_dense"])
                self.assertFalse(rec["bridge_recovered_fused"])

        # Associative-only scenario reports standalone_top1_accuracy as None (never vacuous 1.0)
        assoc_only = ComplianceScenario(
            scenario.graph,
            scenario.embedder,
            tuple(q for q in scenario.queries if q.query_type == "associative"),
            shared_chunk_id=scenario.shared_chunk_id,
        )
        assoc_out = run_contract_compliance_audit(scenario=assoc_only)
        self.assertEqual(assoc_out["metrics"]["standalone_queries"], 0)
        self.assertIsNone(assoc_out["metrics"]["standalone_top1_accuracy"])

    def test_causation_zero_steps_loses_bridges_and_extra_distractors_scale(self) -> None:
        # Without recurrent settling (steps=0), bridge recovery and posterior gain collapse
        out_t0 = run_contract_compliance_audit(steps=0)
        self.assertLess(out_t0["metrics"]["fused_bridge_recovery_rate"], 1.0)
        self.assertAlmostEqual(out_t0["metrics"]["mean_bridge_posterior_gain"], 0.0, places=12)

        # Deterministic extra distractor scaling
        sc_a = build_contract_compliance_scenario(extra_distractor_basins=10, seed=7)
        sc_b = build_contract_compliance_scenario(extra_distractor_basins=10, seed=7)
        sc_c = build_contract_compliance_scenario(extra_distractor_basins=10, seed=99)
        self.assertEqual(sc_a.graph.num_basins, 18)
        self.assertEqual(
            [b.summary for b in sc_a.graph.basins],
            [b.summary for b in sc_b.graph.basins],
        )
        self.assertNotEqual(
            [b.summary for b in sc_a.graph.basins],
            [b.summary for b in sc_c.graph.basins],
        )

    def test_validation_errors_and_state_isolation(self) -> None:
        first = run_contract_compliance_audit(seed=42)
        first["metrics"]["fused_recall_at_k"] = -999.0
        first["result"]["query_audits"].clear()
        second = run_contract_compliance_audit(seed=42)
        self.assertAlmostEqual(second["metrics"]["fused_recall_at_k"], 1.0, places=6)
        self.assertEqual(len(second["result"]["query_audits"]), 4)

        for bad_kwargs in (
            {"k_dr": 0},
            {"k_dr": True},
            {"k_basin": 0},
            {"top_k": 0},
            {"steps": -1},
            {"tau_topic": 0.0},
            {"tau_topic": float("nan")},
            {"tau_dense": -0.1},
            {"dim": 1},
            {"extra_distractor_basins": -1},
            {"seed": True},
            {"scenario": "not_a_scenario"},
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_kwargs}"):
                run_contract_compliance_audit(**bad_kwargs)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            ComplianceQuerySpec("q1", "query", "chk_1", "standalone")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ComplianceQuerySpec("q1", "query", (), "standalone")
        with self.assertRaises(ValueError):
            ComplianceQuerySpec("q1", "query", ("chk_1",), "invalid_type")
        with self.assertRaises(ValueError):
            ComplianceQuerySpec("q1", "query", ("chk_1",), "associative")

        emb = DeterministicEmbedder(dim=16)
        c1 = Chunk("c1", "b1", "text", emb.embed("text"))
        g = TopicGraph((TopicBasin("b1", "sum", emb.embed("sum"), chunks=(c1,)),))
        with self.assertRaises(ValueError):
            ComplianceScenario(TopicGraph(()), emb, ())
        with self.assertRaises(ValueError):
            ComplianceScenario(
                g,
                DeterministicEmbedder(dim=32),
                (ComplianceQuerySpec("q1", "text", ("c1",), "standalone"),),
            )
        with self.assertRaises(ValueError):
            ComplianceScenario(
                g,
                emb,
                (ComplianceQuerySpec("q1", "text", ("missing_chunk",), "standalone"),),
            )
        with self.assertRaises(ValueError):
            ComplianceScenario(
                g,
                emb,
                (
                    ComplianceQuerySpec("dup", "text", ("c1",), "standalone"),
                    ComplianceQuerySpec("dup", "text 2", ("c1",), "standalone"),
                ),
            )
        # Custom scenario with shared_chunk_id=None works cleanly
        custom_sc = ComplianceScenario(
            g,
            emb,
            (ComplianceQuerySpec("q_cust", "text", ("c1",), "standalone"),),
            shared_chunk_id=None,
        )
        custom_out = run_contract_compliance_audit(scenario=custom_sc, k_dr=1, k_basin=1, top_k=1)
        self.assertIsNone(custom_out["result"]["shared_clause_audit"]["shared_chunk_id"])
        self.assertEqual(custom_out["metrics"]["shared_chunk_source_count"], 0)
        self.assertAlmostEqual(custom_out["metrics"]["standalone_top1_accuracy"], 1.0, places=6)

        with self.assertRaises(ValueError):
            ComplianceScenario(
                g,
                emb,
                (ComplianceQuerySpec("q1", "text", ("c1",), "standalone"),),
                shared_chunk_id="nonexistent",
            )


class TestClinicalCareContinuity(unittest.TestCase):
    def test_three_way_ablation_gate_behavior_and_confidence_reliability(self) -> None:
        scenario = build_clinical_care_scenario(dim=64, seed=42)
        out = run_clinical_care_continuity(scenario=scenario)

        self.assertEqual(out["slug"], "clinical_care_continuity")
        m = out["metrics"]
        self.assertEqual(m["num_basins"], 8)
        self.assertEqual(m["num_chunks"], 15)
        self.assertEqual(m["explicit_associative_edges"], 2)
        self.assertEqual(m["settling_steps"], 4)

        # 3-way ablation: Dense == T=0 < T=4 Settled
        self.assertAlmostEqual(m["dense_recall_at_k"], 0.75, places=6)
        self.assertAlmostEqual(m["unsettled_recall_at_k"], 0.75, places=6)
        self.assertAlmostEqual(m["fused_recall_at_k"], 1.0, places=6)
        self.assertAlmostEqual(m["settling_recall_gain_over_t0"], 0.25, places=6)
        self.assertGreater(m["fused_ndcg_at_k"], m["unsettled_ndcg_at_k"])
        self.assertGreaterEqual(m["fused_ndcg_at_k"], 0.95)
        self.assertAlmostEqual(m["dense_contraindication_recovery_rate"], 0.0, places=6)
        self.assertAlmostEqual(m["unsettled_contraindication_recovery_rate"], 0.0, places=6)
        self.assertAlmostEqual(m["fused_contraindication_recovery_rate"], 1.0, places=6)
        self.assertAlmostEqual(m["standalone_top1_accuracy"], 1.0, places=6)

        # Settling posterior lift, adaptive gate separation, and confidence-driven reliability
        self.assertGreater(m["mean_settling_posterior_lift"], 0.01)
        self.assertGreater(m["mean_gate_associative"], m["mean_gate_standalone"])
        self.assertGreater(m["mean_verified_vs_prelim_reliability_gap"], 0.05)

        spec_by_id = {q.query_id: q for q in scenario.queries}
        recs = out["result"]["encounter_reconciliations"]
        self.assertEqual(len(recs), 4)
        for rec in recs:
            qspec = spec_by_id[rec["query_id"]]
            self.assertAlmostEqual(
                rec["dense_recall_at_k"],
                round(recall_at_k(rec["dense_topk_ids"], qspec.gold_chunk_ids, 3), 6),
                places=6,
            )
            self.assertAlmostEqual(
                rec["unsettled_recall_at_k"],
                round(recall_at_k(rec["unsettled_topk_ids"], qspec.gold_chunk_ids, 3), 6),
                places=6,
            )
            self.assertAlmostEqual(
                rec["fused_recall_at_k"],
                round(recall_at_k(rec["fused_topk_ids"], qspec.gold_chunk_ids, 3), 6),
                places=6,
            )
            self.assertGreater(rec["mean_gate_weight"], 0.0)
            self.assertLess(rec["mean_gate_weight"], 1.0)
            self.assertGreater(rec["dense_uncertainty"], 0.0)
            self.assertLess(rec["dense_uncertainty"], 1.0)
            self.assertGreaterEqual(rec["attractor_uncertainty"], 0.0)
            self.assertLessEqual(rec["attractor_uncertainty"], 1.0)
            if qspec.query_type == "associative":
                self.assertEqual(rec["fused_topk_ids"][0], qspec.gold_chunk_ids[0])
                self.assertFalse(rec["contraindication_recovered_dense"])
                self.assertFalse(rec["contraindication_recovered_unsettled"])
                self.assertTrue(rec["contraindication_recovered_fused"])
                self.assertGreater(
                    rec["contraindication_posterior_prob"],
                    rec["contraindication_prior_prob"],
                )
                self.assertGreater(rec["contraindication_reliability_control"], 0.5)
                self.assertIn(qspec.contraindication_chunk_id, rec["cited_chunk_ids"])
                self.assertIn(f"[{qspec.contraindication_chunk_id}]", rec["clinical_handoff"])
            else:
                self.assertEqual(rec["fused_topk_ids"][0], qspec.gold_chunk_ids[0])
                self.assertEqual(rec["cited_chunk_ids"], [qspec.gold_chunk_ids[0]])

        # Associative-only clinical workload reports standalone_top1_accuracy as None
        assoc_only = ClinicalCareScenario(
            scenario.graph,
            scenario.embedder,
            tuple(q for q in scenario.queries if q.query_type == "associative"),
            associative_edge_count=scenario.associative_edge_count,
        )
        self.assertIsNone(run_clinical_care_continuity(scenario=assoc_only)["metrics"]["standalone_top1_accuracy"])

    def test_causation_removing_associative_edges_breaks_recovery_and_scaling_holds(self) -> None:
        # Stripping ONLY explicit associative_edges while preserving metadata still drops CT-renal recovery
        base_sc = build_clinical_care_scenario(dim=64, seed=42)
        no_explicit_graph = TopicGraph(base_sc.graph.basins, associative_edges=None)
        no_explicit_sc = ClinicalCareScenario(
            no_explicit_graph,
            base_sc.embedder,
            base_sc.queries,
            associative_edge_count=0,
        )
        out_no_explicit = run_clinical_care_continuity(scenario=no_explicit_sc)
        self.assertAlmostEqual(
            out_no_explicit["metrics"]["fused_contraindication_recovery_rate"], 0.5, places=6
        )

        disconnected = build_clinical_care_scenario(include_associative_edges=False)
        out_disc = run_clinical_care_continuity(scenario=disconnected)
        self.assertEqual(out_disc["metrics"]["explicit_associative_edges"], 0)
        self.assertAlmostEqual(
            out_disc["metrics"]["fused_contraindication_recovery_rate"], 0.0, places=6
        )
        self.assertAlmostEqual(out_disc["metrics"]["fused_recall_at_k"], 0.75, places=6)
        self.assertAlmostEqual(out_disc["metrics"]["standalone_top1_accuracy"], 1.0, places=6)

        # Multi-scale preservation across K=24 and K=48
        for extra, expected_k in ((16, 24), (40, 48)):
            out_scaled = run_clinical_care_continuity(extra_distractor_basins=extra, seed=42)
            self.assertEqual(out_scaled["metrics"]["num_basins"], expected_k)
            self.assertAlmostEqual(
                out_scaled["metrics"]["fused_contraindication_recovery_rate"], 1.0, places=6
            )
            self.assertAlmostEqual(out_scaled["metrics"]["fused_recall_at_k"], 1.0, places=6)
            self.assertAlmostEqual(
                out_scaled["metrics"]["standalone_top1_accuracy"], 1.0, places=6
            )

    def test_custom_scenario_and_invalid_inputs(self) -> None:
        emb = DeterministicEmbedder(dim=16)
        c1 = Chunk("c_cust", "b_cust", "renal dosing check", emb.embed("renal dosing check"))
        g = TopicGraph((TopicBasin("b_cust", "renal check", emb.embed("renal check"), chunks=(c1,)),))
        custom = ClinicalCareScenario(
            graph=g,
            embedder=emb,
            queries=(ClinicalQuerySpec("q_c", "renal dosing check", ("c_cust",), "standalone"),),
        )
        res = run_clinical_care_continuity(scenario=custom, k_dr=1, k_basin=1, top_k=1, steps=2)
        self.assertAlmostEqual(res["metrics"]["fused_recall_at_k"], 1.0, places=6)
        self.assertAlmostEqual(res["metrics"]["standalone_top1_accuracy"], 1.0, places=6)

        for bad_kwargs in (
            {"steps": 0},
            {"steps": True},
            {"k_dr": 0},
            {"k_basin": 0},
            {"top_k": 0},
            {"tau_topic": 0.0},
            {"tau_dense": float("inf")},
            {"dim": 1},
            {"extra_distractor_basins": -2},
            {"seed": False},
            {"scenario": "invalid"},
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_kwargs}"):
                run_clinical_care_continuity(**bad_kwargs)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            build_clinical_care_scenario(include_associative_edges="yes")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ClinicalQuerySpec("q1", "text", ("c_cust",), "associative")
        with self.assertRaises(ValueError):
            ClinicalQuerySpec("q1", "text", "c_cust", "standalone")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ClinicalCareScenario(
                g,
                emb,
                (ClinicalQuerySpec("q1", "text", ("unknown",), "standalone"),),
            )


class TestAdaptiveSupportCalibration(unittest.TestCase):
    def test_calibration_monotonic_kl_heldout_and_cross_graph_transfer_lift(self) -> None:
        out = run_adaptive_support_calibration(epochs=20, learning_rate=1.5)
        self.assertEqual(out["slug"], "adaptive_support_calibration")
        m = out["metrics"]

        self.assertEqual(m["epochs_run"], 20)
        self.assertEqual(m["calibration_examples"], 3)
        self.assertTrue(m["kl_monotonic"])
        self.assertTrue(m["split_disjoint_verified"])
        self.assertLess(m["final_kl"], m["initial_kl"])
        self.assertGreater(m["kl_reduction"], 0.30)
        self.assertAlmostEqual(
            m["kl_reduction"],
            m["initial_kl"] - m["final_kl"],
            delta=1e-6,
        )
        self.assertGreater(m["eta_assoc_after"], m["eta_assoc_before"])
        self.assertGreater(m["param_l2_delta"], 0.5)

        kl_hist = out["result"]["kl_history"]
        self.assertEqual(len(kl_hist), 21)
        for prev_kl, next_kl in zip(kl_hist, kl_hist[1:]):
            self.assertLessEqual(next_kl, prev_kl + 1e-12)

        # Disjoint held-out cluster lift
        self.assertAlmostEqual(m["pre_cal_heldout_recall_at_k"], 0.75, places=6)
        self.assertAlmostEqual(m["post_cal_heldout_recall_at_k"], 1.0, places=6)
        self.assertAlmostEqual(m["heldout_recall_gain"], 0.25, places=6)
        self.assertGreater(m["post_cal_heldout_ndcg_at_k"], m["pre_cal_heldout_ndcg_at_k"])
        self.assertAlmostEqual(m["pre_cal_heldout_bridge_rate"], 0.0, places=6)
        self.assertAlmostEqual(m["post_cal_heldout_bridge_rate"], 1.0, places=6)

        # Completely unseen cross-graph transfer lift
        self.assertAlmostEqual(m["pre_cal_transfer_recall_at_k"], 0.75, places=6)
        self.assertAlmostEqual(m["post_cal_transfer_recall_at_k"], 1.0, places=6)
        self.assertAlmostEqual(m["transfer_recall_gain"], 0.25, places=6)
        self.assertGreater(m["post_cal_transfer_ndcg_at_k"], m["pre_cal_transfer_ndcg_at_k"])
        self.assertAlmostEqual(m["pre_cal_transfer_bridge_rate"], 0.0, places=6)
        self.assertAlmostEqual(m["post_cal_transfer_bridge_rate"], 1.0, places=6)

        # Standalone precision preserved (including intra-basin sibling disambiguation)
        self.assertAlmostEqual(m["standalone_top1_before"], 1.0, places=6)
        self.assertAlmostEqual(m["standalone_top1_after"], 1.0, places=6)
        self.assertEqual(
            out["result"]["heldout_after"][1]["fused_topk_ids"][0],
            "chk_heldout_seat_proration",
        )
        self.assertEqual(
            out["result"]["transfer_after"][1]["fused_topk_ids"][0],
            "chk_xfer_sandbox_refresh",
        )
        self.assertGreaterEqual(m["post_cal_heldout_ndcg_at_k"], 0.95)
        self.assertGreaterEqual(m["post_cal_transfer_ndcg_at_k"], 0.95)

        # Calibration promotes unseen associative bridge basins into selected Top-2, displacing distractors
        self.assertNotIn(
            "sup_heldout_replica_advisory",
            out["result"]["heldout_before"][0]["selected_basins"],
        )
        self.assertIn(
            "sup_heldout_replica_advisory",
            out["result"]["heldout_after"][0]["selected_basins"],
        )
        self.assertIn(
            "chk_heldout_replica_rootcause",
            out["result"]["heldout_after"][0]["fused_topk_ids"],
        )
        self.assertNotIn(
            "xfer_saml_cert_advisory",
            out["result"]["transfer_before"][0]["selected_basins"],
        )
        self.assertIn(
            "xfer_saml_cert_advisory",
            out["result"]["transfer_after"][0]["selected_basins"],
        )
        self.assertIn(
            "chk_xfer_saml_rootcause",
            out["result"]["transfer_after"][0]["fused_topk_ids"],
        )
        self.assertGreater(
            out["result"]["transfer_after"][0]["bridge_posterior"],
            out["result"]["transfer_before"][0]["bridge_posterior"],
        )

        # Iterative convergence: 20 epochs reduces KL strictly more than 1 epoch
        out_ep1 = run_adaptive_support_calibration(epochs=1, learning_rate=1.5)
        self.assertEqual(out_ep1["metrics"]["epochs_run"], 1)
        self.assertLess(out["metrics"]["final_kl"], out_ep1["metrics"]["final_kl"])
        self.assertGreater(out["metrics"]["kl_reduction"], out_ep1["metrics"]["kl_reduction"])

        # Pure unsupervised D_i(q) dense-to-sparse calibration (gold_chunk_ids=()) reduces KL
        base = build_support_calibration_scenario(dim=64)
        unsup_examples = tuple(
            CalibrationExample(
                query_embedding=ex.query_embedding,
                gold_chunk_ids=(),
                is_associative_query=ex.is_associative_query,
            )
            for ex in base.calibration_examples
        )
        unsup_sc = SupportCalibrationScenario(
            primary_graph=base.primary_graph,
            transfer_graph=base.transfer_graph,
            embedder=base.embedder,
            initial_params=base.initial_params,
            calibration_examples=unsup_examples,
            calibration_query_texts=base.calibration_query_texts,
            heldout_queries=base.heldout_queries,
            transfer_queries=base.transfer_queries,
        )
        unsup_out = run_adaptive_support_calibration(scenario=unsup_sc, epochs=12, learning_rate=1.2)
        self.assertTrue(unsup_out["metrics"]["kl_monotonic"])
        self.assertGreater(unsup_out["metrics"]["kl_reduction"], 0.15)
        self.assertGreater(unsup_out["metrics"]["param_l2_delta"], 0.1)

    def test_strict_split_leakage_guards_and_transfer_graph_perturbation(self) -> None:
        base = build_support_calibration_scenario(dim=64)

        # 1. Perturbing the unseen transfer graph by stripping its associative links MUST kill transfer lift
        broken_xfer = build_support_calibration_scenario(dim=64, include_transfer_edges=False)
        out_broken = run_adaptive_support_calibration(scenario=broken_xfer, epochs=20, learning_rate=1.5)
        self.assertAlmostEqual(out_broken["metrics"]["post_cal_heldout_bridge_rate"], 1.0, places=6)
        self.assertAlmostEqual(out_broken["metrics"]["post_cal_transfer_bridge_rate"], 0.0, places=6)
        self.assertAlmostEqual(out_broken["metrics"]["post_cal_transfer_recall_at_k"], 0.75, places=6)

        # 2. Reject duplicate calibration/held-out query text (including internal whitespace variants)
        for dup_q in (
            base.calibration_query_texts[0],
            "  ".join(base.calibration_query_texts[0].split()),
        ):
            leaked_text = SupportEvalQuery(
                query_id="q_leak_text",
                query=dup_q,
                gold_chunk_ids=("chk_heldout_seat_proration",),
                query_type="standalone",
            )
            with self.assertRaises(ValueError):
                SupportCalibrationScenario(
                    primary_graph=base.primary_graph,
                    transfer_graph=base.transfer_graph,
                    embedder=base.embedder,
                    initial_params=base.initial_params,
                    calibration_examples=base.calibration_examples,
                    calibration_query_texts=base.calibration_query_texts,
                    heldout_queries=(leaked_text,),
                    transfer_queries=base.transfer_queries,
                )

        # 3. Reject held-out query overlapping calibration gold chunk
        leaked_chunk = SupportEvalQuery(
            query_id="q_leak_chunk",
            query="Distinct wording overlapping calibration chunk",
            gold_chunk_ids=("chk_train_apns_rootcause",),
            query_type="standalone",
        )
        with self.assertRaises(ValueError):
            SupportCalibrationScenario(
                primary_graph=base.primary_graph,
                transfer_graph=base.transfer_graph,
                embedder=base.embedder,
                initial_params=base.initial_params,
                calibration_examples=base.calibration_examples,
                calibration_query_texts=base.calibration_query_texts,
                heldout_queries=(leaked_chunk,),
                transfer_queries=base.transfer_queries,
            )

        # 4. Reject held-out query targeting a calibration basin via bridge_basin_id,
        # standalone sibling chunk, OR associative non-bridge cue chunk
        leaked_basin_cases = (
            SupportEvalQuery(
                query_id="q_leak_bridge_basin",
                query="Distinct wording targeting calibration bridge basin",
                gold_chunk_ids=("chk_train_apns_verify",),
                query_type="associative",
                bridge_chunk_id="chk_train_apns_verify",
                bridge_basin_id="sup_train_apns_advisory",
            ),
            SupportEvalQuery(
                query_id="q_leak_standalone_sibling",
                query="Post-rotation probe verified gateway acknowledgements across worker shards",
                gold_chunk_ids=("chk_train_apns_verify",),
                query_type="standalone",
            ),
            SupportEvalQuery(
                query_id="q_leak_assoc_cue_basin",
                query="Distinct wording pairing calibration cue chunk with held-out bridge",
                gold_chunk_ids=("chk_train_push_triage", "chk_heldout_replica_rootcause"),
                query_type="associative",
                bridge_chunk_id="chk_heldout_replica_rootcause",
                bridge_basin_id="sup_heldout_replica_advisory",
            ),
        )
        for leaked_q in leaked_basin_cases:
            with self.assertRaises(ValueError, msg=f"Failed to reject {leaked_q.query_id}"):
                SupportCalibrationScenario(
                    primary_graph=base.primary_graph,
                    transfer_graph=base.transfer_graph,
                    embedder=base.embedder,
                    initial_params=base.initial_params,
                    calibration_examples=base.calibration_examples,
                    calibration_query_texts=base.calibration_query_texts,
                    heldout_queries=(leaked_q,),
                    transfer_queries=base.transfer_queries,
                )

        # 4b. Reject calibration example query_embedding dimension mismatch at construction time
        with self.assertRaises(ValueError):
            SupportCalibrationScenario(
                primary_graph=base.primary_graph,
                transfer_graph=base.transfer_graph,
                embedder=base.embedder,
                initial_params=base.initial_params,
                calibration_examples=(CalibrationExample(query_embedding=(1.0, 0.0)),),
                calibration_query_texts=("wrong dim query",),
                heldout_queries=base.heldout_queries,
                transfer_queries=base.transfer_queries,
            )

        # 4c. Associative-only heldout+transfer splits report standalone_top1 as None
        assoc_only_sc = SupportCalibrationScenario(
            primary_graph=base.primary_graph,
            transfer_graph=base.transfer_graph,
            embedder=base.embedder,
            initial_params=base.initial_params,
            calibration_examples=base.calibration_examples,
            calibration_query_texts=base.calibration_query_texts,
            heldout_queries=(base.heldout_queries[0],),
            transfer_queries=(base.transfer_queries[0],),
        )
        assoc_only_out = run_adaptive_support_calibration(scenario=assoc_only_sc, epochs=2)
        self.assertIsNone(assoc_only_out["metrics"]["standalone_top1_before"])
        self.assertIsNone(assoc_only_out["metrics"]["standalone_top1_after"])

        # 5. Reject transfer_graph sharing basin_id OR chunk_id with primary_graph
        with self.assertRaises(ValueError):
            SupportCalibrationScenario(
                primary_graph=base.primary_graph,
                transfer_graph=base.primary_graph,
                embedder=base.embedder,
                initial_params=base.initial_params,
                calibration_examples=base.calibration_examples,
                calibration_query_texts=base.calibration_query_texts,
                heldout_queries=base.heldout_queries,
                transfer_queries=base.heldout_queries,
            )

        reused_cid = Chunk(
            "chk_train_push_symptom",
            "xfer_unique_basin",
            "Transfer chunk reusing primary chunk_id",
            base.embedder.embed("Transfer chunk reusing primary chunk_id"),
        )
        overlap_cid_graph = TopicGraph(
            (
                TopicBasin(
                    "xfer_unique_basin",
                    "Unique basin with colliding chunk_id",
                    base.embedder.embed("Unique basin with colliding chunk_id"),
                    chunks=(reused_cid,),
                ),
            )
        )
        with self.assertRaises(ValueError):
            SupportCalibrationScenario(
                primary_graph=base.primary_graph,
                transfer_graph=overlap_cid_graph,
                embedder=base.embedder,
                initial_params=base.initial_params,
                calibration_examples=base.calibration_examples,
                calibration_query_texts=base.calibration_query_texts,
                heldout_queries=base.heldout_queries,
                transfer_queries=(
                    SupportEvalQuery(
                        "q_cid_overlap",
                        "Unique basin query",
                        ("chk_train_push_symptom",),
                        "standalone",
                    ),
                ),
            )

        # 5b. Permanent boundary regression tests for publicly exported evaluate_support_query_set
        eval_kwargs = dict(
            k_dr=3, k_basin=2, top_k=3, steps=3, tau_topic=0.08, tau_dense=0.05
        )
        # Empty queries sequence -> ValueError (not ZeroDivisionError)
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                base.primary_graph, base.embedder, base.initial_params, (), **eval_kwargs
            )
        # Bare string queries -> ValueError (not AttributeError)
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                base.primary_graph,
                base.embedder,
                base.initial_params,
                "not_a_sequence",  # type: ignore[arg-type]
                **eval_kwargs,
            )
        # Associative query with unknown bridge_basin_id -> ValueError (not KeyError)
        bad_bridge_q = SupportEvalQuery(
            "q_bad_bridge",
            "Valid query text",
            ("chk_heldout_export_symptom",),
            "associative",
            bridge_chunk_id="chk_heldout_export_symptom",
            bridge_basin_id="nonexistent_basin",
        )
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                base.primary_graph,
                base.embedder,
                base.initial_params,
                (bad_bridge_q,),
                **eval_kwargs,
            )
        # Non-TopicGraph -> ValueError (not AttributeError)
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                "not_a_graph",  # type: ignore[arg-type]
                base.embedder,
                base.initial_params,
                base.heldout_queries,
                **eval_kwargs,
            )
        # Float top_k on 1-chunk graph -> ValueError
        one_chunk = Chunk("c_one", "b_one", "one chunk", base.embedder.embed("one chunk"))
        one_graph = TopicGraph(
            (TopicBasin("b_one", "one", base.embedder.embed("one"), chunks=(one_chunk,)),)
        )
        one_q = (SupportEvalQuery("q_one", "one chunk", ("c_one",), "standalone"),)
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                one_graph,
                base.embedder,
                base.initial_params,
                one_q,
                k_dr=1,
                k_basin=1,
                top_k=1.5,  # type: ignore[arg-type]
                steps=1,
                tau_topic=0.08,
                tau_dense=0.05,
            )
        # Empty graph, mismatched embedder dim, invalid params, unknown gold chunk, invalid steps/tau
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                TopicGraph(()), base.embedder, base.initial_params, one_q, **eval_kwargs
            )
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                one_graph, DeterministicEmbedder(dim=16), base.initial_params, one_q, **eval_kwargs
            )
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                one_graph, base.embedder, "bad_params", one_q, **eval_kwargs  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                one_graph, base.embedder, base.initial_params, base.heldout_queries, **eval_kwargs
            )
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                one_graph,
                base.embedder,
                base.initial_params,
                one_q,
                k_dr=1,
                k_basin=1,
                top_k=1,
                steps=-1,
                tau_topic=0.08,
                tau_dense=0.05,
            )
        with self.assertRaises(ValueError):
            evaluate_support_query_set(
                one_graph,
                base.embedder,
                base.initial_params,
                one_q,
                k_dr=1,
                k_basin=1,
                top_k=1,
                steps=1,
                tau_topic=0.0,
                tau_dense=0.05,
            )

        # 6. Reject invalid calibration hyperparameters
        for bad_kwargs in (
            {"epochs": 0},
            {"epochs": True},
            {"learning_rate": 0.0},
            {"learning_rate": float("nan")},
            {"steps": 0},
            {"k_dr": 0},
            {"k_basin": 0},
            {"top_k": 0},
            {"tau_topic": -0.1},
            {"tau_dense": 0.0},
            {"scenario": "bad"},
        ):
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_kwargs}"):
                run_adaptive_support_calibration(**bad_kwargs)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            SupportCalibrationScenario(
                primary_graph=base.primary_graph,
                transfer_graph=base.transfer_graph,
                embedder=base.embedder,
                initial_params=base.initial_params,
                calibration_examples=base.calibration_examples,
                calibration_query_texts=("only_one_text",),
                heldout_queries=base.heldout_queries,
                transfer_queries=base.transfer_queries,
            )
        with self.assertRaises(ValueError):
            SupportCalibrationScenario(
                primary_graph=base.primary_graph,
                transfer_graph=base.transfer_graph,
                embedder=base.embedder,
                initial_params=base.initial_params,
                calibration_examples=(
                    CalibrationExample(
                        query_embedding=base.embedder.embed("bad"),
                        gold_chunk_ids=("missing_chunk",),
                    ),
                ),
                calibration_query_texts=("bad",),
                heldout_queries=base.heldout_queries,
                transfer_queries=base.transfer_queries,
            )


class TestCLIAndBenchmarks(unittest.TestCase):
    def test_use_cases_cli_json_human_single_and_pythonhashseed_determinism(self) -> None:
        # In-process human + single-slug tests
        buf_human = io.StringIO()
        with patch("sys.stdout", buf_human):
            rc_human = use_cases_main([])
        self.assertEqual(rc_human, 0)
        human_text = buf_human.getvalue()
        self.assertIn("contract_compliance_audit", human_text)
        self.assertIn("clinical_care_continuity", human_text)
        self.assertIn("adaptive_support_calibration", human_text)

        for slug in (
            "contract_compliance_audit",
            "clinical_care_continuity",
            "adaptive_support_calibration",
        ):
            buf_single = io.StringIO()
            with patch("sys.stdout", buf_single):
                rc_single = use_cases_main(["--use-case", slug, "--json"])
            self.assertEqual(rc_single, 0)
            parsed = json.loads(buf_single.getvalue())
            self.assertEqual([e["slug"] for e in parsed["use_cases"]], [slug])

        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                use_cases_main(["--use-case", "unknown_slug"])
            self.assertNotEqual(ctx.exception.code, 0)

        with self.assertRaises(ValueError):
            run_all_use_cases(seed=True)  # type: ignore[arg-type]

        # Subprocess PYTHONHASHSEED determinism with API keys stripped
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        outputs: list[str] = []
        for hseed in ("1", "42"):
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "use_cases", "--json"],
                cwd=repo_root,
                env=_offline_env(hseed),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])
        payload = json.loads(outputs[0])
        self.assertEqual(
            [u["slug"] for u in payload["use_cases"]],
            [
                "contract_compliance_audit",
                "clinical_care_continuity",
                "adaptive_support_calibration",
            ],
        )

    def test_benchmarks_schema_timings_scaling_determinism_and_validation(self) -> None:
        # Exact percentile math check
        self.assertAlmostEqual(_percentile([10.0], 95.0), 10.0, places=12)
        self.assertAlmostEqual(_percentile([1.0, 2.0, 3.0, 4.0, 100.0], 50.0), 3.0, places=12)
        self.assertAlmostEqual(_percentile([1.0, 2.0, 3.0, 4.0, 100.0], 95.0), 80.8, places=12)
        with self.assertRaises(ValueError):
            _percentile([], 50.0)

        # runs=1 boundary test
        b1 = run_benchmarks(runs=1, seed=42)
        self.assertEqual(len(b1["benchmarks"]), 3)
        for entry in b1["benchmarks"]:
            self.assertEqual(entry["runs"], 1)
            self.assertTrue(math.isfinite(entry["mean_ms"]) and entry["mean_ms"] > 0.0)
            self.assertAlmostEqual(entry["p50_ms"], entry["mean_ms"], places=4)
            self.assertAlmostEqual(entry["p95_ms"], entry["p50_ms"], places=4)
            self.assertTrue(math.isfinite(entry["ops_per_sec"]) and entry["ops_per_sec"] > 0.0)
            self.assertTrue(
                math.isfinite(entry["peak_memory_kb"]) and entry["peak_memory_kb"] > 0.0
            )

        # Invalid arguments rejected cleanly
        for bad_kwargs in ({"runs": 0}, {"runs": -3}, {"runs": True}, {"seed": False}):
            with self.assertRaises(ValueError):
                run_benchmarks(**bad_kwargs)  # type: ignore[arg-type]

        with patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                bench_main(["--runs", "0"])
            self.assertNotEqual(ctx.exception.code, 0)

        # Human output path
        buf_b = io.StringIO()
        with patch("sys.stdout", buf_b):
            rc_b = bench_main(["--runs", "2", "--seed", "42"])
        self.assertEqual(rc_b, 0)
        self.assertIn("contract_compliance_audit", buf_b.getvalue())
        self.assertIn("scaling:", buf_b.getvalue())

        # Subprocess JSON output + PYTHONHASHSEED deterministic quality_metrics
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        parsed_runs: list[dict[str, object]] = []
        for hseed in ("1", "42"):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "benchmarks.bench_use_cases",
                    "--runs",
                    "3",
                    "--seed",
                    "42",
                    "--json",
                ],
                cwd=repo_root,
                env=_offline_env(hseed),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed_runs.append(json.loads(proc.stdout))

        b_first = parsed_runs[0]["benchmarks"]
        b_second = parsed_runs[1]["benchmarks"]
        assert isinstance(b_first, list) and isinstance(b_second, list)
        self.assertEqual(
            [e["slug"] for e in b_first],
            [
                "contract_compliance_audit",
                "clinical_care_continuity",
                "adaptive_support_calibration",
            ],
        )
        for e1, e2 in zip(b_first, b_second):
            self.assertEqual(e1["quality_metrics"], e2["quality_metrics"])
            self.assertGreater(e1["mean_ms"], 0.0)
            self.assertGreater(e1["p50_ms"], 0.0)
            self.assertGreaterEqual(e1["p95_ms"], e1["p50_ms"])
            self.assertGreater(e1["ops_per_sec"], 0.0)
            self.assertAlmostEqual(
                e1["ops_per_sec"],
                round(1000.0 / e1["mean_ms"], 2),
                delta=0.25,
            )
            self.assertGreater(e1["peak_memory_kb"], 0.0)
            self.assertGreater(e1["baseline"]["mean_ms"], 0.0)
            if "retrieval_latency_ratio_vs_dense" in e1["baseline"]:
                expected_ratio = (
                    e1["baseline"]["sparse_dense_retrieval_only_mean_ms"]
                    / e1["baseline"]["mean_ms"]
                )
                self.assertAlmostEqual(
                    e1["baseline"]["retrieval_latency_ratio_vs_dense"],
                    round(expected_ratio, 3),
                    delta=0.02,
                )

        # Verify multi-scale sweep on clinical_care_continuity honors --runs and reports medians/memory
        clin = b_first[1]
        sweep = clin["scaling_sweep"]
        self.assertEqual([row["num_basins"] for row in sweep], [8, 24, 48])
        for row in sweep:
            self.assertEqual(row["runs"], 3)
            self.assertGreater(row["sparse_dense_mean_ms"], 0.0)
            self.assertGreater(row["sparse_dense_p50_ms"], 0.0)
            self.assertGreaterEqual(row["sparse_dense_p95_ms"], row["sparse_dense_p50_ms"])
            self.assertGreater(row["baseline_dense_mean_ms"], 0.0)
            self.assertGreater(row["baseline_dense_p50_ms"], 0.0)
            self.assertGreater(row["peak_memory_kb"], 0.0)
            self.assertAlmostEqual(row["fused_recall_at_k"], 1.0, places=6)
            self.assertAlmostEqual(row["fused_contraindication_recovery_rate"], 1.0, places=6)
            self.assertAlmostEqual(row["standalone_top1_accuracy"], 1.0, places=6)

        # Verify UC3 isolates offline calibration vs. online post-calibration inference latency
        cal_bench = b_first[2]
        self.assertGreater(cal_bench["calibration_only_mean_ms"], 0.0)
        self.assertGreater(cal_bench["ms_per_epoch"], 0.0)
        self.assertGreater(cal_bench["post_cal_eval_mean_ms"], 0.0)
        self.assertGreater(cal_bench["baseline"]["inference_latency_ratio_vs_uncalibrated"], 0.0)
        self.assertEqual(b1["benchmarks"][1]["scaling_sweep"][0]["runs"], 1)


if __name__ == "__main__":
    unittest.main()
