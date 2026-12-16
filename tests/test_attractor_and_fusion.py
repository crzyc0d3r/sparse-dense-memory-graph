"""Tests for Sparse Attractor dynamics, associative bridge, standalone precision, and normalization."""

from __future__ import annotations

import math
import unittest

from sparse_dense_memory import (
    AdapterParameters,
    Chunk,
    DeterministicEmbedder,
    SparseAttractor,
    SparseDenseRetriever,
    TopicBasin,
    TopicGraph,
    build_multihop_benchmark,
    ndcg_at_k,
    recall_at_k,
)


class TestAssociativeBridgeAndFusion(unittest.TestCase):
    def test_controlled_geometric_associative_bridge_scenario(self) -> None:
        """Scenario 1: Query matches Topic A lexically/geometrically while target evidence
        lives in orthogonal Topic B linked via W_assoc; verify raw dense Top-K misses Topic B
        chunk while SA settling + S2D adaptive fusion retrieves it in Top-2.
        """
        c_a = Chunk("c_topic_a", "basin_a", "Direct symptom cue", (1.0, 0.0, 0.0, 0.0))
        basin_a = TopicBasin(
            basin_id="basin_a",
            summary="Direct symptom topic",
            embedding=(1.0, 0.0, 0.0, 0.0),
            chunks=(c_a,),
            confidence=0.95,
            metadata={"session_id": "ep_100", "entities": ["bridge-entity"]},
        )

        c_b_target = Chunk(
            "c_topic_b_bridge",
            "basin_b",
            "Multi-hop root cause across session boundary",
            (0.0, 0.0, 1.0, 0.0),
        )
        basin_b = TopicBasin(
            basin_id="basin_b",
            summary="Distant associative topic",
            embedding=(0.0, 0.0, 1.0, 0.0),
            chunks=(c_b_target,),
            confidence=0.95,
            metadata={"prev_session": "ep_100", "entities": ["bridge-entity"]},
        )

        cos_c = 0.35
        sin_c = math.sqrt(1.0 - cos_c * cos_c)
        c_c_distractor = Chunk(
            "c_topic_c_distractor",
            "basin_c",
            "Superficial lexical distractor",
            (cos_c, sin_c, 0.0, 0.0),
        )
        basin_c = TopicBasin(
            basin_id="basin_c",
            summary="Superficial distractor topic",
            embedding=(cos_c, sin_c, 0.0, 0.0),
            chunks=(c_c_distractor,),
            confidence=0.85,
            metadata={"session_id": "ep_unrelated_1"},
        )

        cos_d = 0.20
        sin_d = math.sqrt(1.0 - cos_d * cos_d)
        c_d_distractor = Chunk(
            "c_topic_d_distractor",
            "basin_d",
            "Secondary distractor",
            (cos_d, 0.0, 0.0, sin_d),
        )
        basin_d = TopicBasin(
            basin_id="basin_d",
            summary="Secondary distractor topic",
            embedding=(cos_d, 0.0, 0.0, sin_d),
            chunks=(c_d_distractor,),
            confidence=0.80,
            metadata={"session_id": "ep_unrelated_2"},
        )

        graph = TopicGraph((basin_a, basin_b, basin_c, basin_d))
        retriever = SparseDenseRetriever(
            graph,
            attractor=SparseAttractor(tau_topic=0.08, steps=3),
            k_dr=2,
            k_basin=2,
            tau_dense=0.10,
        )

        query_vec = (1.0, 0.0, 0.0, 0.0)
        res = retriever.retrieve(query_vec, top_k=2)

        dense_ids = [c.chunk_id for c in res.dense_only_topk]
        self.assertEqual(dense_ids, ["c_topic_a", "c_topic_c_distractor"])
        self.assertNotIn("c_topic_b_bridge", dense_ids)

        prior_by_id = dict(zip(res.attractor.basin_ids, res.attractor.initial_prior))
        post_by_id = res.attractor.posterior_dict()
        self.assertLess(prior_by_id["basin_b"], prior_by_id["basin_c"])
        self.assertGreater(post_by_id["basin_b"], post_by_id["basin_c"])
        self.assertGreater(post_by_id["basin_b"], post_by_id["basin_d"])
        self.assertEqual(set(res.selected_basin_ids), {"basin_a", "basin_b"})

        fused_top2_ids = [sc.chunk.chunk_id for sc in res.ranked_chunks]
        self.assertEqual(set(fused_top2_ids), {"c_topic_a", "c_topic_b_bridge"})

    def test_multihop_episode_benchmark_improves_recall_and_ndcg(self) -> None:
        bench = build_multihop_benchmark(dim=64)
        retriever = SparseDenseRetriever(
            bench.graph,
            attractor=SparseAttractor(tau_topic=0.08, steps=3),
            embedder=bench.embedder,
            k_dr=3,
            k_basin=2,
        )
        res = retriever.retrieve_text(bench.default_query, top_k=4)

        dense_ids = [c.chunk_id for c in res.dense_only_topk]
        fused_ids = [sc.chunk.chunk_id for sc in res.ranked_chunks]

        self.assertNotIn(bench.bridge_chunk_id, dense_ids)
        self.assertIn(bench.bridge_chunk_id, fused_ids[:3])

        dense_r3 = recall_at_k(dense_ids, bench.gold_chunk_ids, 3)
        fused_r3 = recall_at_k(fused_ids, bench.gold_chunk_ids, 3)
        self.assertLess(dense_r3, 1.0)
        self.assertAlmostEqual(fused_r3, 1.0, places=12)

        dense_n3 = ndcg_at_k(dense_ids, bench.gold_chunk_ids, 3)
        fused_n3 = ndcg_at_k(fused_ids, bench.gold_chunk_ids, 3)
        self.assertGreater(fused_n3, dense_n3)

    def test_standalone_zero_assoc_degree_queries_rank_exact_match_first(self) -> None:
        """Regression test: standalone single-hop queries targeting zero-associative-degree
        basins (Basins 3, 5, 6) must rank their matching basin #1 in P_att and their
        matching chunk #1 in fused ranking without associative-clique hijacking.
        """
        bench = build_multihop_benchmark(dim=64)
        standalone_cases = [
            (
                "Periodic 30-day Ed25519 JWKS signing key rotation with a 24-hour verification overlap window on the internal OAuth gateway.",
                "topic_oauth_rotation",
                "chk_oauth_jwks",
            ),
            (
                "What is the Ed25519 JWKS signing key rotation policy on the internal OAuth gateway?",
                "topic_oauth_rotation",
                "chk_oauth_jwks",
            ),
            (
                "How long is the payment webhook Redis SETNX idempotency deduplication window?",
                "topic_webhook_dedup",
                "chk_webhook_redis",
            ),
            (
                "How do payment webhooks handle dead-letter replay?",
                "topic_webhook_dedup",
                "chk_webhook_dlq",
            ),
            (
                "What caused catalog search Elasticsearch JVM G1GC pauses?",
                "topic_search_gc_distractor",
                "chk_search_gc",
            ),
        ]

        for cal_epochs in (0, 10):
            retriever = SparseDenseRetriever(
                bench.graph,
                attractor=SparseAttractor(tau_topic=0.08, steps=3),
                embedder=bench.embedder,
                k_dr=3,
                k_basin=2,
            )
            if cal_epochs > 0:
                retriever.calibrate(bench.calibration_examples, epochs=cal_epochs, learning_rate=0.5)

            for query_str, expected_basin, expected_chunk in standalone_cases:
                res = retriever.retrieve_text(query_str, top_k=3)
                self.assertEqual(
                    res.selected_basin_ids[0],
                    expected_basin,
                    msg=f"Expected top basin {expected_basin} for {query_str!r} (epochs={cal_epochs})",
                )
                self.assertEqual(
                    res.ranked_chunks[0].chunk.chunk_id,
                    expected_chunk,
                    msg=f"Expected Rank #1 chunk {expected_chunk} for {query_str!r} (epochs={cal_epochs})",
                )
                # Ensure no -13.82 log(1e-6) penalty hit the winning chunk
                self.assertGreater(res.ranked_chunks[0].psi_assoc, -5.0)

    def test_s2d_normalized_w_assoc_scale_invariance(self) -> None:
        c0 = Chunk("c0", "b0", "t0", (1.0, 0.0))
        c1 = Chunk("c1", "b1", "t1", (0.8, 0.6))
        c2 = Chunk("c2", "b2", "t2", (0.9, 0.43589))
        basins = (
            TopicBasin("b0", "s0", (1.0, 0.0), chunks=(c0,)),
            TopicBasin("b1", "s1", (0.0, 1.0), chunks=(c1,)),
            TopicBasin("b2", "s2", (0.5, 0.866), chunks=(c2,)),
        )
        g1 = TopicGraph(basins, associative_edges=[("b0", "b1", 1.0)])
        g1000 = TopicGraph(basins, associative_edges=[("b0", "b1", 1000.0)])
        self.assertEqual(g1.w_assoc, g1000.w_assoc)

        r1 = SparseDenseRetriever(g1, k_dr=3, k_basin=2).retrieve((1.0, 0.0))
        r1000 = SparseDenseRetriever(g1000, k_dr=3, k_basin=2).retrieve((1.0, 0.0))
        self.assertEqual(
            [sc.chunk.chunk_id for sc in r1.ranked_chunks],
            [sc.chunk.chunk_id for sc in r1000.ranked_chunks],
        )


class TestAttractorConvergenceAndNormalization(unittest.TestCase):
    def test_posterior_and_gate_normalization_invariants(self) -> None:
        bench = build_multihop_benchmark(dim=64)
        q_vec = bench.embedder.embed(bench.default_query)

        for step_count in (0, 1, 3, 10, 35):
            att = SparseAttractor(tau_topic=0.08, steps=step_count, convergence_tol=1e-4)
            retriever = SparseDenseRetriever(bench.graph, attractor=att, k_dr=4, k_basin=2)
            res = retriever.retrieve(q_vec)

            self.assertEqual(len(res.attractor.trajectory), step_count + 1)
            for p_vec in res.attractor.trajectory:
                self.assertTrue(all(p >= 0.0 for p in p_vec))
                self.assertAlmostEqual(math.fsum(p_vec), 1.0, places=12)

            ctrl = res.attractor.controls
            self.assertTrue(all(0.0 < r < 1.0 for r in ctrl.reliability))
            self.assertTrue(all(g >= 0.0 for g in ctrl.sem_gain))
            self.assertTrue(all(g >= 0.0 for g in ctrl.assoc_gain))
            self.assertTrue(all(th >= 0.0 for th in ctrl.threshold))

            self.assertAlmostEqual(
                math.fsum(sc.dense_posterior for sc in res.ranked_chunks),
                1.0,
                places=12,
            )
            self.assertTrue(all(d >= 0.0 for d in res.dense_basin_feedback))
            self.assertAlmostEqual(math.fsum(res.dense_basin_feedback), 1.0, places=12)
            self.assertTrue(all(0.0 < sc.gate < 1.0 for sc in res.ranked_chunks))

            if step_count >= 35:
                self.assertTrue(res.attractor.converged)
                self.assertLess(res.attractor.step_deltas[-1], res.attractor.step_deltas[0])

    def test_high_threshold_safe_fallback_preserves_valid_posterior(self) -> None:
        c1 = Chunk("c1", "b1", "one", (1.0, 0.0))
        c2 = Chunk("c2", "b2", "two", (0.0, 1.0))
        graph = TopicGraph(
            (
                TopicBasin("b1", "s1", (1.0, 0.0), chunks=(c1,)),
                TopicBasin("b2", "s2", (0.0, 1.0), chunks=(c2,)),
            ),
            associative_edges=[("b1", "b2", 1.0)],
        )
        extreme_params = AdapterParameters(
            w_threshold=(0.0, 0.0, 0.0, 0.0, 0.0, 20.0),
            theta_scale=10.0,
        )
        att = SparseAttractor(params=extreme_params, steps=4)
        res = att.settle(graph, (1.0, 0.0))
        self.assertTrue(all(math.isfinite(p) and p >= 0.0 for p in res.posterior))
        self.assertAlmostEqual(math.fsum(res.posterior), 1.0, places=12)

    def test_single_candidate_embedder_dim_checks_and_metrics_bare_string_rejection(self) -> None:
        # Single-candidate retrieval branch
        c_only = Chunk("c_only", "b_only", "only chunk", (1.0, 0.0))
        g_single = TopicGraph((TopicBasin("b_only", "s", (1.0, 0.0), chunks=(c_only,)),))
        r_single = SparseDenseRetriever(g_single, k_dr=1, k_basin=1).retrieve_text("only chunk")
        self.assertEqual(len(r_single.ranked_chunks), 1)
        self.assertTrue(math.isfinite(r_single.ranked_chunks[0].fused_score))

        # Mismatched embedder.dim rejected immediately at __init__
        with self.assertRaises(ValueError):
            SparseDenseRetriever(g_single, embedder=DeterministicEmbedder(dim=16))

        # 1-D graph retrieve_text raises clear ValueError instead of late dim mismatch
        c_1d = Chunk("c1", "b1", "1d", (1.0,))
        g_1d = TopicGraph((TopicBasin("b1", "s", (1.0,), chunks=(c_1d,)),))
        with self.assertRaises(ValueError):
            SparseDenseRetriever(g_1d).retrieve_text("1d query")

        # Bare string rejection on recall_at_k and ndcg_at_k
        with self.assertRaises(ValueError):
            recall_at_k("chk_atlas_symptom", ["chk_atlas_symptom"], 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            recall_at_k(["chk_atlas_symptom"], "chk_atlas_symptom", 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ndcg_at_k("chk_atlas_symptom", ["chk_atlas_symptom"], 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ndcg_at_k(["chk_atlas_symptom"], "chk_atlas_symptom", 1)  # type: ignore[arg-type]

    def test_deterministic_tie_breaking_and_invalid_hyperparameters(self) -> None:
        c_z = Chunk("chk_z", "b_z", "same", (1.0, 0.0))
        c_a = Chunk("chk_a", "b_a", "same", (1.0, 0.0))
        graph = TopicGraph(
            (
                TopicBasin("b_z", "same", (1.0, 0.0), chunks=(c_z,)),
                TopicBasin("b_a", "same", (1.0, 0.0), chunks=(c_a,)),
            )
        )
        retriever = SparseDenseRetriever(graph, k_dr=1, k_basin=1)
        res = retriever.retrieve((1.0, 0.0))
        self.assertEqual(res.selected_basin_ids, ("b_a",))
        self.assertEqual(res.dense_only_topk[0].chunk_id, "chk_a")

        with self.assertRaises(ValueError):
            SparseAttractor(tau_topic=0.0)
        with self.assertRaises(ValueError):
            SparseAttractor(tau_topic=-0.5)
        with self.assertRaises(ValueError):
            SparseAttractor(steps=-1)
        with self.assertRaises(ValueError):
            SparseAttractor(damping=0.0)
        with self.assertRaises(ValueError):
            SparseDenseRetriever(graph, tau_dense=0.0)
        with self.assertRaises(ValueError):
            SparseDenseRetriever(graph, k_dr=0)
        with self.assertRaises(ValueError):
            SparseDenseRetriever(graph, k_basin=0)


if __name__ == "__main__":
    unittest.main()
