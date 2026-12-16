"""Tests for immutable data models, strict validation, embedder, and dual topic graph."""

from __future__ import annotations

import ast
import json
import math
import os
import unittest

from sparse_dense_memory import (
    Chunk,
    DeterministicEmbedder,
    TopicBasin,
    TopicGraph,
    cosine_similarity,
    kl_divergence,
    l2_norm,
    sigmoid,
    softplus,
    symmetric_degree_normalize,
    zscore_normalize,
)
from sparse_dense_memory.models import thaw_metadata


class TestModelsAndValidation(unittest.TestCase):
    def test_chunk_and_basin_reject_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            Chunk(chunk_id="", basin_id="b1", text="ok", embedding=(1.0, 0.0))
        with self.assertRaises(ValueError):
            Chunk(chunk_id="   ", basin_id="b1", text="ok", embedding=(1.0, 0.0))
        with self.assertRaises(ValueError):
            Chunk(chunk_id="c1", basin_id="", text="ok", embedding=(1.0, 0.0))
        with self.assertRaises(ValueError):
            Chunk(chunk_id="c1", basin_id="b1", text="ok", embedding=())
        with self.assertRaises(ValueError):
            Chunk(chunk_id="c1", basin_id="b1", text="ok", embedding=(1.0, float("nan")))
        with self.assertRaises(ValueError):
            Chunk(chunk_id="c1", basin_id="b1", text="ok", embedding=(1.0, float("inf")))
        with self.assertRaises(ValueError):
            Chunk(chunk_id="c1", basin_id="b1", text="ok", embedding=(True, 0.0))  # type: ignore[arg-type]

        valid_chunk = Chunk(chunk_id="c1", basin_id="b1", text="fact", embedding=(1.0, 0.0))

        # Confidence bounds
        with self.assertRaises(ValueError):
            TopicBasin(basin_id="b1", summary="s", embedding=(1.0, 0.0), confidence=-0.01)
        with self.assertRaises(ValueError):
            TopicBasin(basin_id="b1", summary="s", embedding=(1.0, 0.0), confidence=1.01)
        with self.assertRaises(ValueError):
            TopicBasin(basin_id="b1", summary="s", embedding=(1.0, 0.0), confidence=float("nan"))
        with self.assertRaises(ValueError):
            TopicBasin(basin_id="b1", summary="s", embedding=(1.0, 0.0), confidence=True)  # type: ignore[arg-type]

        # Dimension mismatch between basin and chunk
        with self.assertRaises(ValueError):
            TopicBasin(
                basin_id="b1",
                summary="s",
                embedding=(1.0, 0.0, 0.0),
                chunks=(valid_chunk,),
            )

        # Duplicate chunk_id inside one basin
        dup_chunk = Chunk(chunk_id="c1", basin_id="b1", text="other", embedding=(0.0, 1.0))
        with self.assertRaises(ValueError):
            TopicBasin(
                basin_id="b1",
                summary="s",
                embedding=(1.0, 0.0),
                chunks=(valid_chunk, dup_chunk),
            )

    def test_defensive_immutability_bytearray_and_thaw_metadata(self) -> None:
        raw_emb = [0.6, 0.8]
        raw_entities = ["incident-408", "atlas"]
        raw_buf = bytearray(b"abc")
        raw_meta: dict[str, object] = {
            "entities": raw_entities,
            "nested": {"turn": 1},
            "buf": raw_buf,
            "tag_set": {"k1", "k2"},
        }

        c1 = Chunk(
            chunk_id="c1",
            basin_id="b1",
            text="immutable text",
            embedding=raw_emb,
            metadata=raw_meta,
        )
        raw_emb[0] = -999.0
        raw_entities.append("corrupted")
        raw_buf[0] = ord("Z")
        raw_meta["extra"] = "injected"
        raw_meta["nested"]["turn"] = 999  # type: ignore[index]

        self.assertEqual(c1.embedding, (0.6, 0.8))
        self.assertEqual(c1.metadata["entities"], ("incident-408", "atlas"))
        self.assertEqual(c1.metadata["buf"], b"abc")
        self.assertNotIn("extra", c1.metadata)
        self.assertEqual(c1.metadata["nested"]["turn"], 1)

        thawed = thaw_metadata(c1.metadata)
        serialized = json.dumps(thawed)
        roundtrip = json.loads(serialized)
        self.assertEqual(roundtrip["buf"], "abc")
        self.assertEqual(sorted(roundtrip["tag_set"]), ["k1", "k2"])

        with self.assertRaises(TypeError):
            c1.metadata["new_key"] = "bad"  # type: ignore[index]

        chunk_list = [c1]
        b1 = TopicBasin(
            basin_id="b1",
            summary="summary",
            embedding=[1.0, 0.0],
            chunks=chunk_list,
            metadata=raw_meta,
        )
        chunk_list.clear()
        self.assertEqual(len(b1.chunks), 1)

    def test_overflow_safe_math_primitives_and_input_guards(self) -> None:
        self.assertAlmostEqual(l2_norm((1e200, 0.0)), 1e200, delta=1e188)
        self.assertAlmostEqual(cosine_similarity((1e200, 0.0), (1e200, 0.0)), 1.0, places=12)
        self.assertAlmostEqual(cosine_similarity((1e200, 0.0), (-1e200, 0.0)), -1.0, places=12)
        self.assertAlmostEqual(cosine_similarity((1e200, 0.0), (0.0, 1e200)), 0.0, places=12)

        with self.assertRaises(ValueError):
            sigmoid(True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            softplus(float("nan"))
        with self.assertRaises(ValueError):
            zscore_normalize((1.0, float("nan")))
        with self.assertRaises(ValueError):
            kl_divergence((0.5, 0.5), (1.0, 0.0), eps=0.0)
        with self.assertRaises(ValueError):
            kl_divergence((0.5, 0.5), (1.0, 0.0), eps=float("nan"))
        with self.assertRaises(ValueError):
            kl_divergence((0.5, 0.5), (1.0, 0.0), eps=-1e-6)

    def test_deterministic_embedder_ascii_and_unicode_properties(self) -> None:
        with self.assertRaises(ValueError):
            DeterministicEmbedder(dim=1)
        with self.assertRaises(ValueError):
            DeterministicEmbedder(dim=True)  # type: ignore[arg-type]

        emb = DeterministicEmbedder(dim=32)
        v1 = emb.embed("PgBouncer connection pool exhaustion on ledger-db")
        v2 = emb.embed("PgBouncer connection pool exhaustion on ledger-db")
        self.assertEqual(v1, v2)
        self.assertEqual(len(v1), 32)
        self.assertAlmostEqual(l2_norm(v1), 1.0, places=12)

        unicode_vec = emb.embed("プロジェクト ???")
        self.assertAlmostEqual(l2_norm(unicode_vec), 1.0, places=12)

        empty_vec = emb.embed("   ")
        self.assertEqual(empty_vec, tuple(0.0 for _ in range(32)))

    def test_no_dead_if_false_ast_nodes_in_package(self) -> None:
        pkg_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sparse_dense_memory",
        )
        for fname in os.listdir(pkg_root):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(pkg_root, fname)
            with open(fpath, encoding="utf-8") as fh:
                tree = ast.parse(fh.read(), filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.IfExp)) and isinstance(node.test, ast.Constant):
                    self.assertNotIsInstance(
                        node.test.value,
                        bool,
                        msg=f"Constant boolean conditional in {fname}:{node.lineno}",
                    )


class TestDualTopicGraph(unittest.TestCase):
    def test_empty_and_single_basin_graphs_and_accessors(self) -> None:
        empty = TopicGraph(())
        self.assertEqual(empty.num_basins, 0)
        self.assertEqual(empty.num_chunks, 0)
        self.assertEqual(empty.w_sem, ())
        self.assertEqual(empty.w_assoc, ())

        c1 = Chunk("c1", "b1", "only chunk", (1.0, 0.0, 0.0))
        b1 = TopicBasin("b1", "single basin", (1.0, 0.0, 0.0), chunks=(c1,), confidence=0.9)
        single = TopicGraph((b1,))
        self.assertEqual(single.num_basins, 1)
        self.assertEqual(single.get_basin("b1"), b1)
        self.assertEqual(single.basin_index("b1"), 0)
        self.assertEqual(single.get_chunk("c1"), c1)
        self.assertEqual(single.w_sem, ((0.0,),))
        self.assertEqual(single.w_assoc, ((0.0,),))
        self.assertEqual(single.source_weight(0, "c1"), 1.0)

        with self.assertRaises(KeyError):
            single.get_basin("nonexistent")
        with self.assertRaises(KeyError):
            single.get_chunk("nonexistent")
        with self.assertRaises(IndexError):
            single.source_weight(5, "c1")

    def test_duplicate_basin_conflicting_chunk_and_orphan_chunk_rejection(self) -> None:
        b1 = TopicBasin("b1", "s1", (1.0, 0.0))
        b1_dup = TopicBasin("b1", "s2", (0.0, 1.0))
        with self.assertRaises(ValueError):
            TopicGraph((b1, b1_dup))

        b_dim3 = TopicBasin("b2", "s2", (1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            TopicGraph((b1, b_dim3))

        # Orphan Chunk.basin_id that does not own the chunk in the graph must be rejected
        orphan = Chunk("c_orphan", "ghost_basin", "orphan text", (1.0, 0.0))
        with self.assertRaises(ValueError):
            TopicGraph((TopicBasin("real_basin", "s1", (1.0, 0.0), chunks=(orphan,)),))

        # Chunk declaring b2 as primary basin_id while only attached to b1 must be rejected
        misassigned = Chunk("c_mis", "b2", "misassigned", (1.0, 0.0))
        with self.assertRaises(ValueError):
            TopicGraph(
                (
                    TopicBasin("b1", "s1", (1.0, 0.0), chunks=(misassigned,)),
                    TopicBasin("b2", "s2", (0.0, 1.0), chunks=()),
                )
            )

        c_a = Chunk("shared_id", "b1", "version A", (1.0, 0.0))
        c_b_conflict = Chunk("shared_id", "b2", "version B", (0.0, 1.0))
        with self.assertRaises(ValueError):
            TopicGraph(
                (
                    TopicBasin("b1", "s1", (1.0, 0.0), chunks=(c_a,)),
                    TopicBasin("b2", "s2", (0.0, 1.0), chunks=(c_b_conflict,)),
                )
            )

        c_shared = Chunk("shared_id", "b1", "shared fact", (0.7, 0.7))
        with self.assertRaises(ValueError):
            TopicGraph(
                (
                    TopicBasin("b1", "s1", (1.0, 0.0), chunks=(c_shared,)),
                    TopicBasin("b2", "s2", (0.0, 1.0), chunks=(c_shared,)),
                ),
                allow_shared_chunks=False,
            )

    def test_shared_multi_basin_chunk_uniform_rho_normalization(self) -> None:
        shared = Chunk("c_shared", "b1", "cross-topic fact", (0.5, 0.5, 0.0))
        only_b3 = Chunk("c_b3", "b3", "exclusive fact", (0.0, 0.0, 1.0))

        b1 = TopicBasin("b1", "s1", (1.0, 0.0, 0.0), chunks=(shared,))
        b2 = TopicBasin("b2", "s2", (0.0, 1.0, 0.0), chunks=(shared,))
        b3 = TopicBasin("b3", "s3", (0.0, 0.0, 1.0), chunks=(shared, only_b3))
        b4 = TopicBasin("b4", "s4", (-1.0, 0.0, 0.0), chunks=())

        graph = TopicGraph((b1, b2, b3, b4))
        self.assertEqual(graph.num_chunks, 2)
        self.assertEqual(graph.source_basin_indices("c_shared"), (0, 1, 2))

        rho_shared = [graph.source_weight(i, "c_shared") for i in range(4)]
        self.assertAlmostEqual(rho_shared[0], 1.0 / 3.0, places=15)
        self.assertAlmostEqual(rho_shared[1], 1.0 / 3.0, places=15)
        self.assertAlmostEqual(rho_shared[2], 1.0 / 3.0, places=15)
        self.assertEqual(rho_shared[3], 0.0)
        self.assertAlmostEqual(math.fsum(rho_shared), 1.0, places=15)

        rho_b3 = [graph.source_weight(i, "c_b3") for i in range(4)]
        self.assertEqual(rho_b3, [0.0, 0.0, 1.0, 0.0])

    def test_symmetry_zero_diagonal_shared_session_and_large_vector_cosine(self) -> None:
        b1 = TopicBasin(
            "b1",
            "t1",
            (1.0, 0.2, 0.0, 0.0),
            metadata={"session_id": "shared_sess_1", "entities": ["alpha", "beta"]},
        )
        b2 = TopicBasin(
            "b2",
            "t2",
            (0.3, 0.9, 0.0, 0.0),
            metadata={"session_id": "shared_sess_1", "entities": ["beta", "gamma"]},
        )
        b3 = TopicBasin(
            "b3",
            "t3",
            (0.0, 0.4, 0.8, 0.0),
            metadata={"links": {"b2": 1.5}},
        )
        b4_isolated = TopicBasin(
            "b4_iso",
            "isolated",
            (0.0, 0.0, 0.0, 1.0),
            metadata={"session_id": "s_unique"},
        )

        graph = TopicGraph((b1, b2, b3, b4_isolated))

        for mat in (graph.w_sem, graph.w_assoc, graph.w_raw_sem, graph.w_raw_assoc):
            self.assertEqual(len(mat), 4)
            for i in range(4):
                self.assertEqual(mat[i][i], 0.0)
                for j in range(4):
                    self.assertGreaterEqual(mat[i][j], 0.0)
                    self.assertEqual(mat[i][j], mat[j][i])

        self.assertEqual(graph.sem_degrees[3], 0.0)
        self.assertEqual(graph.assoc_degrees[3], 0.0)
        self.assertEqual(graph.w_sem[3], (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(graph.w_assoc[3], (0.0, 0.0, 0.0, 0.0))
        self.assertGreater(graph.w_assoc[0][1], 0.0)
        self.assertAlmostEqual(graph.w_raw_assoc[1][2], 1.5, places=12)

        # Large finite 1e200 opposite vectors must NOT overflow to +1.0 semantic similarity
        g_large = TopicGraph(
            (
                TopicBasin("pos", "p", (1e200, 0.0)),
                TopicBasin("neg", "n", (-1e200, 0.0)),
                TopicBasin("orth", "o", (0.0, 1e200)),
            )
        )
        self.assertEqual(g_large.w_raw_sem[0][1], 0.0)
        self.assertEqual(g_large.w_sem[0][1], 0.0)

    def test_associative_edges_validation_and_link_symmetry(self) -> None:
        with self.assertRaises(ValueError):
            symmetric_degree_normalize([[0.0, -0.2], [-0.2, 0.0]])

        b1 = TopicBasin("a", "s1", (1.0, 0.0))
        b2 = TopicBasin("b", "s2", (0.0, 1.0))
        with self.assertRaises(ValueError):
            TopicGraph((b1, b2), associative_edges=[("a", "unknown_basin", 1.0)])
        with self.assertRaises(ValueError):
            TopicGraph((b1, b2), associative_edges=[("a", "b", -0.5)])
        with self.assertRaises(ValueError):
            TopicGraph((b1, b2), associative_edges=["ab"])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            TopicGraph((b1, b2), associative_edges="ab")  # type: ignore[arg-type]

        # Metadata link weight 2.0 matches explicit associative_edges ("a", "b", 2.0)
        g_meta = TopicGraph(
            (
                TopicBasin("a", "s1", (1.0, 0.0), metadata={"links": {"b": 2.0}}),
                b2,
            )
        )
        g_edge = TopicGraph((b1, b2), associative_edges=[("a", "b", 2.0)])
        self.assertAlmostEqual(g_meta.w_raw_assoc[0][1], 2.0, places=12)
        self.assertAlmostEqual(g_edge.w_raw_assoc[0][1], 2.0, places=12)


if __name__ == "__main__":
    unittest.main()
