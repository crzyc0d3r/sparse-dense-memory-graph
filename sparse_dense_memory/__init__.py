"""Bidirectional Sparse-Dense Memory Self-Organization for LLM Agents."""

from __future__ import annotations

from .attractor import (
    AdapterParameters,
    AttractorControls,
    AttractorResult,
    SparseAttractor,
)
from .benchmark import (
    MultiHopBenchmark,
    build_multihop_benchmark,
    ndcg_at_k,
    recall_at_k,
)
from .embeddings import DeterministicEmbedder
from .fusion import (
    CalibrationExample,
    CalibrationReport,
    FusionParameters,
    RetrievalResult,
    ScoredChunk,
    SparseDenseRetriever,
)
from .graph import MemoryBank, TopicGraph, symmetric_degree_normalize
from .llm_adapter import MemoryLLMAdapter, SynthesisResult
from .models import (
    Chunk,
    Matrix,
    TopicBasin,
    Vector,
    cosine_similarity,
    dot_product,
    kl_divergence,
    l2_norm,
    l2_normalize,
    scaled_dot_product,
    sigmoid,
    softplus,
    stable_softmax,
    zscore_normalize,
)

__all__ = [
    "AdapterParameters",
    "AttractorControls",
    "AttractorResult",
    "CalibrationExample",
    "CalibrationReport",
    "Chunk",
    "DeterministicEmbedder",
    "FusionParameters",
    "Matrix",
    "MemoryBank",
    "MemoryLLMAdapter",
    "MultiHopBenchmark",
    "RetrievalResult",
    "ScoredChunk",
    "SparseAttractor",
    "SparseDenseRetriever",
    "SynthesisResult",
    "TopicBasin",
    "TopicGraph",
    "Vector",
    "build_multihop_benchmark",
    "cosine_similarity",
    "dot_product",
    "kl_divergence",
    "l2_norm",
    "l2_normalize",
    "ndcg_at_k",
    "recall_at_k",
    "scaled_dot_product",
    "sigmoid",
    "softplus",
    "stable_softmax",
    "symmetric_degree_normalize",
    "zscore_normalize",
]
