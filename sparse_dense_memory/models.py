"""Core immutable data models and numerically stable math primitives."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

Vector = tuple[float, ...]
Matrix = tuple[tuple[float, ...], ...]


def validate_identifier(value: Any, field_name: str) -> str:
    """Validate that an identifier is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def validate_finite_float(value: Any, field_name: str) -> float:
    """Validate that a numeric scalar is a finite int/float (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a real number, got {type(value).__name__}.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return scalar


def validate_vector(values: Any, field_name: str = "embedding") -> Vector:
    """Validate and convert a 1-D numeric sequence into an immutable float tuple."""
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError(f"{field_name} must be a sequence of finite floats.")
    items = list(values)
    if not items:
        raise ValueError(f"{field_name} cannot be zero-dimensional.")
    result: list[float] = []
    for idx, raw in enumerate(items):
        result.append(validate_finite_float(raw, f"{field_name}[{idx}]"))
    return tuple(result)


def _freeze_value(value: Any, path: str = "metadata") -> Any:
    """Recursively freeze mutable containers and validate numeric scalars."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{path} contains non-finite float {value!r}.")
        return value
    if isinstance(value, Mapping):
        frozen_dict: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"{path} keys must be strings, got {type(k).__name__}.")
            frozen_dict[k] = _freeze_value(v, f"{path}.{k}")
        return MappingProxyType(frozen_dict)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_value(v, f"{path}[]") for v in value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(v, f"{path}[]") for v in value)
    return copy.deepcopy(value)


def freeze_metadata(metadata: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Create a deep immutable MappingProxyType copy of caller metadata."""
    if metadata is None:
        return MappingProxyType({})
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping or None.")
    return _freeze_value(metadata, "metadata")


def thaw_metadata(value: Any) -> Any:
    """Convert frozen MappingProxyType / frozenset / bytes structures into JSON-ready types."""
    if isinstance(value, Mapping):
        return {str(k): thaw_metadata(v) for k, v in value.items()}
    if isinstance(value, frozenset):
        return sorted((thaw_metadata(v) for v in value), key=repr)
    if isinstance(value, tuple):
        return [thaw_metadata(v) for v in value]
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="backslashreplace")
    return value


@dataclass(frozen=True)
class Chunk:
    """Fine-grained episodic evidence chunk attached to one or more topic basins."""

    chunk_id: str
    basin_id: str
    text: str
    embedding: Vector
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "chunk_id", validate_identifier(self.chunk_id, "chunk_id"))
        object.__setattr__(self, "basin_id", validate_identifier(self.basin_id, "basin_id"))
        if not isinstance(self.text, str):
            raise ValueError("text must be a string.")
        object.__setattr__(self, "embedding", validate_vector(self.embedding, "embedding"))
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""
        return len(self.embedding)


@dataclass(frozen=True)
class TopicBasin:
    """Coarse semantic/associative memory unit m_i = {summary_i, e_i, C_i, conf_i}."""

    basin_id: str
    summary: str
    embedding: Vector
    chunks: tuple[Chunk, ...] = ()
    confidence: float = 1.0
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "basin_id", validate_identifier(self.basin_id, "basin_id"))
        if not isinstance(self.summary, str):
            raise ValueError("summary must be a string.")
        vec = validate_vector(self.embedding, "embedding")
        object.__setattr__(self, "embedding", vec)

        conf = validate_finite_float(self.confidence, "confidence")
        if conf < 0.0 or conf > 1.0:
            raise ValueError(f"confidence must be within [0, 1], got {conf}.")
        object.__setattr__(self, "confidence", conf)

        if isinstance(self.chunks, (str, bytes, bytearray, Mapping)) or not isinstance(
            self.chunks, Iterable
        ):
            raise ValueError("chunks must be an iterable of Chunk instances.")
        chunk_list = list(self.chunks)
        seen_chunk_ids: set[str] = set()
        for idx, chk in enumerate(chunk_list):
            if not isinstance(chk, Chunk):
                raise ValueError(f"chunks[{idx}] must be a Chunk instance.")
            if chk.dim != len(vec):
                raise ValueError(
                    f"Dimension mismatch in basin {self.basin_id!r}: basin dim={len(vec)}, "
                    f"chunk {chk.chunk_id!r} dim={chk.dim}."
                )
            if chk.chunk_id in seen_chunk_ids:
                raise ValueError(
                    f"Duplicate chunk_id {chk.chunk_id!r} inside basin {self.basin_id!r}."
                )
            seen_chunk_ids.add(chk.chunk_id)
        object.__setattr__(self, "chunks", tuple(chunk_list))
        object.__setattr__(self, "metadata", freeze_metadata(self.metadata))

    @property
    def dim(self) -> int:
        """Embedding dimensionality."""
        return len(self.embedding)


def dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact inner product between equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}.")
    return math.fsum(x * y for x, y in zip(a, b))


def l2_norm(v: Sequence[float]) -> float:
    """Overflow-safe Euclidean norm of a vector."""
    if isinstance(v, (str, bytes, bytearray, Mapping)) or not isinstance(v, Iterable):
        raise ValueError("vector must be a sequence of finite floats.")
    items = [validate_finite_float(x, f"vector[{i}]") for i, x in enumerate(v)]
    return math.hypot(*items)


def l2_normalize(v: Sequence[float]) -> Vector:
    """L2-normalize a vector, returning a zero vector if the norm is zero."""
    vec = validate_vector(v, "vector")
    norm = math.hypot(*vec)
    if norm <= 0.0:
        return tuple(0.0 for _ in vec)
    return tuple(x / norm for x in vec)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Overflow-safe cosine similarity in [-1, 1], returning 0.0 if either norm is zero."""
    vec_a = validate_vector(a, "a")
    vec_b = validate_vector(b, "b")
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}.")
    norm_a = math.hypot(*vec_a)
    norm_b = math.hypot(*vec_b)
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    cos_val = math.fsum((x / norm_a) * (y / norm_b) for x, y in zip(vec_a, vec_b))
    return max(-1.0, min(1.0, cos_val))


def scaled_dot_product(a: Sequence[float], b: Sequence[float]) -> float:
    """Scaled inner product (a^T b) / sqrt(d) matching paper cue and DR raw logits."""
    if len(a) != len(b) or len(a) == 0:
        raise ValueError(f"Invalid vector dimensions for scaled_dot_product: {len(a)} vs {len(b)}.")
    return dot_product(a, b) / math.sqrt(float(len(a)))


def sigmoid(x: float) -> float:
    """Overflow-safe logistic sigmoid in (0, 1)."""
    val = validate_finite_float(x, "x")
    if val >= 0.0:
        z = math.exp(-val)
        return 1.0 / (1.0 + z)
    z = math.exp(val)
    return z / (1.0 + z)


def softplus(x: float) -> float:
    """Overflow-safe softplus log(1 + exp(x)) >= 0."""
    val = validate_finite_float(x, "x")
    return max(val, 0.0) + math.log1p(math.exp(-abs(val)))


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> Vector:
    """Numerically stable temperature softmax returning a valid simplex distribution."""
    tau = validate_finite_float(temperature, "temperature")
    if tau <= 0.0:
        raise ValueError(f"temperature must be strictly positive, got {tau}.")
    if isinstance(logits, (str, bytes, bytearray, Mapping)) or not isinstance(logits, Iterable):
        raise ValueError("logits must be a sequence of finite floats.")
    validated = [validate_finite_float(v, f"logits[{i}]") for i, v in enumerate(logits)]
    if not validated:
        return ()
    scaled = [v / tau for v in validated]
    max_val = max(scaled)
    exps = [math.exp(s - max_val) for s in scaled]
    total = math.fsum(exps)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / float(len(validated))
        return tuple(uniform for _ in validated)
    probs = [max(0.0, e / total) for e in exps]
    norm = math.fsum(probs)
    return tuple(p / norm for p in probs)


def zscore_normalize(values: Sequence[float]) -> Vector:
    """Standardize a sequence to zero mean and unit population std (0.0 if degenerate)."""
    if isinstance(values, (str, bytes, bytearray, Mapping)) or not isinstance(values, Iterable):
        raise ValueError("values must be a sequence of finite floats.")
    clean = [validate_finite_float(v, f"values[{i}]") for i, v in enumerate(values)]
    n = len(clean)
    if n == 0:
        return ()
    if n == 1:
        return (0.0,)
    mean_val = math.fsum(clean) / float(n)
    std_val = math.hypot(*(x - mean_val for x in clean)) / math.sqrt(float(n))
    if std_val <= 1e-12:
        return tuple(0.0 for _ in clean)
    return tuple((x - mean_val) / std_val for x in clean)


def kl_divergence(
    target: Sequence[float],
    predicted: Sequence[float],
    eps: float = 1e-12,
) -> float:
    """Compute KL(target || predicted) for two discrete probability distributions."""
    eps_val = validate_finite_float(eps, "eps")
    if eps_val <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps_val}.")
    if len(target) != len(predicted):
        raise ValueError(f"Distribution length mismatch: {len(target)} != {len(predicted)}.")
    if not target:
        return 0.0
    total = 0.0
    for i, (p_raw, q_raw) in enumerate(zip(target, predicted)):
        p = validate_finite_float(p_raw, f"target[{i}]")
        q = validate_finite_float(q_raw, f"predicted[{i}]")
        if p < -1e-9 or q < -1e-9:
            raise ValueError("Probability distributions must be non-negative.")
        if p > 1e-15:
            q_safe = max(q, eps_val)
            total += p * math.log(p / q_safe)
    return max(0.0, total)
