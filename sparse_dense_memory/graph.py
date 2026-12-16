"""Dual semantic and episodic-metadata associative topic graph builder."""

from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from .models import (
    Chunk,
    Matrix,
    TopicBasin,
    Vector,
    cosine_similarity,
    validate_finite_float,
    validate_identifier,
)


def symmetric_degree_normalize(raw_matrix: Sequence[Sequence[float]]) -> tuple[Matrix, Matrix, Vector]:
    """Symmetrize a non-negative zero-diagonal adjacency and apply D^{-1/2} A D^{-1/2}.

    Returns:
        (raw_symmetric, degree_normalized_symmetric, degrees)
    """
    n = len(raw_matrix)
    if n == 0:
        return (), (), ()

    checked: list[list[float]] = []
    for i, row in enumerate(raw_matrix):
        if len(row) != n:
            raise ValueError(f"Adjacency matrix must be square ({n}x{n}), row {i} has len {len(row)}.")
        clean_row: list[float] = []
        for j, val in enumerate(row):
            scalar = validate_finite_float(val, f"adjacency[{i}][{j}]")
            if scalar < 0.0:
                raise ValueError(f"Adjacency weights must be non-negative, got {scalar} at ({i}, {j}).")
            clean_row.append(scalar)
        checked.append(clean_row)

    sym_raw: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            avg = 0.5 * (checked[i][j] + checked[j][i])
            sym_raw[i][j] = avg
            sym_raw[j][i] = avg

    degrees = [math.fsum(row) for row in sym_raw]

    norm_tmp: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        if degrees[i] <= 0.0:
            continue
        for j in range(n):
            if i == j or degrees[j] <= 0.0:
                continue
            norm_tmp[i][j] = sym_raw[i][j] / math.sqrt(degrees[i] * degrees[j])

    # Explicit post-normalization symmetrization eliminates any floating-point asymmetry.
    norm_sym: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            exact = 0.5 * (norm_tmp[i][j] + norm_tmp[j][i])
            norm_sym[i][j] = exact
            norm_sym[j][i] = exact

    return (
        tuple(tuple(r) for r in sym_raw),
        tuple(tuple(r) for r in norm_sym),
        tuple(degrees),
    )


def _extract_string_tokens(value: Any) -> set[str]:
    """Extract normalized non-empty string identifiers from a scalar or collection."""
    if value is None:
        return set()
    if isinstance(value, str):
        stripped = value.strip()
        return {stripped} if stripped else set()
    if isinstance(value, (list, tuple, set, frozenset)):
        out: set[str] = set()
        for item in value:
            if isinstance(item, str) and item.strip():
                out.add(item.strip())
        return out
    return set()


def _extract_explicit_links(metadata: Mapping[str, Any]) -> dict[str, float]:
    """Extract explicit basin->weight links from basin metadata."""
    links: dict[str, float] = {}
    for key in ("links", "associative_links", "linked_basins", "neighbors"):
        raw = metadata.get(key)
        if raw is None:
            continue
        if isinstance(raw, Mapping):
            for target_id, weight_val in raw.items():
                if not isinstance(target_id, str) or not target_id.strip():
                    raise ValueError(f"Invalid target basin ID in metadata.{key}.")
                weight = validate_finite_float(weight_val, f"metadata.{key}[{target_id!r}]")
                if weight < 0.0:
                    raise ValueError(f"Associative link weight must be >= 0, got {weight}.")
                if weight > 0.0:
                    tid = target_id.strip()
                    links[tid] = links.get(tid, 0.0) + weight
        elif isinstance(raw, (list, tuple, set, frozenset)):
            for target_id in raw:
                if not isinstance(target_id, str) or not target_id.strip():
                    raise ValueError(f"Invalid target basin ID in metadata.{key}.")
                tid = target_id.strip()
                links[tid] = links.get(tid, 0.0) + 1.0
        elif isinstance(raw, str) and raw.strip():
            tid = raw.strip()
            links[tid] = links.get(tid, 0.0) + 1.0
    return links


class TopicGraph:
    """Memory bank M = {m_1, ..., m_K} with dual normalized semantic & associative graphs."""

    def __init__(
        self,
        basins: Sequence[TopicBasin],
        *,
        semantic_threshold: float = 0.0,
        associative_edges: Iterable[tuple[str, str] | tuple[str, str, float]] | None = None,
        allow_shared_chunks: bool = True,
    ) -> None:
        if isinstance(basins, (str, bytes, bytearray, Mapping)) or not isinstance(basins, Iterable):
            raise ValueError("basins must be a sequence of TopicBasin objects.")
        threshold = validate_finite_float(semantic_threshold, "semantic_threshold")
        if threshold < 0.0 or threshold >= 1.0:
            raise ValueError(f"semantic_threshold must lie in [0.0, 1.0), got {threshold}.")

        basin_list = list(basins)
        basin_id_to_idx: dict[str, int] = {}
        expected_dim: int | None = None

        chunk_by_id: dict[str, Chunk] = {}
        ordered_chunks: list[Chunk] = []
        chunk_sources: dict[str, list[int]] = {}

        for idx, basin in enumerate(basin_list):
            if not isinstance(basin, TopicBasin):
                raise ValueError(f"basins[{idx}] must be a TopicBasin instance.")
            if basin.basin_id in basin_id_to_idx:
                raise ValueError(f"Duplicate basin_id {basin.basin_id!r} in memory bank.")
            if expected_dim is None:
                expected_dim = basin.dim
            elif basin.dim != expected_dim:
                raise ValueError(
                    f"Basin dimension mismatch: expected {expected_dim}, "
                    f"got {basin.dim} on basin {basin.basin_id!r}."
                )
            basin_id_to_idx[basin.basin_id] = idx

            for chk in basin.chunks:
                existing = chunk_by_id.get(chk.chunk_id)
                if existing is not None:
                    if not allow_shared_chunks:
                        raise ValueError(
                            f"Duplicate chunk_id {chk.chunk_id!r} across basins is disallowed."
                        )
                    if existing.text != chk.text or existing.embedding != chk.embedding:
                        raise ValueError(
                            f"Conflicting duplicate chunk_id {chk.chunk_id!r} across basins."
                        )
                    chunk_sources[chk.chunk_id].append(idx)
                else:
                    chunk_by_id[chk.chunk_id] = chk
                    ordered_chunks.append(chk)
                    chunk_sources[chk.chunk_id] = [idx]

        # Validate that every Chunk's primary basin_id exists in the memory bank and owns the chunk.
        for chk in ordered_chunks:
            primary_idx = basin_id_to_idx.get(chk.basin_id)
            if primary_idx is None or primary_idx not in chunk_sources[chk.chunk_id]:
                raise ValueError(
                    f"Chunk {chk.chunk_id!r} declares primary basin_id {chk.basin_id!r}, "
                    "which is not among the basins owning this chunk in the memory bank."
                )

        self._basins: tuple[TopicBasin, ...] = tuple(basin_list)
        self._basin_id_to_idx: Mapping[str, int] = MappingProxyType(basin_id_to_idx)
        self._chunks: tuple[Chunk, ...] = tuple(ordered_chunks)
        self._chunk_by_id: Mapping[str, Chunk] = MappingProxyType(chunk_by_id)
        self._chunk_sources: Mapping[str, tuple[int, ...]] = MappingProxyType(
            {cid: tuple(srcs) for cid, srcs in chunk_sources.items()}
        )
        self._dim: int = expected_dim if expected_dim is not None else 0
        self._semantic_threshold: float = threshold

        k = len(self._basins)

        # 1. Semantic adjacency W_sem from positive inter-basin cosine similarities.
        raw_sem = [[0.0] * k for _ in range(k)]
        for i in range(k):
            for j in range(i + 1, k):
                sim = cosine_similarity(self._basins[i].embedding, self._basins[j].embedding)
                if sim > threshold:
                    raw_sem[i][j] = sim
                    raw_sem[j][i] = sim
        self._w_raw_sem, self._w_sem, self._sem_degrees = symmetric_degree_normalize(raw_sem)

        # 2. Episodic-metadata associative adjacency W_assoc.
        raw_assoc = self._build_raw_associative_matrix(associative_edges)
        self._w_raw_assoc, self._w_assoc, self._assoc_degrees = symmetric_degree_normalize(raw_assoc)

    def _build_raw_associative_matrix(
        self,
        associative_edges: Iterable[tuple[str, str] | tuple[str, str, float]] | None,
    ) -> list[list[float]]:
        if associative_edges is not None and (
            isinstance(associative_edges, (str, bytes, bytearray, Mapping))
            or not isinstance(associative_edges, Iterable)
        ):
            raise ValueError("associative_edges must be an iterable of edge tuples, not a string.")

        k = len(self._basins)
        raw_assoc = [[0.0] * k for _ in range(k)]
        if k == 0:
            if associative_edges is not None:
                for _ in associative_edges:
                    raise ValueError("Cannot add associative_edges to an empty memory bank.")
            return raw_assoc

        explicit_links_per_basin: list[dict[str, float]] = []
        sessions_per_basin: list[set[str]] = []
        refs_per_basin: list[set[str]] = []
        tags_per_basin: list[dict[str, set[str]]] = []

        for basin in self._basins:
            all_metas: list[Mapping[str, Any]] = [basin.metadata] + [c.metadata for c in basin.chunks]
            explicit_links_per_basin.append(_extract_explicit_links(basin.metadata))

            sess_set: set[str] = set()
            ref_set: set[str] = set()
            tag_families: dict[str, set[str]] = {
                "entities": set(),
                "tags": set(),
                "events": set(),
            }

            for meta in all_metas:
                for skey in ("session_id", "episode_id", "conversation_id", "sessions", "episodes"):
                    sess_set.update(_extract_string_tokens(meta.get(skey)))
                for rkey in (
                    "prev_session",
                    "next_session",
                    "parent_episode",
                    "temporal_links",
                    "causal_links",
                    "related_sessions",
                ):
                    ref_set.update(_extract_string_tokens(meta.get(rkey)))
                for tkey in ("entities", "tags", "events"):
                    tag_families[tkey].update(
                        tok.lower() for tok in _extract_string_tokens(meta.get(tkey))
                    )

            sessions_per_basin.append(sess_set)
            refs_per_basin.append(ref_set)
            tags_per_basin.append(tag_families)

        for i in range(k):
            ident_i = {self._basins[i].basin_id} | sessions_per_basin[i]
            for j in range(i + 1, k):
                ident_j = {self._basins[j].basin_id} | sessions_per_basin[j]

                # Explicit metadata links: align one-sided weight w with associative_edges (u, v, w),
                # and average if both endpoints specify weights.
                w_ij = explicit_links_per_basin[i].get(self._basins[j].basin_id, 0.0)
                w_ji = explicit_links_per_basin[j].get(self._basins[i].basin_id, 0.0)
                if w_ij > 0.0 and w_ji > 0.0:
                    w_link = 0.5 * (w_ij + w_ji)
                else:
                    w_link = w_ij + w_ji
                if w_link > 0.0:
                    raw_assoc[i][j] += w_link
                    raw_assoc[j][i] += w_link

                # Shared session / episode membership
                if sessions_per_basin[i] and sessions_per_basin[j]:
                    inter = sessions_per_basin[i] & sessions_per_basin[j]
                    if inter:
                        union = sessions_per_basin[i] | sessions_per_basin[j]
                        w_sess = float(len(inter)) / float(len(union))
                        raw_assoc[i][j] += w_sess
                        raw_assoc[j][i] += w_sess

                # Temporal / causal chain references in either direction
                if (refs_per_basin[i] & ident_j) or (refs_per_basin[j] & ident_i):
                    raw_assoc[i][j] += 1.0
                    raw_assoc[j][i] += 1.0

                # Shared entity / tag / event cues
                for family in ("entities", "tags", "events"):
                    set_i = tags_per_basin[i][family]
                    set_j = tags_per_basin[j][family]
                    if set_i and set_j:
                        inter = set_i & set_j
                        if inter:
                            union = set_i | set_j
                            jaccard = float(len(inter)) / float(len(union))
                            w_tag = 0.5 * min(1.0, float(len(inter))) + 0.5 * jaccard
                            raw_assoc[i][j] += w_tag
                            raw_assoc[j][i] += w_tag

        if associative_edges is not None:
            for edge in associative_edges:
                if isinstance(edge, (str, bytes, bytearray, Mapping)) or not isinstance(
                    edge, Sequence
                ):
                    raise ValueError(
                        "Each associative edge must be a (u, v) or (u, v, weight) tuple, not a string."
                    )
                if len(edge) == 2:
                    u_raw, v_raw = edge
                    weight = 1.0
                elif len(edge) == 3:
                    u_raw, v_raw, raw_w = edge
                    weight = validate_finite_float(raw_w, f"associative_edge({u_raw!r}, {v_raw!r})")
                else:
                    raise ValueError("Each associative edge must be (u, v) or (u, v, weight).")
                u_id = validate_identifier(u_raw, "associative_edge[0]")
                v_id = validate_identifier(v_raw, "associative_edge[1]")
                if weight < 0.0:
                    raise ValueError(f"Associative edge weight must be non-negative, got {weight}.")
                if u_id not in self._basin_id_to_idx:
                    raise ValueError(f"Unknown basin_id {u_id!r} in associative_edges.")
                if v_id not in self._basin_id_to_idx:
                    raise ValueError(f"Unknown basin_id {v_id!r} in associative_edges.")
                u_idx = self._basin_id_to_idx[u_id]
                v_idx = self._basin_id_to_idx[v_id]
                if u_idx != v_idx and weight > 0.0:
                    raw_assoc[u_idx][v_idx] += weight
                    raw_assoc[v_idx][u_idx] += weight

        return raw_assoc

    @property
    def num_basins(self) -> int:
        return len(self._basins)

    @property
    def num_chunks(self) -> int:
        return self._chunks.__len__()

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def semantic_threshold(self) -> float:
        return self._semantic_threshold

    @property
    def basins(self) -> tuple[TopicBasin, ...]:
        return self._basins

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self._chunks

    @property
    def w_raw_sem(self) -> Matrix:
        return self._w_raw_sem

    @property
    def w_sem(self) -> Matrix:
        return self._w_sem

    @property
    def sem_degrees(self) -> Vector:
        return self._sem_degrees

    @property
    def w_raw_assoc(self) -> Matrix:
        return self._w_raw_assoc

    @property
    def w_assoc(self) -> Matrix:
        return self._w_assoc

    @property
    def assoc_degrees(self) -> Vector:
        return self._assoc_degrees

    def get_basin(self, basin_id: str) -> TopicBasin:
        idx = self.basin_index(basin_id)
        return self._basins[idx]

    def basin_index(self, basin_id: str) -> int:
        if basin_id not in self._basin_id_to_idx:
            raise KeyError(f"Unknown basin_id {basin_id!r}.")
        return self._basin_id_to_idx[basin_id]

    def get_chunk(self, chunk_id: str) -> Chunk:
        if chunk_id not in self._chunk_by_id:
            raise KeyError(f"Unknown chunk_id {chunk_id!r}.")
        return self._chunk_by_id[chunk_id]

    def source_basin_indices(self, chunk_id: str) -> tuple[int, ...]:
        """Return indices of all basins owning `chunk_id`: src(c) = {i : c in C_i}."""
        if chunk_id not in self._chunk_sources:
            raise KeyError(f"Unknown chunk_id {chunk_id!r}.")
        return self._chunk_sources[chunk_id]

    def source_weight(self, basin_idx: int, chunk_id: str) -> float:
        """Uniform source normalization rho_i(c) = I[c in C_i] / sum_j I[c in C_j]."""
        if basin_idx < 0 or basin_idx >= len(self._basins):
            raise IndexError(f"basin_idx {basin_idx} out of range [0, {len(self._basins)}).")
        sources = self.source_basin_indices(chunk_id)
        if basin_idx not in sources:
            return 0.0
        return 1.0 / float(len(sources))


MemoryBank = TopicGraph
