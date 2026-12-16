"""Deterministic multi-scale feature-hashed text embedder using SHA-256."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
import re

from .models import Vector, l2_normalize

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)


def _sha256_probe(feature: str, dim: int, num_probes: int = 3) -> list[tuple[int, float]]:
    """Deterministically project a feature string into signed coordinate updates."""
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    updates: list[tuple[int, float]] = []
    scale = 1.0 / math.sqrt(float(num_probes))
    for probe in range(num_probes):
        offset = probe * 5
        bucket_raw = int.from_bytes(digest[offset : offset + 4], "big")
        sign_byte = digest[offset + 4]
        idx = bucket_raw % dim
        sign = 1.0 if (sign_byte & 1) == 0 else -1.0
        updates.append((idx, sign * scale))
    return updates


@dataclass(frozen=True)
class DeterministicEmbedder:
    """Offline multi-scale lexical, bigram, and character n-gram SHA-256 embedder."""

    dim: int = 64
    num_probes: int = 3

    def __post_init__(self) -> None:
        if isinstance(self.dim, bool) or not isinstance(self.dim, int) or self.dim < 2:
            raise ValueError(f"dim must be an integer >= 2, got {self.dim!r}.")
        if (
            isinstance(self.num_probes, bool)
            or not isinstance(self.num_probes, int)
            or self.num_probes < 1
            or self.num_probes > 6
        ):
            raise ValueError(f"num_probes must be an integer in [1, 6], got {self.num_probes!r}.")

    def embed(self, text: str) -> Vector:
        """Encode text into an L2-normalized vector of length `self.dim`."""
        if not isinstance(text, str):
            raise ValueError(f"text must be a string, got {type(text).__name__}.")

        raw_tokens = _TOKEN_RE.findall(text.lower())
        if not raw_tokens:
            return tuple(0.0 for _ in range(self.dim))

        expanded_tokens: list[str] = []
        for tok in raw_tokens:
            expanded_tokens.append(tok)
            if "-" in tok or "_" in tok:
                parts = [p for p in re.split(r"[-_]+", tok) if p]
                if len(parts) > 1:
                    expanded_tokens.extend(parts)

        feature_weights: dict[str, float] = {}

        # 1. Sublinear TF-weighted unigrams with stopword attenuation
        unigram_counts = Counter(expanded_tokens)
        for tok, count in unigram_counts.items():
            tf = 1.0 + math.log(float(count))
            if tok in _STOPWORDS:
                base_weight = 0.12
            elif any(ch.isdigit() for ch in tok) or "-" in tok or "_" in tok:
                base_weight = 1.30
            else:
                base_weight = 1.00
            feature_weights[f"u:{tok}"] = base_weight * tf

        # 2. Content-bearing bigrams
        content_seq = [t for t in raw_tokens if t not in _STOPWORDS]
        for a, b in zip(content_seq, content_seq[1:]):
            key = f"b:{a}_{b}"
            feature_weights[key] = feature_weights.get(key, 0.0) + 0.65

        # 3. Character 4-grams on content words for morphological stem alignment
        for tok in unigram_counts:
            if tok in _STOPWORDS or len(tok) < 4:
                continue
            padded = f"<{tok}>"
            ngrams = [padded[i : i + 4] for i in range(len(padded) - 3)]
            if not ngrams:
                continue
            per_ngram = 0.35 / math.sqrt(float(len(ngrams)))
            for ng in ngrams:
                key = f"c4:{ng}"
                feature_weights[key] = feature_weights.get(key, 0.0) + per_ngram

        acc = [0.0] * self.dim
        for feat in sorted(feature_weights):
            weight = feature_weights[feat]
            for idx, signed_proj in _sha256_probe(feat, self.dim, self.num_probes):
                acc[idx] += weight * signed_proj

        return l2_normalize(acc)
