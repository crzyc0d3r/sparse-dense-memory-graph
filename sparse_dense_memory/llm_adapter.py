"""Optional OpenAI/Anthropic HTTP adapter with deterministic offline extractive fallback."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import os
import re
from typing import Mapping, Sequence
import urllib.error
import urllib.request

from .fusion import ScoredChunk
from .models import Chunk, validate_finite_float

_WORD_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)

_LIVE_API_ERRORS = (
    urllib.error.URLError,
    http.client.HTTPException,
    OSError,
    TimeoutError,
    UnicodeDecodeError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
)


@dataclass(frozen=True)
class SynthesisResult:
    """Grounded QA synthesis output with provider metadata and cited chunk IDs."""

    answer: str
    provider: str
    model: str
    cited_chunk_ids: tuple[str, ...]
    used_live_api: bool


class MemoryLLMAdapter:
    """Adapter for basin summarization and QA synthesis with zero-network offline fallback."""

    def __init__(
        self,
        *,
        openai_model: str = "gpt-4o-mini",
        anthropic_model: str = "claude-3-5-sonnet-latest",
        timeout_seconds: float = 15.0,
        force_offline: bool = False,
        fallback_on_error: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(openai_model, str) or not openai_model.strip():
            raise ValueError("openai_model must be a non-empty string.")
        if not isinstance(anthropic_model, str) or not anthropic_model.strip():
            raise ValueError("anthropic_model must be a non-empty string.")
        timeout_val = validate_finite_float(timeout_seconds, "timeout_seconds")
        if timeout_val <= 0.0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_val}.")

        self._openai_model = openai_model.strip()
        self._anthropic_model = anthropic_model.strip()
        self._timeout = timeout_val
        self._force_offline = bool(force_offline)
        self._fallback_on_error = bool(fallback_on_error)
        self._env = env

    def _read_env(self, key: str) -> str:
        source = os.environ if self._env is None else self._env
        val = source.get(key, "")
        return val.strip() if isinstance(val, str) else ""

    def active_provider(self) -> tuple[str, str]:
        """Return `(provider, model)` that will handle requests without making network calls."""
        if not self._force_offline:
            if self._read_env("OPENAI_API_KEY"):
                return ("openai", self._openai_model)
            if self._read_env("ANTHROPIC_API_KEY"):
                return ("anthropic", self._anthropic_model)
        return ("offline-extractive", "deterministic-extractive-v1")

    @staticmethod
    def _unwrap_chunks(items: Sequence[ScoredChunk | Chunk]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for item in items:
            if isinstance(item, ScoredChunk):
                chunks.append(item.chunk)
            elif isinstance(item, Chunk):
                chunks.append(item)
            else:
                raise ValueError(f"Expected Chunk or ScoredChunk, got {type(item).__name__}.")
        return chunks

    def summarize_basin(self, chunks: Sequence[ScoredChunk | Chunk | str]) -> str:
        """Generate a concise topic basin summary from constituent episodic chunks."""
        if isinstance(chunks, (str, bytes, bytearray, Mapping)):
            raise ValueError("chunks must be a sequence of Chunk/ScoredChunk/str items, not a bare string.")
        texts: list[str] = []
        for item in chunks:
            if isinstance(item, ScoredChunk):
                texts.append(item.chunk.text.strip())
            elif isinstance(item, Chunk):
                texts.append(item.text.strip())
            elif isinstance(item, str):
                texts.append(item.strip())
            else:
                raise ValueError(f"Unsupported chunk item type {type(item).__name__}.")
        clean_texts = [t for t in texts if t]
        if not clean_texts:
            return "Empty topic basin."

        provider, _ = self.active_provider()
        if provider in ("openai", "anthropic"):
            prompt = (
                "Summarize the following episodic memory chunks into one concise, factual "
                "topic sentence preserving identifiers and outcomes:\n\n"
                + "\n".join(f"- {t}" for t in clean_texts)
            )
            try:
                if provider == "openai":
                    return self._call_openai(prompt).strip()
                return self._call_anthropic(prompt).strip()
            except _LIVE_API_ERRORS:
                if not self._fallback_on_error:
                    raise

        # Deterministic offline extractive summary
        primary = clean_texts[0].rstrip(".")
        if len(clean_texts) == 1:
            return f"{primary}."
        secondary = clean_texts[1].rstrip(".")
        combined = f"{primary}; {secondary}."
        return combined[:280]

    def synthesize_answer(
        self,
        query: str,
        retrieved_chunks: Sequence[ScoredChunk | Chunk],
        *,
        max_chunks: int = 3,
    ) -> SynthesisResult:
        """Synthesize a grounded answer from top retrieved chunks."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if isinstance(max_chunks, bool) or not isinstance(max_chunks, int) or max_chunks < 1:
            raise ValueError("max_chunks must be an integer >= 1.")

        chunks = self._unwrap_chunks(retrieved_chunks)[:max_chunks]
        if not chunks:
            return SynthesisResult(
                answer="No supporting memory chunks were retrieved for this query.",
                provider="offline-extractive",
                model="deterministic-extractive-v1",
                cited_chunk_ids=(),
                used_live_api=False,
            )

        cited_ids = tuple(c.chunk_id for c in chunks)
        provider, model = self.active_provider()

        if provider in ("openai", "anthropic"):
            evidence_block = "\n".join(
                f"[{c.chunk_id}] (basin={c.basin_id}): {c.text}" for c in chunks
            )
            prompt = (
                "Answer the user question concisely using ONLY the retrieved episodic evidence "
                "below. Cite supporting chunk IDs in square brackets.\n\n"
                f"Question: {query.strip()}\n\n"
                f"Evidence:\n{evidence_block}"
            )
            try:
                live_text = (
                    self._call_openai(prompt)
                    if provider == "openai"
                    else self._call_anthropic(prompt)
                )
                return SynthesisResult(
                    answer=live_text.strip(),
                    provider=provider,
                    model=model,
                    cited_chunk_ids=cited_ids,
                    used_live_api=True,
                )
            except _LIVE_API_ERRORS:
                if not self._fallback_on_error:
                    raise

        return self._offline_extractive_answer(query, chunks)

    @staticmethod
    def _offline_extractive_answer(query: str, chunks: Sequence[Chunk]) -> SynthesisResult:
        query_terms = set(_WORD_RE.findall(query.lower()))
        statements: list[str] = []
        cited: list[str] = []
        for chk in chunks:
            text_clean = chk.text.strip().rstrip(".")
            if not text_clean:
                continue
            chunk_terms = set(_WORD_RE.findall(text_clean.lower()))
            overlap = len(query_terms & chunk_terms)
            role = "Direct cue" if overlap >= 3 else "Associative evidence"
            statements.append(f"{role} [{chk.chunk_id}]: {text_clean}.")
            cited.append(chk.chunk_id)

        answer = " ".join(statements) if statements else "No non-empty evidence available."
        return SynthesisResult(
            answer=answer,
            provider="offline-extractive",
            model="deterministic-extractive-v1",
            cited_chunk_ids=tuple(cited),
            used_live_api=False,
        )

    def _call_openai(self, prompt: str) -> str:
        api_key = self._read_env("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        payload = json.dumps(
            {
                "model": self._openai_model,
                "temperature": 0.0,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a concise, evidence-grounded memory synthesis assistant.",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if not isinstance(body, Mapping):
            raise ValueError("Unexpected response schema from OpenAI Chat Completions API.")
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI response missing non-empty 'choices' list.")
        first_choice = choices[0]
        if not isinstance(first_choice, Mapping):
            raise ValueError("OpenAI choice entry must be a JSON object.")
        message = first_choice.get("message")
        if not isinstance(message, Mapping):
            raise ValueError("OpenAI choice missing 'message' object.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("OpenAI message 'content' must be a non-empty string.")
        return content.strip()

    def _call_anthropic(self, prompt: str) -> str:
        api_key = self._read_env("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is not configured.")
        payload = json.dumps(
            {
                "model": self._anthropic_model,
                "max_tokens": 350,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=payload,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if not isinstance(body, Mapping):
            raise ValueError("Unexpected response schema from Anthropic Messages API.")
        blocks = body.get("content")
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("Anthropic response missing non-empty 'content' list.")
        first_block = blocks[0]
        if not isinstance(first_block, Mapping):
            raise ValueError("Anthropic content block must be a JSON object.")
        text = first_block.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Anthropic content block 'text' must be a non-empty string.")
        return text.strip()
