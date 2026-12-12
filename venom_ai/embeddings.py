"""Embeddings: a text turned into a list of numbers, so that texts about the same thing sit
close together.

    vector = Ai.embed('How do I reset my password?')
    vectors = Ai.embed(['First text', 'Second text'])

The embedding provider is configured apart from the chat provider, under `embeddings` in
config/ai.py, because not every chat provider has embeddings. An agent may talk to one
provider while its documents are embedded by another.

A driver is small: it takes a list of texts and returns one vector per text.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from typing import Any

from venom_ai.exceptions import ConfigurationError

_WORD = re.compile(r"[A-Za-z0-9]+")


class Embedder:
    """An embedding provider. A driver writes embed(): a list of texts in, one vector per text
    out, in the same order. It raises ProviderError when the call fails."""

    name: str = ""

    def __init__(this, config: dict[str, Any] | None = None) -> None:
        this.config = dict(config or {})

    def defaultModel(this) -> str:
        return str(this.config.get("model") or "")

    def embed(this, texts: list[str], model: str | None = None) -> list[list[float]]:
        raise NotImplementedError


class OpenAiEmbedder(Embedder):
    """OpenAI's embeddings, through its official Python SDK: pip install venom-ai[openai].
    Point base_url at any server that speaks the same API and it works there too.

    config keys: key, model, base_url, organization, timeout, max_retries, dimensions, batch."""

    name = "openai"

    def __init__(this, config: dict[str, Any] | None = None, client: Any = None) -> None:
        super().__init__(config)
        from venom_ai.providers.openai import OpenAiProvider

        # The chat driver already knows how to build the client and how to read its errors
        this._chat = OpenAiProvider(this.config, client=client)
        # Tokens the last call used, when the provider said
        this.lastTokens = 0

    def defaultModel(this) -> str:
        model = this.config.get("model")
        if not model:
            raise ConfigurationError(
                "No embedding model is set. Add OPENAI_EMBEDDING_MODEL to your .env file, or set model under "
                "embeddings.providers.openai in config/ai.py.")
        return str(model)

    def embed(this, texts: list[str], model: str | None = None) -> list[list[float]]:
        batchSize = max(int(this.config.get("batch") or 100), 1)
        vectors: list[list[float]] = []
        this.lastTokens = 0
        for start in range(0, len(texts), batchSize):
            arguments: dict[str, Any] = {"model": model or this.defaultModel(), "input": texts[start:start + batchSize],
                                         "encoding_format": "float"}
            if this.config.get("dimensions"):
                arguments["dimensions"] = int(this.config["dimensions"])
            try:
                answer = this._chat.client().embeddings.create(**arguments)
            except Exception as error:
                raise this._chat.translate(error) from error
            # The provider numbers each vector; they are put back in the order the texts were sent
            for entry in sorted(answer.data, key=lambda entry: entry.index):
                vectors.append([float(number) for number in entry.embedding])
            this.lastTokens += int(getattr(getattr(answer, "usage", None), "prompt_tokens", 0) or 0)
        return vectors


class FakeEmbedder(Embedder):
    """An embedder for tests. It makes no call and always gives the same vector for the same
    text. Texts that share words get vectors that are close, so a search in a test finds what
    a person would expect it to find.

        fake = Ai.fakeEmbeddings()
        Ai.embed('refund policy')
        fake.assertEmbedded('refund policy')

    Give `vectors` a dict of text to vector, or a function, to decide the numbers yourself.
    """

    name = "fake"

    def __init__(this, vectors: dict[str, list[float]] | Callable[[str], list[float]] | None = None,
                 dimensions: int = 64, config: dict[str, Any] | None = None) -> None:
        super().__init__(config)
        this.vectors = vectors
        this.dimensions = dimensions
        this.texts: list[str] = []
        this.calls = 0

    def defaultModel(this) -> str:
        return str(this.config.get("model") or "fake-embeddings")

    def embed(this, texts: list[str], model: str | None = None) -> list[list[float]]:
        this.calls += 1
        this.texts.extend(texts)
        return [this.vectorFor(text) for text in texts]

    def vectorFor(this, text: str) -> list[float]:
        if callable(this.vectors):
            return [float(number) for number in this.vectors(text)]
        if this.vectors and text in this.vectors:
            return [float(number) for number in this.vectors[text]]
        return wordVector(text, this.dimensions)

    # Assertions ---------------------------------------------------------------------------------

    def assertEmbedded(this, text: str) -> None:
        assert any(text in embedded for embedded in this.texts), \
            f"No embedded text contained {text!r}. Texts embedded: {this.texts!r}"

    def assertNothingEmbedded(this) -> None:
        assert not this.texts, f"{len(this.texts)} text(s) were embedded, none were expected."

    def assertEmbeddedCount(this, count: int) -> None:
        assert len(this.texts) == count, f"{len(this.texts)} text(s) were embedded, {count} expected."


def wordVector(text: str, dimensions: int = 64) -> list[float]:
    """A vector made from the words of a text, with no model: every word always lands on the
    same position, so two texts that share words point the same way. Its length is 1."""
    vector = [0.0] * dimensions
    for word in _WORD.findall(text.lower()):
        # A plural and its singular count as one word, as a real model would treat them
        stem = word[:-1] if len(word) > 3 and word.endswith("s") else word
        digest = hashlib.md5(stem.encode("utf-8")).digest()
        position = int.from_bytes(digest[:4], "big") % dimensions
        vector[position] += 1.0 if digest[4] % 2 == 0 else -1.0
    return normalize(vector)


def normalize(vector: list[float]) -> list[float]:
    """The same direction, with length 1. A vector of zeros stays as it is."""
    length = math.sqrt(sum(number * number for number in vector))
    return [number / length for number in vector] if length else list(vector)


def cosineSimilarity(first: list[float], second: list[float]) -> float:
    """How alike two vectors are, from -1 (opposite) to 1 (the same direction)."""
    if len(first) != len(second):
        raise ValueError(f"The vectors have different sizes: {len(first)} and {len(second)}.")
    dot = sum(left * right for left, right in zip(first, second))
    lengths = math.sqrt(sum(number * number for number in first)) * math.sqrt(sum(number * number for number in second))
    return dot / lengths if lengths else 0.0
