"""Ai: the front door. It knows the configured providers, the conversation store and the fake.

    Ai.text('Write a haiku about rain')
    Ai.agent('You answer questions about orders.', tools=[orderStatus]).prompt('Where is order 1042?')
    Ai.provider('openai')

In a Venom app the settings come from config/ai.py. Anywhere else, call Ai.configure({...})
or set ANTHROPIC_API_KEY / OPENAI_API_KEY in the environment.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

from venom_ai.embeddings import Embedder, FakeEmbedder
from venom_ai.exceptions import ConfigurationError, StrayRequest
from venom_ai.memory import ConversationStore, DatabaseStore, FileStore, MemoryStore
from venom_ai.providers.base import Provider
from venom_ai.providers.fake import FakeProvider
from venom_ai.vectors import MemoryVectorStore, VectorStore


# Servers whose own model names already look like 'maker/model'. With one of them as the
# default provider, a model name is never split into a provider and a model.
MODEL_ROUTERS = ("openrouter", "together", "fireworks", "openai-compatible")


def defaultConfig() -> dict[str, Any]:
    """What is used when nothing was configured: keys and models from the environment."""
    return {
        "default": os.environ.get("AI_PROVIDER", "anthropic"),
        "providers": {
            "anthropic": {"driver": "anthropic", "key": os.environ.get("ANTHROPIC_API_KEY"),
                          "model": os.environ.get("ANTHROPIC_MODEL")},
            "openai": {"driver": "openai", "key": os.environ.get("OPENAI_API_KEY"),
                       "model": os.environ.get("OPENAI_MODEL"), "base_url": os.environ.get("OPENAI_BASE_URL")},
        },
        "memory": {"store": "memory"},
        # Embeddings have their own provider: a chat provider does not always offer them
        "embeddings": {
            "default": os.environ.get("AI_EMBEDDING_PROVIDER", "openai"),
            "providers": {
                "openai": {"driver": "openai", "key": os.environ.get("OPENAI_API_KEY"),
                           "model": os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
                           "base_url": os.environ.get("OPENAI_BASE_URL")},
            },
        },
        "vectors": {"store": "memory"},
        "max_steps": 10,
        "retries": 2,
    }


class AiManager:
    def __init__(this) -> None:
        this._config: dict[str, Any] | None = None
        this._configResolver: Callable[[], dict[str, Any] | None] | None = None
        this._providers: dict[str, Provider] = {}
        this._drivers: dict[str, Callable[[dict[str, Any]], Provider]] = {}
        this._fake: FakeProvider | None = None
        this._memory: ConversationStore | None = None
        this._listeners: list[Callable[[str, dict[str, Any]], Any]] = []
        this._preventStray = False
        this._embedders: dict[str, Embedder] = {}
        this._embedderDrivers: dict[str, Callable[[dict[str, Any]], Embedder]] = {}
        this._fakeEmbedder: FakeEmbedder | None = None
        this._vectors: VectorStore | None = None
        # Waiting between retries goes through here, so tests do not really wait
        this.sleep: Callable[[float], Any] = time.sleep

    # Configuration ------------------------------------------------------------------------------

    def configure(this, config: dict[str, Any]) -> AiManager:
        """Set the configuration by hand. Providers made from the old one are forgotten."""
        this._config = config
        this._providers.clear()
        this._embedders.clear()
        this._memory = None
        this._vectors = None
        return this

    def resolveConfigUsing(this, resolver: Callable[[], dict[str, Any] | None] | None) -> AiManager:
        """Where the configuration is read from when none was set by hand: Venom's config('ai')."""
        this._configResolver = resolver
        this._providers.clear()
        this._embedders.clear()
        this._memory = None
        this._vectors = None
        return this

    def config(this, key: str | None = None, default: Any = None) -> Any:
        config = this._config
        if config is None and this._configResolver is not None:
            config = this._configResolver()
        if config is None:
            config = defaultConfig()
        if key is None:
            return config
        value: Any = config
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value

    # Providers ----------------------------------------------------------------------------------

    def extend(this, driver: str, factory: Callable[[dict[str, Any]], Provider]) -> AiManager:
        """Add a driver of your own: Ai.extend('mistral', lambda config: MistralProvider(config))."""
        this._drivers[driver] = factory
        this._providers.clear()
        return this

    def provider(this, name: str | None = None) -> Provider:
        if this._fake is not None:
            return this._fake
        name = name or this.config("default", "anthropic")
        if name not in this._providers:
            if this._preventStray:
                raise StrayRequest(f"A request to the '{name}' provider was about to be made. Call Ai.fake() in this test.")
            this._providers[name] = this.makeProvider(name)
        return this._providers[name]

    def makeProvider(this, name: str) -> Provider:
        settings = this.config(f"providers.{name}")
        if settings is None:
            settings = this.wellKnown(name)
        if settings is None:
            known = ", ".join(sorted(this.config("providers", {}))) or "none"
            raise ConfigurationError(f"No AI provider named '{name}' is configured. Configured providers: {known}.")
        driver = settings.get("driver", name)
        if driver in this._drivers:
            return this._drivers[driver](settings)
        if driver == "anthropic":
            from venom_ai.providers.anthropic import AnthropicProvider

            return AnthropicProvider(settings)
        if driver == "openai":
            from venom_ai.providers.openai import OpenAiProvider

            return OpenAiProvider(settings)
        if driver == "gemini":
            from venom_ai.providers.gemini import GeminiProvider

            return GeminiProvider(settings)
        from venom_ai.providers.compatible import PRESETS, OpenAiCompatibleProvider

        if driver in PRESETS or driver == "openai-compatible":
            return OpenAiCompatibleProvider(settings)
        raise ConfigurationError(f"There is no AI driver named '{driver}'. Use 'anthropic', 'openai', 'gemini', "
                                 f"'openai-compatible' or one of {', '.join(sorted(PRESETS))}, or add one with Ai.extend().")

    def wellKnown(this, name: str) -> dict[str, Any] | None:
        """The settings of a provider that is not in config/ai.py but is known by name, read
        from the environment: 'gemini' (GEMINI_API_KEY), 'groq' (GROQ_API_KEY) and the rest."""
        if name in ("anthropic", "openai"):
            return defaultConfig()["providers"][name]
        if name == "gemini":
            return {"driver": "gemini", "key": os.environ.get("GEMINI_API_KEY"), "model": os.environ.get("GEMINI_MODEL")}
        from venom_ai.providers.compatible import presetSettings

        return presetSettings(name)

    def splitModel(this, model: str) -> tuple[str | None, str]:
        """'groq/llama-3.3-70b-versatile' is the groq provider and its model. The part before
        the first slash is a provider only when one by that name is configured or well known;
        otherwise the whole text is the model's name, as with 'meta-llama/Llama-3' on OpenRouter."""
        name, slash, rest = (model or "").partition("/")
        if not slash or not name or not rest:
            return None, model or ""
        default = str(this.config("default", "") or "")
        defaultDriver = str((this.config(f"providers.{default}") or {}).get("driver") or default)
        if defaultDriver in MODEL_ROUTERS and name != default:
            # A server that routes to many makers names its models 'maker/model' itself
            return None, model
        if this.config(f"providers.{name}") is not None or this.wellKnown(name) is not None:
            return name, rest
        return None, model

    # Testing ------------------------------------------------------------------------------------

    def fake(this, answers: Any = None) -> FakeProvider:
        """Answer every request from a script instead of a real model. Returns the fake, which
        records what was sent and has assertions: assertPrompted(), assertSentCount()..."""
        this._fake = FakeProvider(answers)
        return this._fake

    def preventStrayRequests(this, prevent: bool = True) -> AiManager:
        """Raise when code is about to reach a real provider. Put it in a test's setUp."""
        this._preventStray = prevent
        if prevent:
            this._providers.clear()
            this._embedders.clear()
        return this

    def restore(this) -> AiManager:
        """Undo fake() and preventStrayRequests(), and forget conversations kept in memory."""
        this._fake = None
        this._preventStray = False
        this._providers.clear()
        this._memory = None
        this._fakeEmbedder = None
        this._embedders.clear()
        this._vectors = None
        return this

    # Memory -------------------------------------------------------------------------------------

    def memory(this) -> ConversationStore:
        if this._memory is None:
            settings = this.config("memory", {}) or {}
            store = settings.get("store", "memory")
            if store == "file":
                this._memory = FileStore(settings.get("path") or "storage/framework/ai")
            elif store == "database":
                this._memory = DatabaseStore(settings.get("table", "ai_conversations"), settings.get("connection"))
            elif store == "memory":
                this._memory = MemoryStore()
            else:
                raise ConfigurationError(f"There is no conversation store named '{store}'. Use 'memory', 'file' or 'database'.")
        return this._memory

    def useMemory(this, store: ConversationStore | None) -> AiManager:
        this._memory = store
        return this

    # Embeddings ---------------------------------------------------------------------------------

    def embed(this, text: str | list[str], embedder: Embedder | str | None = None, model: str | None = None) -> Any:
        """A text as a vector, or a list of texts as a list of vectors, in the same order.
        embedder is a name from `embeddings.providers` in config/ai.py; empty means the default."""
        texts = [text] if isinstance(text, str) else list(text)
        chosen = this.embedder(embedder)
        vectors = chosen.embed(texts, model) if texts else []
        if len(vectors) != len(texts):
            raise ValueError(f"The '{chosen.name}' embedder returned {len(vectors)} vectors for {len(texts)} texts.")
        this.emit("embedded", {"embedder": chosen, "count": len(texts), "tokens": getattr(chosen, "lastTokens", 0)})
        return vectors[0] if isinstance(text, str) else vectors

    def embedder(this, name: Embedder | str | None = None) -> Embedder:
        """The embedding provider with that name, or the default one. An Embedder you made
        yourself is returned as it is, except in a test: there the fake stands in for it."""
        if isinstance(name, FakeEmbedder):
            return name
        if this._fakeEmbedder is not None:
            return this._fakeEmbedder
        if isinstance(name, Embedder):
            if this._preventStray:
                raise StrayRequest(
                    f"A request to the '{name.name}' embedding provider was about to be made. Call Ai.fakeEmbeddings() in this test.")
            return name
        name = name or this.embeddingConfig("default", "openai")
        if name not in this._embedders:
            if this._preventStray:
                raise StrayRequest(
                    f"A request to the '{name}' embedding provider was about to be made. Call Ai.fakeEmbeddings() in this test.")
            this._embedders[name] = this.makeEmbedder(name)
        return this._embedders[name]

    def embeddingConfig(this, key: str, default: Any = None) -> Any:
        """A value under `embeddings`. A config file written before embeddings existed has no
        such section: the defaults read from the environment are used then."""
        if this.config("embeddings") is None:
            value: Any = defaultConfig()["embeddings"]
            for part in key.split("."):
                if not isinstance(value, dict) or part not in value:
                    return default
                value = value[part]
            return value
        return this.config(f"embeddings.{key}", default)

    def makeEmbedder(this, name: str) -> Embedder:
        settings = this.embeddingConfig(f"providers.{name}")
        if settings is None:
            known = ", ".join(sorted(this.embeddingConfig("providers", {}))) or "none"
            raise ConfigurationError(f"No embedding provider named '{name}' is configured. Configured embedding providers: {known}.")
        driver = settings.get("driver", name)
        if driver in this._embedderDrivers:
            return this._embedderDrivers[driver](settings)
        if driver == "openai":
            from venom_ai.embeddings import OpenAiEmbedder

            return OpenAiEmbedder(settings)
        if driver == "fake":
            return FakeEmbedder(dimensions=int(settings.get("dimensions") or 64), config=settings)
        raise ConfigurationError(
            f"There is no embedding driver named '{driver}'. Use 'openai', or add one with Ai.extendEmbeddings().")

    def extendEmbeddings(this, driver: str, factory: Callable[[dict[str, Any]], Embedder]) -> AiManager:
        """Add an embedding driver of your own: Ai.extendEmbeddings('voyage', lambda config: VoyageEmbedder(config))."""
        this._embedderDrivers[driver] = factory
        this._embedders.clear()
        return this

    def fakeEmbeddings(this, vectors: Any = None, dimensions: int = 64) -> FakeEmbedder:
        """Embed without a provider, the same way every time. Returns the fake, which records
        the texts it was given and has assertions: assertEmbedded(), assertEmbeddedCount()..."""
        this._fakeEmbedder = FakeEmbedder(vectors, dimensions)
        return this._fakeEmbedder

    # Vector stores ------------------------------------------------------------------------------

    def vectors(this) -> VectorStore:
        """The vector store set under `vectors` in config/ai.py: 'memory', 'sqlite' or 'pgvector'."""
        if this._vectors is None:
            settings = this.config("vectors", {}) or {}
            store = settings.get("store", "memory")
            if store == "memory":
                this._vectors = MemoryVectorStore()
            elif store == "sqlite":
                from venom_ai.vectors import SqliteVectorStore

                this._vectors = SqliteVectorStore(settings.get("path") or "storage/framework/ai/vectors.sqlite")
            elif store == "pgvector":
                from venom_ai.vectors import PgVectorStore

                this._vectors = PgVectorStore(settings.get("connection"))
            else:
                raise ConfigurationError(f"There is no vector store named '{store}'. Use 'memory', 'sqlite' or 'pgvector'.")
        return this._vectors

    def useVectors(this, store: VectorStore | None) -> AiManager:
        this._vectors = store
        return this

    # Sandbox ------------------------------------------------------------------------------------

    sandboxed: bool = False

    def sandbox(this, on: bool = True) -> AiManager:
        """In sandbox mode a tool marked writes=True is not run: it returns its sample instead.
        Everything else, the confirmation step included, works as usual. For demos and staging."""
        this.sandboxed = bool(on)
        return this

    # Events -------------------------------------------------------------------------------------

    def listen(this, listener: Callable[[str, dict[str, Any]], Any]) -> AiManager:
        """Be told what agents do: listener(name, details). Names: 'prompting', 'responded',
        'tool_calling', 'tool_called', 'retrying', 'failed_over'. For logs and cost tracking."""
        this._listeners.append(listener)
        return this

    def forgetListeners(this) -> AiManager:
        this._listeners.clear()
        return this

    def emit(this, name: str, details: dict[str, Any]) -> None:
        for listener in list(this._listeners):
            listener(name, details)

    # Shortcuts ----------------------------------------------------------------------------------

    def agent(this, instructions: str = "", tools: Any = (), **settings: Any) -> Any:
        """An agent without writing a class: Ai.agent('You are terse.', tools=[lookUp], model='...')."""
        from venom_ai.agent import Agent

        agent = Agent()
        agent.instructions = instructions
        agent.tools = list(tools)
        for name, value in settings.items():
            setattr(agent, name, value)
        return agent

    def text(this, prompt: str, **settings: Any) -> str:
        """One question, one answer, as text."""
        return this.agent(**settings).prompt(prompt).text

    def structured(this, prompt: str, schema: Any, **settings: Any) -> Any:
        """One question, answered in the shape of schema: a dataclass, a TypedDict or a JSON Schema."""
        return this.agent(schema=schema, **settings).prompt(prompt).data


Ai = AiManager()
