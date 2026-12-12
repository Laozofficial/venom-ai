"""Any server that speaks OpenAI's Chat Completions API: Groq, Mistral, OpenRouter, Ollama,
DeepSeek, Together, Fireworks, xAI, a local model server, and the rest.

    'groq': {'driver': 'groq', 'key': env('GROQ_API_KEY'), 'model': 'llama-3.3-70b-versatile'},
    'local': {'driver': 'openai-compatible', 'base_url': 'http://localhost:8080/v1', 'model': 'my-model'},

It is the OpenAI driver pointed at another address, so it needs the same package:
pip install venom-ai[openai]. The few places where these servers differ from OpenAI are settings.
"""

from __future__ import annotations

import os
from typing import Any

from venom_ai.exceptions import ConfigurationError
from venom_ai.messages import ProviderRequest
from venom_ai.providers.openai import OpenAiProvider

# Well-known servers, so a config entry needs only a driver name and a key.
# env is where the key is read from when the config gives none.
PRESETS: dict[str, dict[str, Any]] = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "env": "GROQ_API_KEY"},
    "mistral": {"base_url": "https://api.mistral.ai/v1", "env": "MISTRAL_API_KEY", "stream_usage": False},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "env": "OPENROUTER_API_KEY"},
    "ollama": {"base_url": "http://localhost:11434/v1", "env": "OLLAMA_API_KEY", "key": "ollama"},
    "deepseek": {"base_url": "https://api.deepseek.com", "env": "DEEPSEEK_API_KEY"},
    "together": {"base_url": "https://api.together.xyz/v1", "env": "TOGETHER_API_KEY"},
    "fireworks": {"base_url": "https://api.fireworks.ai/inference/v1", "env": "FIREWORKS_API_KEY"},
    "xai": {"base_url": "https://api.x.ai/v1", "env": "XAI_API_KEY"},
}


def presetSettings(name: str) -> dict[str, Any] | None:
    """The settings of a well-known server read from the environment, for a provider that is
    named (as in 'groq/llama-3.3-70b-versatile') but not in config/ai.py."""
    if name not in PRESETS:
        return None
    return {"driver": name, "key": os.environ.get(PRESETS[name]["env"]), "model": os.environ.get(f"{name.upper()}_MODEL"),
            "base_url": os.environ.get(f"{name.upper()}_BASE_URL")}


class OpenAiCompatibleProvider(OpenAiProvider):
    """config keys: base_url, key, model, timeout, max_retries, max_tokens, and:

    name: what the provider is called in responses and errors (the driver's name by default).
    max_tokens_field: 'max_tokens' (the default, known to every such server) or 'max_completion_tokens'.
    structured: how a schema is asked for: 'json_schema' (the default), 'json_object' for a
        server that only knows JSON mode, or 'none' to leave it to the instructions.
    stream_usage: False for a server that rejects the option asking for token counts in a stream.
    """

    name = "openai-compatible"

    def __init__(this, config: dict[str, Any] | None = None, client: Any = None) -> None:
        config = dict(config or {})
        preset = PRESETS.get(str(config.get("driver") or ""), {})
        if not config.get("base_url"):
            config["base_url"] = preset.get("base_url")
        if "stream_usage" not in config and "stream_usage" in preset:
            config["stream_usage"] = preset["stream_usage"]
        # The key: the config's, else the server's usual environment variable. OpenAI's package
        # insists on one, and a local server ignores it, so there is always something to send.
        config["key"] = config.get("key") or os.environ.get(preset.get("env", "")) or preset.get("key") or "not-needed"
        super().__init__(config, client)
        this.name = str(config.get("name") or (config["driver"] if config.get("driver") in PRESETS else "") or "openai-compatible")
        if client is None and not this.config.get("base_url"):
            raise ConfigurationError(f"The '{this.name}' provider needs a base_url: the address of the server, ending in /v1 on most of them.")

    def defaultModel(this) -> str:
        model = this.config.get("model")
        if not model:
            raise ConfigurationError(f"No model is set for the '{this.name}' provider. Set 'model' in config/ai.py, "
                                     f"or name it on the agent: model = '{this.name}/the-model-name'.")
        return str(model)

    def arguments(this, request: ProviderRequest) -> dict[str, Any]:
        arguments = super().arguments(request)
        field = str(this.config.get("max_tokens_field") or "max_tokens")
        if "max_completion_tokens" in arguments and field != "max_completion_tokens" and "max_completion_tokens" not in request.options:
            arguments[field] = arguments.pop("max_completion_tokens")
        structured = str(this.config.get("structured") or "json_schema")
        if request.schema and structured != "json_schema" and "response_format" not in request.options:
            if structured == "json_object":
                arguments["response_format"] = {"type": "json_object"}
            else:
                arguments.pop("response_format", None)
        return arguments

    def streamArguments(this, request: ProviderRequest) -> dict[str, Any]:
        arguments = super().streamArguments(request)
        if not this.config.get("stream_usage", True):
            arguments.pop("stream_options", None)
        return arguments

    def translate(this, error: Exception) -> Exception:
        translated = super().translate(error)
        if translated is not error and translated.args:
            # The parent's messages say "OpenAI"; this is another server
            words = str(translated.args[0]).replace("Check OPENAI_API_KEY in your .env file.", "Check its key in your .env file.")
            translated.args = (words.replace("OpenAI", f"The '{this.name}' provider"), *translated.args[1:])
            if hasattr(translated, "provider"):
                translated.provider = this.name
        return translated
