"""Voice: turn text into speech and speech into text, and let an agent answer out loud.

    from venom_ai import Voice

    audio = Voice.speak('Your order has shipped.')          # an Audio: bytes and a media type
    audio.save('storage/app/reply.mp3')
    text = Voice.listen(request.file('recording'))           # what was said, as text

    response = SupportAgent().answerAloud(Voice.listen(upload))
    response.text, response.audio

In config/ai.py:

    'voice': {'default': 'openai', 'drivers': {
        'openai': {'driver': 'openai', 'key': env('OPENAI_API_KEY'), 'speaker': 'alloy'},
    }},

In a test, Voice.fake() answers from a script and records what was asked. It never calls a
real service.
"""

from __future__ import annotations

import base64
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from venom_ai.exceptions import ConfigurationError
from venom_ai.manager import Ai

# What each format the OpenAI speech API writes is served as
MEDIA_TYPES = {"mp3": "audio/mpeg", "opus": "audio/ogg", "aac": "audio/aac", "flac": "audio/flac", "wav": "audio/wav",
               "pcm": "audio/pcm", "webm": "audio/webm", "m4a": "audio/mp4", "mp4": "audio/mp4", "ogg": "audio/ogg",
               "mpeg": "audio/mpeg", "mpga": "audio/mpeg"}
EXTENSIONS = {"audio/mpeg": "mp3", "audio/ogg": "ogg", "audio/aac": "aac", "audio/flac": "flac", "audio/wav": "wav",
              "audio/x-wav": "wav", "audio/pcm": "pcm", "audio/webm": "webm", "audio/mp4": "m4a"}


@dataclass
class Audio:
    """A piece of sound: its bytes and what kind of file they are."""

    data: bytes
    mediaType: str = "audio/mpeg"
    name: str = ""

    def __len__(this) -> int:
        return len(this.data)

    @property
    def extension(this) -> str:
        return EXTENSIONS.get(this.mediaType, "bin")

    def fileName(this) -> str:
        return this.name or f"audio.{this.extension}"

    def save(this, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(this.data)
        return target

    def base64(this) -> str:
        return base64.b64encode(this.data).decode("ascii")

    def dataUrl(this) -> str:
        """For an <audio src="..."> in a page, or a JSON answer."""
        return f"data:{this.mediaType};base64,{this.base64()}"

    def toResponse(this) -> Any:
        """Returned from a Venom controller, the sound is sent as it is."""
        from starlette.responses import Response

        return Response(this.data, media_type=this.mediaType)

    @classmethod
    def of(cls, value: Any, mediaType: str | None = None) -> Audio:
        """An Audio from bytes, a file path, an upload, or an Audio."""
        if isinstance(value, Audio):
            return value
        if isinstance(value, (bytes, bytearray)):
            return cls(bytes(value), mediaType or "audio/mpeg")
        if isinstance(value, (str, Path)):
            path = Path(value)
            if not path.is_file():
                raise ValueError(f"There is no audio file at {path}.")
            return cls(path.read_bytes(), mediaType or MEDIA_TYPES.get(path.suffix.lstrip(".").lower(), "audio/mpeg"), path.name)
        # An upload: Venom's UploadedFile, Starlette's, or anything with read() or content
        name = str(getattr(value, "filename", None) or getattr(value, "name", None) or getattr(value, "originalName", None) or "")
        typed = getattr(value, "contentType", None) or getattr(value, "content_type", None) or getattr(value, "mimeType", None)
        content = getattr(value, "content", None)
        if callable(getattr(value, "read", None)):
            content = value.read()
        elif callable(content):
            content = content()
        if isinstance(content, (bytes, bytearray)):
            kind = mediaType or typed or MEDIA_TYPES.get(Path(name).suffix.lstrip(".").lower(), "audio/mpeg")
            return cls(bytes(content), str(kind), Path(name).name)
        raise TypeError(f"{value!r} is not audio. Pass bytes, a file path or an uploaded file.")


class VoiceProvider:
    """A speech service. A driver writes speak() and listen()."""

    name = ""

    def __init__(this, config: dict[str, Any] | None = None) -> None:
        this.config = dict(config or {})

    def speak(this, text: str, speaker: str | None = None, **options: Any) -> Audio:
        raise NotImplementedError(f"The {this.name or type(this).__name__} voice cannot speak.")

    def listen(this, audio: Any, **options: Any) -> str:
        raise NotImplementedError(f"The {this.name or type(this).__name__} voice cannot listen.")


class OpenAiVoice(VoiceProvider):
    """OpenAI's speech and transcription APIs, through its official SDK: pip install venom-ai[openai].

    config keys: key, base_url, organization, timeout, speaker (the voice, 'alloy' by default),
    speech_model ('gpt-4o-mini-tts'), listening_model ('gpt-4o-mini-transcribe'), format ('mp3'),
    instructions (how to speak: 'Calm and friendly.'), language (a hint for listening, as 'en')."""

    name = "openai"

    def __init__(this, config: dict[str, Any] | None = None, client: Any = None) -> None:
        super().__init__(config)
        this._client = client

    def client(this) -> Any:
        if this._client is None:
            from venom_ai.providers.openai import OpenAiProvider

            # The same settings as the chat driver: key, base_url, organization, timeout
            this._client = OpenAiProvider(this.config).client()
        return this._client

    def speak(this, text: str, speaker: str | None = None, **options: Any) -> Audio:
        audioFormat = str(options.pop("format", None) or this.config.get("format") or "mp3")
        arguments: dict[str, Any] = {"model": this.config.get("speech_model") or "gpt-4o-mini-tts",
                                     "voice": speaker or this.config.get("speaker") or "alloy",
                                     "input": text, "response_format": audioFormat}
        if this.config.get("instructions"):
            arguments["instructions"] = this.config["instructions"]
        arguments.update(options)
        try:
            answer = this.client().audio.speech.create(**arguments)
        except Exception as error:
            raise this.translate(error) from error
        data = answer.read() if callable(getattr(answer, "read", None)) else getattr(answer, "content", answer)
        return Audio(bytes(data), MEDIA_TYPES.get(audioFormat, "application/octet-stream"))

    def listen(this, audio: Any, **options: Any) -> str:
        sound = Audio.of(audio)
        arguments: dict[str, Any] = {"model": this.config.get("listening_model") or "gpt-4o-mini-transcribe",
                                     "file": (sound.fileName(), sound.data, sound.mediaType)}
        if this.config.get("language"):
            arguments["language"] = this.config["language"]
        arguments.update(options)
        try:
            answer = this.client().audio.transcriptions.create(**arguments)
        except Exception as error:
            raise this.translate(error) from error
        return answer if isinstance(answer, str) else str(getattr(answer, "text", "") or "")

    def translate(this, error: Exception) -> Exception:
        from venom_ai.providers.openai import OpenAiProvider

        return OpenAiProvider(this.config).translate(error)


class FakeVoice(VoiceProvider):
    """Speaks and listens from a script, for tests. What it said is b'speech:' plus the text;
    what it heard comes from `heard` (a list, used in order, or a function of the Audio)."""

    name = "fake"

    def __init__(this, heard: Any = None) -> None:
        super().__init__({})
        this.heard = heard if callable(heard) else list(heard or [])
        this.spoken: list[str] = []
        this.listened: list[Audio] = []

    def speak(this, text: str, speaker: str | None = None, **options: Any) -> Audio:
        this.spoken.append(text)
        return Audio(b"speech:" + text.encode("utf-8"), "audio/mpeg")

    def listen(this, audio: Any, **options: Any) -> str:
        sound = Audio.of(audio)
        this.listened.append(sound)
        if callable(this.heard):
            return str(this.heard(sound))
        if this.heard:
            return str(this.heard.pop(0))
        return sound.data.decode("utf-8", "replace").removeprefix("speech:")

    def assertSpoke(this, text: str) -> None:
        assert any(text in spoken for spoken in this.spoken), f"Nothing spoken contained {text!r}. Spoken: {this.spoken!r}"

    def assertNothingSpoken(this) -> None:
        assert not this.spoken, f"{len(this.spoken)} text(s) were spoken, none were expected."

    def assertListened(this, count: int | None = None) -> None:
        assert this.listened if count is None else len(this.listened) == count, \
            f"Listened {len(this.listened)} time(s)" + ("" if count is None else f", {count} expected") + "."


class VoiceManager:
    """The voices of config/ai.py by name. Use the shared instance, Voice."""

    def __init__(this) -> None:
        this._voices: dict[str, VoiceProvider] = {}
        this._drivers: dict[str, Callable[[dict[str, Any]], VoiceProvider]] = {}
        this._fake: FakeVoice | None = None
        this._lock = threading.Lock()

    def voice(this, name: str | None = None) -> VoiceProvider:
        if this._fake is not None:
            return this._fake
        name = name or Ai.config("voice.default", "openai") or "openai"
        with this._lock:
            if name not in this._voices:
                if getattr(Ai, "_preventStray", False):
                    from venom_ai.exceptions import StrayRequest

                    raise StrayRequest(f"The '{name}' voice was about to be used. Call Voice.fake() in this test.")
                this._voices[name] = this.make(name)
            return this._voices[name]

    def make(this, name: str) -> VoiceProvider:
        settings = Ai.config(f"voice.drivers.{name}")
        if settings is None and name == "openai":
            # No voice config: the OpenAI chat provider's key and address are used
            settings = {"driver": "openai", **{key: value for key, value in (Ai.config("providers.openai") or {}).items()
                                               if key in ("key", "base_url", "organization", "timeout")}}
        if settings is None:
            raise ConfigurationError(f"No voice named '{name}' is configured. Add it under 'voice.drivers' in config/ai.py.")
        driver = settings.get("driver", name)
        if driver in this._drivers:
            return this._drivers[driver](settings)
        if driver == "openai":
            return OpenAiVoice(settings)
        raise ConfigurationError(f"There is no voice driver named '{driver}'. Use 'openai', or add one with Voice.extend().")

    def extend(this, driver: str, factory: Callable[[dict[str, Any]], VoiceProvider]) -> VoiceManager:
        this._drivers[driver] = factory
        this._voices.clear()
        return this

    def use(this, name: str, voice: VoiceProvider) -> VoiceManager:
        """Give a voice by hand, under a name."""
        this._voices[name] = voice
        return this

    def speak(this, text: str, speaker: str | None = None, voice: str | None = None, **options: Any) -> Audio:
        return this.voice(voice).speak(text, speaker, **options)

    def listen(this, audio: Any, voice: str | None = None, **options: Any) -> str:
        return this.voice(voice).listen(audio, **options)

    def fake(this, heard: Any = None) -> FakeVoice:
        this._fake = FakeVoice(heard)
        return this._fake

    def restore(this) -> VoiceManager:
        this._fake = None
        this._voices.clear()
        return this


Voice = VoiceManager()
