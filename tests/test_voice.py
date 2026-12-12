"""Voice: speaking and listening through a fake and through the real OpenAI SDK (answered from
here, never over the network), audio from files and uploads, and agents that answer aloud."""

import json

import pytest

from venom_ai import Agent, Ai, ToolCall, tool
from venom_ai.exceptions import ConfigurationError, StrayRequest
from venom_ai.voice import Audio, FakeVoice, OpenAiVoice, Voice


@pytest.fixture(autouse=True)
def cleanVoice():
    Voice.restore()
    yield
    Voice.restore()


@tool
def lookUpOrder(orderNumber: str) -> dict:
    """Look up an order."""
    return {"number": orderNumber, "status": "shipped"}


class SupportAgent(Agent):
    instructions = "You help with orders."
    tools = [lookUpOrder]
    speaker = "coral"


def test_the_fake_speaks_and_listens_and_records_both():
    voice = Voice.fake(["Where is order 7?"])
    audio = Voice.speak("Hello there.")
    assert audio.data == b"speech:Hello there." and audio.mediaType == "audio/mpeg"
    assert Voice.listen(b"\x00\x01") == "Where is order 7?"
    # With nothing scripted, the fake hears what it spoke itself
    assert Voice.listen(Voice.speak("Round trip.")) == "Round trip."
    voice.assertSpoke("Hello")
    voice.assertListened(2)


def test_an_agent_answers_a_recording_aloud():
    voice = Voice.fake(["Where is order 7?"])
    Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "7"}), "Order 7 has shipped."])
    response = SupportAgent().answerAloud(b"recorded speech")
    assert response.heard == "Where is order 7?" and response.text == "Order 7 has shipped."
    assert response.audio.data == b"speech:Order 7 has shipped."
    voice.assertSpoke("Order 7 has shipped.")
    payload = response.toDict()
    assert payload["audio"].startswith("data:audio/mpeg;base64,") and payload["heard"] == "Where is order 7?"


def test_an_answer_given_in_text_has_no_sound_in_its_json():
    Ai.fake(["Hi."])
    assert "audio" not in SupportAgent().prompt("Hello").toDict()


def test_an_agent_with_its_own_voice_uses_it():
    own = FakeVoice()

    class Speaking(Agent):
        voice = own

    Ai.fake(["Spoken by my own voice."])
    response = Speaking().answerAloud("Say something")
    assert response.audio.data == b"speech:Spoken by my own voice." and own.spoken == ["Spoken by my own voice."]


def test_a_real_voice_is_never_reached_from_a_test_that_did_not_fake_it():
    with pytest.raises(StrayRequest, match="Voice.fake"):
        Voice.speak("Hello")


def test_audio_comes_from_bytes_files_and_uploads(tmp_path):
    path = tmp_path / "note.wav"
    path.write_bytes(b"RIFF....")
    fromFile = Audio.of(path)
    assert fromFile.mediaType == "audio/wav" and fromFile.fileName() == "note.wav"

    class Upload:
        filename = "voice-note.webm"
        content_type = "audio/webm"

        def read(this):
            return b"webm-bytes"

    fromUpload = Audio.of(Upload())
    assert fromUpload.data == b"webm-bytes" and fromUpload.mediaType == "audio/webm" and fromUpload.extension == "webm"
    assert Audio.of(b"raw").mediaType == "audio/mpeg"
    saved = Audio(b"abc", "audio/mpeg").save(tmp_path / "out" / "reply.mp3")
    assert saved.read_bytes() == b"abc"
    with pytest.raises(TypeError):
        Audio.of(12)
    with pytest.raises(ValueError):
        Audio.of(tmp_path / "missing.mp3")


def test_an_audio_answer_is_sent_as_sound_from_a_controller():
    pytest.importorskip("starlette")
    response = Audio(b"mp3-bytes", "audio/mpeg").toResponse()
    assert response.body == b"mp3-bytes" and response.media_type == "audio/mpeg"


def test_voices_come_from_config():
    Ai.preventStrayRequests(False)
    Ai.configure({"voice": {"default": "studio", "drivers": {"studio": {"driver": "openai", "key": "k", "speaker": "verse"}}}})
    assert isinstance(Voice.voice(), OpenAiVoice) and Voice.voice().config["speaker"] == "verse"
    with pytest.raises(ConfigurationError, match="No voice named 'nope'"):
        Voice.voice("nope")
    Voice.extend("custom", lambda settings: FakeVoice())
    Ai.configure({"voice": {"drivers": {"mine": {"driver": "custom"}}}})
    assert isinstance(Voice.voice("mine"), FakeVoice)


# The OpenAI driver against the real SDK -------------------------------------------------------

def openAiVoice(answers, seen):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    waiting = list(answers)

    def handle(request):
        seen.append({"url": str(request.url), "body": request.content, "type": request.headers.get("content-type", "")})
        body, contentType = waiting.pop(0)
        return httpx.Response(200, content=body, headers={"content-type": contentType})

    client = openai.OpenAI(api_key="test-key", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    return OpenAiVoice({"speaker": "alloy", "instructions": "Calm and friendly.", "language": "en"}, client=client)


def test_the_openai_voice_speaks_through_the_speech_api():
    seen = []
    voice = openAiVoice([(b"ID3-mp3-bytes", "audio/mpeg")], seen)
    audio = voice.speak("Your order has shipped.", "coral", format="wav")
    assert audio.data == b"ID3-mp3-bytes" and audio.mediaType == "audio/wav"
    sent = json.loads(seen[0]["body"])
    assert seen[0]["url"].endswith("/audio/speech")
    assert sent == {"model": "gpt-4o-mini-tts", "voice": "coral", "input": "Your order has shipped.",
                    "response_format": "wav", "instructions": "Calm and friendly."}


def test_the_openai_voice_listens_through_the_transcription_api():
    seen = []
    voice = openAiVoice([(json.dumps({"text": "Where is order 7?"}).encode(), "application/json")], seen)
    assert voice.listen(Audio(b"webm-bytes", "audio/webm", "note.webm")) == "Where is order 7?"
    assert seen[0]["url"].endswith("/audio/transcriptions") and seen[0]["type"].startswith("multipart/form-data")
    assert b"gpt-4o-mini-transcribe" in seen[0]["body"] and b"webm-bytes" in seen[0]["body"]
    assert b'filename="note.webm"' in seen[0]["body"] and b'name="language"' in seen[0]["body"]
