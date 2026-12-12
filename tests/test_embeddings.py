import json
from types import SimpleNamespace

import pytest

from venom_ai import Ai, ConfigurationError, Embedder, FakeEmbedder, OpenAiEmbedder, StrayRequest, cosineSimilarity
from venom_ai.embeddings import normalize, wordVector


def test_the_fake_gives_the_same_vector_for_the_same_text_every_time():
    fake = Ai.fakeEmbeddings()
    first, second = Ai.embed("How do refunds work?"), Ai.embed("How do refunds work?")
    assert first == second and len(first) == 64
    assert abs(sum(number * number for number in first) - 1) < 1e-9
    fake.assertEmbeddedCount(2)
    fake.assertEmbedded("refunds")


def test_texts_that_share_words_are_closer_than_texts_that_do_not():
    Ai.fakeEmbeddings()
    question, about, unrelated = Ai.embed(["refund for a late order", "our refund policy for orders", "the weather in Lagos today"])
    assert cosineSimilarity(question, about) > cosineSimilarity(question, unrelated)
    assert cosineSimilarity(wordVector("refunds"), wordVector("refund")) == pytest.approx(1.0)


def test_one_text_gives_a_vector_and_a_list_gives_a_list():
    Ai.fakeEmbeddings(dimensions=8)
    assert len(Ai.embed("one")) == 8
    vectors = Ai.embed(["one", "two", "three"])
    assert len(vectors) == 3 and all(len(vector) == 8 for vector in vectors)
    assert Ai.embed([]) == []


def test_the_fake_can_be_told_the_numbers():
    fake = Ai.fakeEmbeddings({"cat": [1, 0], "dog": [0, 1]}, dimensions=2)
    assert Ai.embed("cat") == [1.0, 0.0] and Ai.embed(["dog"]) == [[0.0, 1.0]]
    assert len(Ai.embed("bird")) == 2
    Ai.fakeEmbeddings(lambda text: [float(len(text))])
    assert Ai.embed("four") == [4.0]
    assert fake.texts == ["cat", "dog", "bird"]


def test_nothing_embedded_is_asserted():
    fake = Ai.fakeEmbeddings()
    fake.assertNothingEmbedded()
    Ai.embed("something")
    with pytest.raises(AssertionError):
        fake.assertNothingEmbedded()
    with pytest.raises(AssertionError):
        fake.assertEmbedded("nothing like it")


def test_a_real_embedding_provider_is_never_reached_in_a_test_without_the_fake():
    with pytest.raises(StrayRequest, match="fakeEmbeddings"):
        Ai.embed("hello")
    with pytest.raises(StrayRequest):
        Ai.embed("hello", embedder=OpenAiEmbedder({"model": "an-embedding-model"}))


def test_restore_takes_the_fake_away():
    Ai.fakeEmbeddings()
    Ai.restore()
    Ai.preventStrayRequests()
    with pytest.raises(StrayRequest):
        Ai.embed("hello")


def test_the_embedding_provider_is_configured_apart_from_the_chat_provider():
    Ai.preventStrayRequests(False)
    Ai.configure({"default": "anthropic", "providers": {"anthropic": {"driver": "anthropic"}},
                  "embeddings": {"default": "search", "providers": {
                      "search": {"driver": "openai", "model": "an-embedding-model", "key": "test-key"},
                      "local": {"driver": "fake", "dimensions": 12}}}})
    assert isinstance(Ai.embedder(), OpenAiEmbedder) and Ai.embedder().defaultModel() == "an-embedding-model"
    assert Ai.embedder() is Ai.embedder("search")
    assert len(Ai.embed("hello", embedder="local")) == 12
    with pytest.raises(ConfigurationError, match="No embedding provider named 'missing'"):
        Ai.embedder("missing")


def test_a_config_file_without_an_embeddings_section_uses_the_defaults():
    Ai.preventStrayRequests(False)
    assert Ai.config("embeddings") is None
    embedder = Ai.embedder()
    assert isinstance(embedder, OpenAiEmbedder) and embedder.defaultModel()


def test_an_embedding_driver_of_your_own():
    class Lengths(Embedder):
        name = "lengths"

        def embed(this, texts, model=None):
            return [[float(len(text)), float(this.config["scale"])] for text in texts]

    Ai.preventStrayRequests(False)
    Ai.configure({"embeddings": {"default": "mine", "providers": {"mine": {"driver": "lengths", "scale": 3}}}})
    Ai.extendEmbeddings("lengths", lambda config: Lengths(config))
    seen = []
    Ai.listen(lambda name, details: seen.append((name, details["count"])) if name == "embedded" else None)
    assert Ai.embed(["ab", "abcd"]) == [[2.0, 3.0], [4.0, 3.0]]
    assert seen == [("embedded", 2)]
    Ai.configure({"embeddings": {"default": "mine", "providers": {"mine": {"driver": "unknown"}}}})
    with pytest.raises(ConfigurationError, match="no embedding driver"):
        Ai.embedder()


def test_an_embedder_that_returns_the_wrong_number_of_vectors_is_reported():
    class Short(Embedder):
        name = "short"

        def embed(this, texts, model=None):
            return [[1.0]]

    Ai.preventStrayRequests(False)
    with pytest.raises(ValueError, match="1 vectors for 2 texts"):
        Ai.embed(["a", "b"], embedder=Short())


def test_an_embedder_made_by_hand_is_replaced_by_the_fake_in_a_test():
    fake = Ai.fakeEmbeddings()
    Ai.embed("hello", embedder=OpenAiEmbedder({"model": "an-embedding-model"}))
    fake.assertEmbedded("hello")
    own = FakeEmbedder(dimensions=4)
    assert len(Ai.embed("hello", embedder=own)) == 4 and own.texts == ["hello"]


class RecordingClient:
    """Stands where OpenAI's client would be and answers out of order, as the API may."""

    def __init__(this):
        this.calls = []
        this.embeddings = this

    def create(this, **arguments):
        this.calls.append(arguments)
        data = [SimpleNamespace(index=position, embedding=[float(len(text)), 1]) for position, text in enumerate(arguments["input"])]
        return SimpleNamespace(data=list(reversed(data)), usage=SimpleNamespace(prompt_tokens=3 * len(data)))


def test_the_openai_embedder_sends_batches_and_keeps_the_order():
    client = RecordingClient()
    embedder = OpenAiEmbedder({"model": "an-embedding-model", "batch": 2, "dimensions": 2}, client=client)
    vectors = embedder.embed(["a", "bb", "ccc"])
    assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert [call["input"] for call in client.calls] == [["a", "bb"], ["ccc"]]
    assert client.calls[0] == {"model": "an-embedding-model", "input": ["a", "bb"], "encoding_format": "float", "dimensions": 2}
    assert embedder.lastTokens == 9
    assert embedder.embed(["a"], model="another-model") and client.calls[-1]["model"] == "another-model"


def test_the_openai_embedder_needs_a_model():
    with pytest.raises(ConfigurationError, match="No embedding model"):
        OpenAiEmbedder({}, client=RecordingClient()).embed(["a"])


def test_the_openai_embedder_against_the_real_sdk():
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    seen = []

    def handle(request):
        seen.append((request.url.path, json.loads(request.content)))
        body = {"object": "list", "model": "an-embedding-model", "usage": {"prompt_tokens": 5, "total_tokens": 5},
                "data": [{"object": "embedding", "index": 0, "embedding": [0.25, 0.5]},
                         {"object": "embedding", "index": 1, "embedding": [0.75, 1.0]}]}
        return httpx.Response(200, json=body)

    client = openai.OpenAI(api_key="test-key", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    embedder = OpenAiEmbedder({"model": "an-embedding-model"}, client=client)
    assert embedder.embed(["first", "second"]) == [[0.25, 0.5], [0.75, 1.0]] and embedder.lastTokens == 5
    path, body = seen[0]
    assert path.endswith("/embeddings") and body["input"] == ["first", "second"] and body["encoding_format"] == "float"


def test_an_openai_failure_becomes_a_provider_error():
    httpx = pytest.importorskip("httpx")
    openai = pytest.importorskip("openai")
    from venom_ai import ProviderError, RateLimited

    def handle(request):
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    client = openai.OpenAI(api_key="test-key", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handle)))
    with pytest.raises(RateLimited) as raised:
        OpenAiEmbedder({"model": "an-embedding-model"}, client=client).embed(["first"])
    assert isinstance(raised.value, ProviderError) and raised.value.retryable


def test_helpers():
    assert normalize([3.0, 4.0]) == [0.6, 0.8] and normalize([0.0, 0.0]) == [0.0, 0.0]
    assert cosineSimilarity([1, 0], [0, 1]) == 0 and cosineSimilarity([1, 1], [2, 2]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cosineSimilarity([1], [1, 2])
