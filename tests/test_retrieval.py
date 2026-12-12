import pytest

from venom_ai import (
    Agent,
    AgentReranker,
    Ai,
    Document,
    GraphRetriever,
    LexicalReranker,
    MemoryVectorStore,
    ProviderError,
    Reranker,
    Retriever,
    ToolCall,
    VectorMatch,
    VectorQueryTool,
    vectorQueryTool,
)

HELP = """# Refunds

Refunds take five days and go back to the card you paid with.

# Shipping

Orders ship every weekday and arrive in two days.

# Accounts

Reset your password from the sign in page.
"""


@pytest.fixture
def articles():
    Ai.fakeEmbeddings()
    retriever = Retriever(MemoryVectorStore(), "articles", topK=2)
    retriever.add(Document.fromMarkdown(HELP, {"source": "help.md"}))
    return retriever


def test_documents_are_chunked_embedded_and_stored(articles):
    store = articles.store()
    assert store.describeIndex("articles") == {"dimensions": 64, "metric": "cosine", "count": 3}
    match = store.query("articles", Ai.embed("password"), topK=1)[0]
    assert match.metadata == {"source": "help.md", "heading": "Accounts", "headings": ["Accounts"], "chunk": 2,
                              "text": "# Accounts\n\nReset your password from the sign in page."}


def test_a_search_returns_the_closest_chunks(articles):
    matches = articles.search("How long do refunds take?")
    assert len(matches) == 2 and matches[0].metadata["heading"] == "Refunds" and matches[0].text.startswith("# Refunds")
    assert [match.metadata["heading"] for match in articles.search("When do orders ship?", topK=1)] == ["Shipping"]
    assert articles.search("   ") == []
    assert Retriever(MemoryVectorStore(), "empty").search("anything") == []


def test_texts_and_chunks_can_be_added_with_metadata_and_ids(articles):
    ids = articles.add(["Gift cards never expire.", "Gift cards cannot be refunded."], metadata={"source": "gifts"}, ids=["gift-1", "gift-2"])
    assert ids == ["gift-1", "gift-2"]
    found = articles.search("gift cards", filter={"source": "gifts"})
    assert {match.id for match in found} == {"gift-1", "gift-2"} and found[0].metadata["source"] == "gifts"
    with pytest.raises(ValueError, match="one id per chunk"):
        articles.add(["one", "two"], ids=["only-one"])
    with pytest.raises(TypeError, match="cannot be stored"):
        articles.add([42])
    assert articles.add([]) == [] and articles.add("  ") == []


def test_adding_the_same_text_twice_stores_it_once(articles):
    first = articles.add("Gift cards never expire.")
    second = articles.add("Gift cards never expire.")
    assert first == second and articles.store().describeIndex("articles")["count"] == 4
    assert articles.add("Gift cards never expire.", metadata={"source": "gifts"}) != first


def test_chunking_settings_are_passed_on_and_entries_are_forgotten(articles):
    retriever = Retriever(articles.store(), "long")
    ids = retriever.add(Document.fromText("One sentence. Two sentences. Three sentences.", {"source": "s"}), strategy="sentence", size=20)
    assert len(ids) == 3
    assert retriever.forget(filter={"source": "s"}) == 3 and retriever.search("sentence") == []
    assert Retriever(articles.store(), "never-made").forget(ids=["x"]) == 0


def test_a_retriever_with_a_filter_and_a_minimum_score(articles):
    articles.add("Refunds for gift cards are not possible.", metadata={"source": "gifts"})
    onlyHelp = Retriever(articles.store(), "articles", filter={"source": "help.md"})
    assert all(match.metadata["source"] == "help.md" for match in onlyHelp.search("refunds gift cards"))
    assert onlyHelp.search("refunds", filter={"heading": "Shipping"})[0].metadata["heading"] == "Shipping"
    strict = Retriever(articles.store(), "articles", minScore=0.99)
    assert strict.search("refunds") == []


def test_the_default_store_and_embedder_come_from_ai():
    fake = Ai.fakeEmbeddings()
    retriever = Retriever(index="notes")
    retriever.add("The office is closed on Sundays.")
    assert retriever.store() is Ai.vectors() and retriever.embedder() is fake
    assert retriever.search("office Sundays")[0].text == "The office is closed on Sundays."


def test_an_agent_searches_through_the_tool(articles):
    class HelpAgent(Agent):
        instructions = "Answer only from what searchHelp returns."
        tools = [articles.asTool(name="searchHelp", description="Search the help centre.")]

    fake = Ai.fake([ToolCall("1", "searchHelp", {"query": "how long do refunds take"}), "Refunds take five days."])
    response = HelpAgent().prompt("How long does a refund take?")
    assert response.text == "Refunds take five days."
    fake.assertToolResult("searchHelp", containing="Refunds take five days and go back to the card")
    sent = fake.requests[0].tools[0]
    assert sent.toolName() == "searchHelp" and sent.toolDescription() == "Search the help centre."
    assert sent.toolParameters() == {"type": "object", "properties": {"query": {
        "type": "string", "description": "What to look for, as a question or a few words."}}, "required": ["query"], "additionalProperties": False}
    result = response.toolResults[0].content
    assert '"score"' in result and '"heading": "Refunds"' in result and '"source": "help.md"' in result


def test_the_tool_says_when_nothing_was_found_and_can_take_a_filter(articles):
    tool = vectorQueryTool(articles.store(), "articles", topK=1, allowFilter=True, maxLength=12, minScore=0.2)
    assert isinstance(tool, VectorQueryTool) and tool.toolName() == "searchDocuments" and "filter" in tool.toolParameters()["properties"]
    assert tool.handle("refunds", filter={"heading": "Shipping"}) == "Nothing relevant was found."
    assert tool.handle("zebra giraffe") == "Nothing relevant was found."
    passages = tool.handle("refunds")
    assert passages[0]["text"] == "# Refunds\n\nR" and passages[0]["metadata"]["heading"] == "Refunds"
    plain = vectorQueryTool(articles.store(), "articles")
    assert "filter" not in plain.toolParameters()["properties"]
    assert plain.handle("shipping orders", filter={"heading": "Refunds"})[0]["metadata"]["heading"] == "Shipping"


def test_the_lexical_reranker_puts_the_match_with_the_question_s_words_first():
    matches = [VectorMatch("a", 0.80, {"text": "Shipping takes two days."}), VectorMatch("b", 0.78, {"text": "A refund takes five days."}),
               VectorMatch("c", 0.10, {"text": "Nothing about it."})]
    reranked = LexicalReranker(weight=0.6).rerank("refund", matches)
    assert [match.id for match in reranked] == ["b", "a", "c"] and reranked[0].score > 0.78
    assert [match.id for match in LexicalReranker(weight=0).rerank("refund", matches, topK=2)] == ["a", "b"]
    assert LexicalReranker().rerank("refund", []) == []


def test_a_retriever_reranks_a_wider_set_of_matches(articles):
    seen = []

    class Reversed(Reranker):
        def rerank(this, query, matches, topK=None):
            seen.append(len(matches))
            return list(reversed(matches))[:topK]

    plain = articles.search("refunds", topK=1)
    reranked = Retriever(articles.store(), "articles", topK=1, reranker=Reversed(), candidates=3).search("refunds")
    assert seen == [3] and len(reranked) == 1 and reranked[0].id != plain[0].id


def test_the_agent_reranker_asks_a_model_once_for_all_the_matches():
    matches = [VectorMatch("a", 0.9, {"text": "Shipping takes two days."}), VectorMatch("b", 0.5, {"text": "A refund takes five days."})]
    fake = Ai.fake([{"scores": [{"passage": 1, "relevance": 1}, {"passage": 2, "relevance": 10}]}])
    reranked = AgentReranker().rerank("How long is a refund?", matches)
    assert [match.id for match in reranked] == ["b", "a"]
    assert reranked[0].score == pytest.approx(0.3 * 0.5 + 0.7 * 1.0)
    fake.assertSentCount(1)
    fake.assertPrompted("Passage 2:\nA refund takes five days.")
    assert fake.requests[0].schema["required"] == ["scores"] and "relevance from 0 to 10" in fake.requests[0].instructions


def test_the_agent_reranker_takes_your_agent_and_survives_its_failure():
    class Judge(Agent):
        instructions = "You are a strict judge."
        model = "a-small-model"

    matches = [VectorMatch("a", 0.9, {"text": "One."}), VectorMatch("b", 0.5, {"text": "Two."})]
    fake = Ai.fake([{"scores": [{"passage": 2, "relevance": 9}]}])
    assert [match.id for match in AgentReranker(Judge, weight=1.0).rerank("q", matches, topK=1)] == ["b"]
    assert fake.requests[0].model == "a-small-model" and fake.requests[0].instructions == "You are a strict judge."
    assert Judge.schema is None

    failures = []
    Ai.listen(lambda name, details: failures.append(name) if name == "rerank_failed" else None)
    Ai.fake([ProviderError("down"), ProviderError("down"), ProviderError("down")])
    assert [match.id for match in AgentReranker(Judge()).rerank("q", matches)] == ["a", "b"]
    assert failures == ["rerank_failed"] and AgentReranker().rerank("q", []) == []


def test_a_graph_search_lifts_chunks_that_are_linked_to_other_matches():
    vectors = {"question": [1.0, 0.0, 0.0], "lone": [0.9, 0.0, 0.436], "hub": [0.8, 0.6, 0.0], "near hub": [0.75, 0.66, 0.0],
               "also near hub": [0.7, 0.714, 0.0], "far": [0.0, 0.0, 1.0]}
    Ai.fakeEmbeddings(vectors, dimensions=3)
    store = MemoryVectorStore()
    plain = Retriever(store, "notes", topK=3)
    plain.add([text for text in vectors if text != "question"])
    assert [match.text for match in plain.search("question")] == ["lone", "hub", "near hub"]
    graph = GraphRetriever(store, "notes", threshold=0.95, topK=3)
    assert [match.text for match in graph.search("question")] == ["hub", "near hub", "also near hub"]
    assert all(match.vector is None for match in graph.search("question"))
    assert [match.text for match in GraphRetriever(store, "notes", topK=1, filter={"text": "far"}).search("question")] == ["far"]
    assert isinstance(graph.asTool(), VectorQueryTool)
