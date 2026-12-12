import json

import pytest

from venom_ai import Chunk, Document, estimateTokens

HANDBOOK = """# Handbook

Welcome to the shop.

## Refunds

Refunds take five days. They go back to the card you paid with.

### Late refunds

Write to support when a refund is late.

## Shipping

We ship every weekday.

```shell
# this is a comment in code, not a heading
venom ship
```
"""


def test_a_document_keeps_its_text_and_metadata():
    document = Document.fromText("Hello there.", {"source": "greeting.txt"})
    assert document.text == "Hello there." and document.kind == "text" and document.metadata == {"source": "greeting.txt"}
    chunks = document.chunk()
    assert chunks == [Chunk("Hello there.", {"source": "greeting.txt", "chunk": 0})]
    assert str(chunks[0]) == "Hello there." and chunks[0].toDict()["metadata"]["chunk"] == 0
    assert Document.fromText("   ").chunk() == []


def test_recursive_chunks_fit_the_size_and_break_on_paragraphs_first():
    paragraphs = ["First paragraph, about refunds.", "Second paragraph, about shipping.", "Third paragraph, about returns."]
    chunks = Document.fromText("\n\n".join(paragraphs), {"source": "faq"}).chunk(strategy="recursive", size=70)
    assert [chunk.text for chunk in chunks] == [paragraphs[0] + "\n\n" + paragraphs[1], paragraphs[2]]
    assert [chunk.metadata for chunk in chunks] == [{"source": "faq", "chunk": 0}, {"source": "faq", "chunk": 1}]


def test_recursive_chunks_cut_a_long_paragraph_into_sentences_then_words():
    text = "One sentence here. Another sentence there. " + "word " * 40
    chunks = Document.fromText(text).chunk(size=30)
    assert all(len(chunk.text) <= 30 for chunk in chunks)
    assert chunks[0].text == "One sentence here." and chunks[1].text == "Another sentence there. word"
    assert "".join(chunk.text for chunk in chunks).replace(" ", "") == text.replace(" ", "")
    unbroken = Document.fromText("x" * 95).chunk(size=40)
    assert [len(chunk.text) for chunk in unbroken] == [40, 40, 15]


def test_overlap_repeats_the_end_of_a_chunk_at_the_start_of_the_next():
    text = " ".join(f"word{number}" for number in range(30))
    plain = Document.fromText(text).chunk(size=50)
    overlapping = Document.fromText(text).chunk(size=50, overlap=15)
    assert len(overlapping) > len(plain)
    for earlier, later in zip(overlapping, overlapping[1:]):
        assert earlier.text.split()[-1] in later.text.split()[:3]
        assert len(later.text) <= 50
    for earlier, later in zip(plain, plain[1:]):
        assert earlier.text.split()[-1] not in later.text.split()


def test_character_chunks_split_on_one_separator():
    text = "alpha|beta|gamma|delta"
    chunks = Document.fromText(text).chunk(strategy="character", size=11, separator="|")
    assert [chunk.text for chunk in chunks] == ["alpha|beta|", "gamma|delta"]
    long = Document.fromText("a" * 25 + "|b").chunk(strategy="character", size=10, separator="|")
    assert [chunk.text for chunk in long] == ["a" * 10, "a" * 10, "aaaaa|b"]


def test_sentence_chunks_never_cut_a_sentence_that_fits():
    text = 'Refunds take five days. Is that too long? Write to us! "We answer quickly." Thanks.'
    chunks = Document.fromText(text).chunk(strategy="sentence", size=45)
    assert [chunk.text for chunk in chunks] == ["Refunds take five days. Is that too long?", 'Write to us! "We answer quickly." Thanks.']
    overlapping = Document.fromText(text).chunk(strategy="sentence", size=45, overlap=20)
    assert overlapping[1].text.startswith("Is that too long?")


def test_token_chunks_are_measured_in_estimated_tokens():
    assert estimateTokens("") == 0 and estimateTokens("abcd") == 1 and estimateTokens("abcde") == 2
    text = " ".join(["token"] * 100)
    chunks = Document.fromText(text).chunk(strategy="token", size=20)
    assert all(estimateTokens(chunk.text) <= 20 for chunk in chunks) and len(chunks) > 5
    assert sum(len(chunk.text.split()) for chunk in chunks) == 100
    overlapping = Document.fromText(text).chunk(strategy="token", size=20, overlap=6)
    assert sum(len(chunk.text.split()) for chunk in overlapping) > 100
    assert all(len(chunk.text) <= 40 for chunk in Document.fromText("h" * 100).chunk(strategy="token", size=10))


def test_markdown_is_cut_by_heading_and_each_chunk_knows_its_headings():
    chunks = Document.fromMarkdown(HANDBOOK, {"source": "handbook.md"}).chunk()
    assert [chunk.metadata.get("heading") for chunk in chunks] == ["Handbook", "Refunds", "Late refunds", "Shipping"]
    assert chunks[2].metadata == {"source": "handbook.md", "heading": "Late refunds",
                                  "headings": ["Handbook", "Refunds", "Late refunds"], "chunk": 2}
    assert chunks[3].metadata["headings"] == ["Handbook", "Shipping"]
    assert chunks[1].text.startswith("## Refunds\n\nRefunds take five days.")
    assert "# this is a comment in code" in chunks[3].text


def test_a_long_markdown_section_is_cut_further_and_keeps_its_heading():
    text = "Intro before any heading.\n\n# Long\n\n" + "\n\n".join(f"Paragraph number {number} of the section." for number in range(12))
    chunks = Document.fromMarkdown(text).chunk(size=120)
    assert "heading" not in chunks[0].metadata and chunks[0].text == "Intro before any heading."
    assert len(chunks) > 3 and all(chunk.metadata["heading"] == "Long" for chunk in chunks[1:])
    assert all(len(chunk.text) <= 120 for chunk in chunks)


def test_html_becomes_text_with_its_headings():
    page = """<html><head><title>Help centre</title><style>p {color: red}</style></head>
    <body><script>track()</script><nav><a href="/">Home</a></nav>
    <h1>Refunds</h1><p>Refunds take <b>five</b> days &amp; are free.</p>
    <ul><li>Card</li><li>Wallet</li></ul>
    <h2>Late refunds</h2><div>Write to support.<br>We answer in a day.</div></body></html>"""
    document = Document.fromHtml(page, {"url": "/help"})
    assert document.kind == "html" and document.metadata == {"url": "/help", "title": "Help centre"}
    assert "track()" not in document.text and "color" not in document.text
    assert "# Refunds\n\nRefunds take five days & are free.\n\n- Card\n- Wallet" in document.text
    chunks = document.chunk()
    assert [chunk.metadata.get("heading") for chunk in chunks] == [None, "Refunds", "Late refunds"]
    assert chunks[2].text == "## Late refunds\n\nWrite to support.\nWe answer in a day."
    assert chunks[2].metadata["headings"] == ["Refunds", "Late refunds"]
    assert Document.fromHtml("<p>Hi</p>", {"title": "Mine"}).metadata == {"title": "Mine"}


def test_json_is_cut_by_keys_and_items_and_every_chunk_is_valid_json():
    catalogue = {"shop": "Lydia", "products": [{"name": f"Product {number}", "price": number * 100, "tags": ["a", "b"]} for number in range(8)],
                 "policy": {"refunds": "five days", "shipping": "two days"}}
    document = Document.fromJson(json.dumps(catalogue), {"source": "catalogue.json"})
    assert document.kind == "json" and document.data == catalogue
    chunks = document.chunk(size=120)
    assert all(len(chunk.text) <= 120 for chunk in chunks)
    parsed = [json.loads(chunk.text) for chunk in chunks]
    assert parsed[0] == {"shop": "Lydia"} and chunks[0].metadata == {"source": "catalogue.json", "path": "", "chunk": 0}
    products = [product for chunk, value in zip(chunks, parsed) if chunk.metadata["path"] == "products" for product in value]
    assert products == catalogue["products"]
    assert parsed[-1] == {"policy": catalogue["policy"]}
    small = Document.fromJson({"a": 1}).chunk()
    assert [chunk.text for chunk in small] == ['{"a": 1}']
    nested = Document.fromJson({"deep": {"text": "x" * 300}}).chunk(size=100)
    assert nested[0].metadata["path"] == "deep.text"


def test_the_strategy_follows_how_the_document_was_made():
    assert Document.fromText("a").defaultStrategy() == "recursive" and Document.fromMarkdown("a").defaultStrategy() == "markdown"
    assert Document.fromHtml("<p>a</p>").defaultStrategy() == "html" and Document.fromJson([1]).defaultStrategy() == "json"
    assert Document.fromText("# Title\n\nBody").chunk(strategy="markdown")[0].metadata["heading"] == "Title"


def test_bad_settings_are_reported():
    document = Document.fromText("Some text.")
    with pytest.raises(ValueError, match="not a chunking strategy"):
        document.chunk(strategy="semantic")
    with pytest.raises(ValueError, match="size must be greater than 0"):
        document.chunk(size=-1)
    with pytest.raises(ValueError, match="overlap"):
        document.chunk(size=10, overlap=10)
