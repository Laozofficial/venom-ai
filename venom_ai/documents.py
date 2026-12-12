"""Documents: text read from a source and cut into pieces small enough to embed and search.

    document = Document.fromMarkdown(Path('docs/refunds.md').read_text(), {'source': 'refunds.md'})
    chunks = document.chunk(size=800, overlap=100)

    chunks[0].text        # the piece
    chunks[0].metadata    # {'source': 'refunds.md', 'chunk': 0, 'heading': 'Refunds', ...}

A model answers best from a few short passages that are about the question, which is why a
long document is cut up before it is stored. Each chunk keeps the document's metadata, so a
search result can say where it came from.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

RECURSIVE = "recursive"
CHARACTER = "character"
SENTENCE = "sentence"
MARKDOWN = "markdown"
TOKEN = "token"
HTML = "html"
JSON = "json"
STRATEGIES = (RECURSIVE, CHARACTER, SENTENCE, MARKDOWN, TOKEN, HTML, JSON)

# Tried in this order by the recursive strategy: paragraphs, lines, sentences, words, letters
_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_WORD_AND_SPACE = re.compile(r"\S+\s*")


@dataclass
class Chunk:
    """One piece of a document, with what is known about where it came from."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(this) -> str:
        return this.text

    def toDict(this) -> dict[str, Any]:
        return {"text": this.text, "metadata": this.metadata}


class Document:
    """A text and what is known about it. Make one with fromText(), fromMarkdown(), fromHtml()
    or fromJson(), then cut it up with chunk()."""

    def __init__(this, text: str, metadata: dict[str, Any] | None = None, kind: str = "text", data: Any = None) -> None:
        this.text = text
        this.metadata = dict(metadata or {})
        this.kind = kind
        # The parsed value of a JSON document
        this.data = data

    @classmethod
    def fromText(cls, text: str, metadata: dict[str, Any] | None = None) -> Document:
        return cls(text, metadata, "text")

    @classmethod
    def fromMarkdown(cls, text: str, metadata: dict[str, Any] | None = None) -> Document:
        return cls(text, metadata, "markdown")

    @classmethod
    def fromHtml(cls, html: str, metadata: dict[str, Any] | None = None) -> Document:
        """The readable text of a page. Scripts, styles and tags are dropped; headings are kept
        as headings, so the page is cut by its sections. The page's title lands in the metadata."""
        reader = _HtmlReader()
        reader.feed(html)
        reader.close()
        known = dict(metadata or {})
        if reader.title and "title" not in known:
            known["title"] = reader.title
        return cls(reader.text(), known, "html")

    @classmethod
    def fromJson(cls, value: Any, metadata: dict[str, Any] | None = None) -> Document:
        """From JSON text, or from a dict or list that is already parsed."""
        data = json.loads(value) if isinstance(value, (str, bytes, bytearray)) else value
        return cls(json.dumps(data, ensure_ascii=False, indent=2, default=str), metadata, "json", data)

    def defaultStrategy(this) -> str:
        return {"markdown": MARKDOWN, "html": HTML, "json": JSON}.get(this.kind, RECURSIVE)

    def chunk(this, strategy: str | None = None, size: int | None = None, overlap: int = 0,
              separator: str = "\n\n") -> list[Chunk]:
        """Cut the document into chunks.

        strategy: 'recursive' (paragraphs, then lines, sentences and words, whatever it takes
                  to fit), 'character' (on one separator), 'sentence' (whole sentences),
                  'markdown' (by heading), 'token' (by an estimate of tokens), 'html' (a page
                  read with fromHtml, by heading) or 'json' (by keys and items). Left out, it
                  follows how the document was made.
        size:     the most a chunk holds: characters, or tokens for the token strategy.
                  1000 characters or 250 tokens when left out.
        overlap:  how much of the end of one chunk is repeated at the start of the next, so a
                  thought cut in two is whole in one of them.
        """
        strategy = strategy or this.defaultStrategy()
        if strategy not in STRATEGIES:
            raise ValueError(f"'{strategy}' is not a chunking strategy. Use one of: {', '.join(STRATEGIES)}.")
        size = int(size or (250 if strategy == TOKEN else 1000))
        if size <= 0:
            raise ValueError("size must be greater than 0.")
        if overlap < 0 or overlap >= size:
            raise ValueError("overlap must be 0 or more, and smaller than size.")

        if strategy in (MARKDOWN, HTML):
            pieces = _markdownChunks(this.text, size, overlap)
        elif strategy == JSON:
            data = this.data if this.data is not None else json.loads(this.text)
            pieces = [(text, {"path": path}) for path, text in _jsonChunks(data, "", size)]
        elif strategy == CHARACTER:
            pieces = [(text, {}) for text in _characterChunks(this.text, size, overlap, separator)]
        elif strategy == SENTENCE:
            pieces = [(text, {}) for text in _sentenceChunks(this.text, size, overlap)]
        elif strategy == TOKEN:
            pieces = [(text, {}) for text in _tokenChunks(this.text, size, overlap)]
        else:
            pieces = [(text, {}) for text in _recursiveChunks(this.text, size, overlap)]

        chunks = []
        for text, extra in pieces:
            if text.strip():
                chunks.append(Chunk(text.strip(), {**this.metadata, **extra, "chunk": len(chunks)}))
        return chunks


def estimateTokens(text: str) -> int:
    """About how many tokens a text is: four characters to a token, which is close enough to
    plan with for English. It never calls a provider."""
    return (len(text) + 3) // 4 if text else 0


# Packing pieces into chunks ---------------------------------------------------------------------

def _packed(pieces: list[str], size: int, overlap: int, measure: Any = len) -> list[str]:
    """Join small pieces into chunks of at most `size`. The pieces carry their own spacing.
    The end of each chunk is repeated at the start of the next, up to `overlap`."""
    chunks: list[str] = []
    current: list[str] = []
    currentSize = 0
    for piece in pieces:
        pieceSize = measure(piece)
        if current and currentSize + pieceSize > size:
            chunks.append("".join(current))
            # Carry the last pieces over, as long as they fit in the overlap and leave room
            carried: list[str] = []
            carriedSize = 0
            for earlier in reversed(current):
                earlierSize = measure(earlier)
                if carriedSize + earlierSize > overlap or carriedSize + earlierSize + pieceSize > size:
                    break
                carried.insert(0, earlier)
                carriedSize += earlierSize
            current, currentSize = carried, carriedSize
        current.append(piece)
        currentSize += pieceSize
    if current:
        chunks.append("".join(current))
    return chunks


def _splitKeeping(text: str, separator: str) -> list[str]:
    """Split on a separator and leave it on the end of each piece, so joining gives the text back."""
    if separator == "":
        return list(text)
    parts = text.split(separator)
    return [part + separator for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def _fitting(text: str, size: int, separators: list[str]) -> list[str]:
    """Pieces of a text that each fit in `size`, cut on the coarsest separator that works."""
    if len(text) <= size:
        return [text]
    if not separators:
        return [text[start:start + size] for start in range(0, len(text), size)]
    separator, finer = separators[0], separators[1:]
    if separator and separator not in text:
        return _fitting(text, size, finer)
    pieces: list[str] = []
    for part in _splitKeeping(text, separator):
        pieces.extend([part] if len(part) <= size else _fitting(part, size, finer))
    return pieces


def _recursiveChunks(text: str, size: int, overlap: int) -> list[str]:
    return _packed(_fitting(text, size, _SEPARATORS), size, overlap)


def _characterChunks(text: str, size: int, overlap: int, separator: str) -> list[str]:
    # A piece longer than a chunk is cut by length: there is nothing else to cut it on
    return _packed(_fitting(text, size, [separator]), size, overlap)


def _sentences(text: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        sentences.append(text[start:match.end()])
        start = match.end()
    if start < len(text):
        sentences.append(text[start:])
    return sentences


def _sentenceChunks(text: str, size: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    for sentence in _sentences(text):
        # A sentence longer than a chunk is cut on its words
        pieces.extend([sentence] if len(sentence) <= size else _fitting(sentence, size, [" ", ""]))
    return _packed(pieces, size, overlap)


def _tokenChunks(text: str, size: int, overlap: int) -> list[str]:
    words: list[str] = []
    for word in _WORD_AND_SPACE.findall(text) or [text]:
        # One very long word (a URL, a hash) is cut so no piece is larger than a chunk
        words.extend([word] if estimateTokens(word) <= size else [word[start:start + size * 4] for start in range(0, len(word), size * 4)])
    return _packed(words, size, overlap, measure=estimateTokens)


# Markdown ---------------------------------------------------------------------------------------

def _markdownSections(text: str) -> list[tuple[list[str], str]]:
    """The document as sections: the headings above each one (outermost first) and its text,
    heading line included. A # inside a code fence is not a heading."""
    sections: list[tuple[list[str], str]] = []
    trail: list[tuple[int, str]] = []
    lines: list[str] = []
    inFence = False

    def close() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append(([title for _level, title in trail], body))
        lines.clear()

    for line in text.splitlines():
        if _FENCE.match(line):
            inFence = not inFence
        heading = None if inFence else _HEADING.match(line)
        if heading:
            close()
            level = len(heading.group(1))
            while trail and trail[-1][0] >= level:
                trail.pop()
            trail.append((level, heading.group(2).strip()))
        lines.append(line)
    close()
    return sections


def _markdownChunks(text: str, size: int, overlap: int) -> list[tuple[str, dict[str, Any]]]:
    chunks: list[tuple[str, dict[str, Any]]] = []
    for headings, body in _markdownSections(text):
        extra: dict[str, Any] = {"heading": headings[-1], "headings": list(headings)} if headings else {}
        for part in ([body] if len(body) <= size else _recursiveChunks(body, size, overlap)):
            chunks.append((part, dict(extra)))
    return chunks


# JSON -------------------------------------------------------------------------------------------

def _jsonChunks(value: Any, path: str, size: int) -> list[tuple[str, str]]:
    """(path, JSON text) pairs. A value that fits is one chunk. One that does not is cut into
    groups of its keys or items, and a key or item that is itself too large is cut in turn."""
    whole = json.dumps(value, ensure_ascii=False, default=str)
    if len(whole) <= size or not isinstance(value, (dict, list)) or not value:
        return [(path, whole)]
    isObject = isinstance(value, dict)
    chunks: list[tuple[str, str]] = []
    group: Any = {} if isObject else []
    groupSize = 2

    def close() -> None:
        nonlocal group, groupSize
        if group:
            chunks.append((path, json.dumps(group, ensure_ascii=False, default=str)))
        group, groupSize = ({} if isObject else []), 2

    for key, item in (value.items() if isObject else enumerate(value)):
        itemText = json.dumps(item, ensure_ascii=False, default=str)
        itemSize = len(itemText) + (len(json.dumps(str(key))) + 2 if isObject else 0) + 2
        if itemSize + 2 > size:
            close()
            chunks.extend(_jsonChunks(item, f"{path}.{key}" if path else str(key), size))
            continue
        if groupSize + itemSize > size:
            close()
        if isObject:
            group[key] = item
        else:
            group.append(item)
        groupSize += itemSize
    close()
    return chunks


# HTML -------------------------------------------------------------------------------------------

_SKIPPED_TAGS = {"script", "style", "noscript", "template", "svg", "head"}
_BLOCK_TAGS = {"p", "div", "section", "article", "main", "header", "footer", "aside", "nav", "ul", "ol", "table", "tr",
               "blockquote", "pre", "form", "figure", "figcaption", "dl", "dt", "dd"}
_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


class _HtmlReader(HTMLParser):
    """Turns a page into plain text with markdown headings and list items."""

    def __init__(this) -> None:
        super().__init__(convert_charrefs=True)
        this.parts: list[str] = []
        this.title = ""
        this.skipping = 0
        this.inTitle = False

    def handle_starttag(this, tag: str, attributes: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            this.inTitle = True
        elif tag in _SKIPPED_TAGS:
            this.skipping += 1
        elif this.skipping:
            return
        elif tag in _HEADING_TAGS:
            this.parts.append("\n\n" + "#" * _HEADING_TAGS[tag] + " ")
        elif tag == "li":
            this.parts.append("\n- ")
        elif tag == "br":
            this.parts.append("\n")
        elif tag in ("td", "th"):
            this.parts.append(" ")
        elif tag in _BLOCK_TAGS:
            this.parts.append("\n\n")

    def handle_endtag(this, tag: str) -> None:
        if tag == "title":
            this.inTitle = False
        elif tag in _SKIPPED_TAGS:
            this.skipping = max(this.skipping - 1, 0)
        elif not this.skipping and (tag in _HEADING_TAGS or tag in _BLOCK_TAGS):
            this.parts.append("\n\n")

    def handle_data(this, data: str) -> None:
        if this.inTitle:
            this.title = (this.title + data).strip()
        elif not this.skipping:
            this.parts.append(re.sub(r"\s+", " ", data))

    def text(this) -> str:
        text = "".join(this.parts)
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        text = re.sub(r"(#{1,6}) +", r"\1 ", text)
        return re.sub(r"\n{3,}", "\n\n", text).strip()
