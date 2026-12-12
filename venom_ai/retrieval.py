"""Retrieval: put your documents in a vector store, and let an agent search them.

    articles = Retriever(Ai.vectors(), 'articles')
    articles.add(Document.fromMarkdown(text, {'source': 'refunds.md'}))

    articles.search('How long does a refund take?')          # the closest chunks

    class HelpAgent(Agent):
        instructions = 'Answer only from what searchDocuments returns.'
        tools = [articles.asTool()]

The agent decides when to search and what for. What comes back is data it reads, like the
result of any other tool.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from venom_ai.documents import Chunk, Document
from venom_ai.embeddings import Embedder
from venom_ai.exceptions import ModelRefused, ProviderError, StructuredOutputError
from venom_ai.manager import Ai
from venom_ai.tools import Tool
from venom_ai.vectors import COSINE, VectorMatch, VectorStore, bothFilters, similarity

_TERM = re.compile(r"[A-Za-z0-9]+")


# Reranking --------------------------------------------------------------------------------------

class Reranker:
    """Takes the matches of a vector search and puts the best answers to the question first.
    Write rerank() to make your own."""

    def rerank(this, query: str, matches: list[VectorMatch], topK: int | None = None) -> list[VectorMatch]:
        raise NotImplementedError


class LexicalReranker(Reranker):
    """Scores each match by the words it shares with the question, and mixes that with the
    vector score. It costs nothing and calls no model. Rare words count for more than common
    ones, so 'refund' weighs more than 'the'.

    weight: how much the words count against the vector score, from 0 to 1."""

    def __init__(this, weight: float = 0.5) -> None:
        this.weight = weight

    def rerank(this, query: str, matches: list[VectorMatch], topK: int | None = None) -> list[VectorMatch]:
        wanted = set(_terms(query))
        texts = [set(_terms(match.text)) for match in matches]
        # A word found in every match tells them apart less than a word found in one
        rarity = {term: math.log(1 + len(matches) / (1 + sum(term in text for text in texts))) for term in wanted}
        total = sum(rarity.values())
        rescored = []
        for match, text in zip(matches, texts):
            shared = sum(rarity[term] for term in wanted if term in text) / total if total else 0.0
            rescored.append(VectorMatch(match.id, (1 - this.weight) * match.score + this.weight * shared, match.metadata, match.vector))
        rescored.sort(key=lambda match: match.score, reverse=True)
        return rescored[:topK] if topK else rescored


class AgentReranker(Reranker):
    """Asks a model how well each match answers the question, and mixes its marks with the
    vector score. One call for all the matches. Give it an agent (a small, fast model is
    enough), or leave it out to use the default provider.

    weight: how much the model's marks count against the vector score, from 0 to 1."""

    instructions = ("You judge search results. For each numbered passage, give a relevance from 0 to 10: "
                    "10 answers the question fully, 0 has nothing to do with it. Judge only what the passage says.")
    schema = {"type": "object", "additionalProperties": False, "required": ["scores"], "properties": {"scores": {
        "type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["passage", "relevance"],
                                   "properties": {"passage": {"type": "integer"}, "relevance": {"type": "number"}}}}}}

    def __init__(this, agent: Any = None, weight: float = 0.7, maxPassageLength: int = 1200) -> None:
        this.agent = agent
        this.weight = weight
        this.maxPassageLength = maxPassageLength

    def judge(this) -> Any:
        """The agent that marks the passages: yours, or a plain one on the default provider."""
        if this.agent is None:
            return Ai.agent(this.instructions, schema=this.schema)
        import copy

        judge = this.agent() if isinstance(this.agent, type) else copy.copy(this.agent)
        judge.schema = this.schema
        judge.tools = []
        if not judge.instructionsFor():
            judge.instructions = this.instructions
        return judge

    def rerank(this, query: str, matches: list[VectorMatch], topK: int | None = None) -> list[VectorMatch]:
        if not matches:
            return []
        passages = "\n\n".join(f"Passage {number}:\n{match.text[:this.maxPassageLength]}" for number, match in enumerate(matches, start=1))
        try:
            answer = this.judge().prompt(f"Question: {query}\n\n{passages}").data or {}
        except (ProviderError, ModelRefused, StructuredOutputError) as error:
            # A search still works when the judge does not: the vector order stands
            Ai.emit("rerank_failed", {"reranker": this, "error": error})
            return matches[:topK] if topK else list(matches)
        marks = {int(entry["passage"]): float(entry["relevance"]) for entry in answer.get("scores", [])}
        rescored = []
        for number, match in enumerate(matches, start=1):
            mark = min(max(marks.get(number, 0.0), 0.0), 10.0) / 10.0
            rescored.append(VectorMatch(match.id, (1 - this.weight) * match.score + this.weight * mark, match.metadata, match.vector))
        rescored.sort(key=lambda match: match.score, reverse=True)
        return rescored[:topK] if topK else rescored


def _terms(text: str) -> list[str]:
    return [term.lower() for term in _TERM.findall(text or "")]


# Retriever --------------------------------------------------------------------------------------

class Retriever:
    """One index of one vector store, with the embedder that fills and searches it.

    topK:       how many matches a search returns.
    filter:     a metadata filter applied to every search.
    minScore:   matches scoring below this are left out.
    reranker:   a Reranker that reorders the matches. The search then reads `candidates`
                times topK matches, so the reranker has something to choose from.
    """

    def __init__(this, store: VectorStore | None = None, index: str = "documents", embedder: Embedder | str | None = None,
                 topK: int = 5, filter: dict[str, Any] | None = None, minScore: float | None = None,
                 reranker: Reranker | None = None, candidates: int = 4, metric: str = COSINE) -> None:
        this._store = store
        this.index = index
        this._embedder = embedder
        this.topK = topK
        this.filter = filter
        this.minScore = minScore
        this.reranker = reranker
        this.candidates = candidates
        this.metric = metric

    def store(this) -> VectorStore:
        return this._store if this._store is not None else Ai.vectors()

    def embedder(this) -> Embedder:
        return Ai.embedder(this._embedder)

    def embed(this, texts: list[str]) -> list[list[float]]:
        return Ai.embed(texts, embedder=this._embedder)

    # Filling ------------------------------------------------------------------------------------

    def add(this, items: Any, metadata: dict[str, Any] | None = None, ids: list[str] | None = None,
            **chunking: Any) -> list[str]:
        """Embed and store texts, chunks or whole documents. A Document is cut up first:
        strategy=, size= and overlap= are passed to its chunk(). metadata is added to every entry.
        The same text with the same metadata always gets the same id, so adding it twice
        replaces it instead of storing it twice. Returns the ids."""
        chunks = this.chunksOf(items, chunking)
        if metadata:
            chunks = [Chunk(chunk.text, {**chunk.metadata, **metadata}) for chunk in chunks]
        if not chunks:
            return []
        if ids is not None and len(ids) != len(chunks):
            raise ValueError(f"{len(chunks)} chunks were made and {len(ids)} ids given. Give one id per chunk, or none.")
        vectors = this.embed([chunk.text for chunk in chunks])
        store = this.store()
        store.createIndex(this.index, len(vectors[0]), this.metric)
        return store.upsert(this.index, vectors, [{**chunk.metadata, "text": chunk.text} for chunk in chunks],
                            ids if ids is not None else [_chunkId(chunk) for chunk in chunks])

    def chunksOf(this, items: Any, chunking: dict[str, Any] | None = None) -> list[Chunk]:
        if isinstance(items, (str, Document, Chunk)):
            items = [items]
        chunks: list[Chunk] = []
        for item in items:
            if isinstance(item, Document):
                chunks.extend(item.chunk(**(chunking or {})))
            elif isinstance(item, Chunk):
                chunks.append(item)
            elif isinstance(item, str):
                chunks.append(Chunk(item, {}))
            else:
                raise TypeError(f"{item!r} cannot be stored. Give a text, a Chunk or a Document.")
        return [chunk for chunk in chunks if chunk.text.strip()]

    def forget(this, ids: list[str] | None = None, filter: dict[str, Any] | None = None) -> int:
        """Delete entries by id or by filter: forget(filter={'source': 'refunds.md'})."""
        store = this.store()
        return store.delete(this.index, ids=ids, filter=filter) if store.hasIndex(this.index) else 0

    # Searching ----------------------------------------------------------------------------------

    def search(this, query: str, topK: int | None = None, filter: dict[str, Any] | None = None) -> list[VectorMatch]:
        """The stored chunks closest to a question, best first. Each match has text, score and metadata."""
        topK = topK or this.topK
        store = this.store()
        if not query.strip() or not store.hasIndex(this.index):
            return []
        vector = this.embed([query])[0]
        matches = this.matches(store, vector, topK * max(this.candidates, 1) if this.reranker else topK,
                               bothFilters(this.filter, filter))
        if this.reranker is not None:
            matches = this.reranker.rerank(query, matches, topK)
        return matches[:topK]

    def matches(this, store: VectorStore, vector: list[float], count: int, filter: dict[str, Any] | None) -> list[VectorMatch]:
        return store.query(this.index, vector, topK=count, filter=filter, minScore=this.minScore)

    def asTool(this, name: str = "searchDocuments", description: str = "", allowFilter: bool = False,
               maxLength: int | None = None) -> Tool:
        """A tool an agent can be given. The model writes the question; the search is yours."""
        return VectorQueryTool(this, name=name, description=description, allowFilter=allowFilter, maxLength=maxLength)


class GraphRetriever(Retriever):
    """A search that also follows how the chunks relate to each other. The closest chunks are
    read, chunks that are alike are linked, and a chunk scores higher when it is linked to
    others that match the question. It finds passages that answer the question together,
    where a plain search returns near copies of the single closest one.

    threshold: how alike two chunks must be to be linked, from 0 to 1.
    pool:      how many of the closest chunks the graph is built from.
    """

    def __init__(this, store: VectorStore | None = None, index: str = "documents", threshold: float = 0.7, pool: int = 20,
                 damping: float = 0.85, **settings: Any) -> None:
        super().__init__(store, index, **settings)
        this.threshold = threshold
        this.pool = pool
        this.damping = damping

    def matches(this, store: VectorStore, vector: list[float], count: int, filter: dict[str, Any] | None) -> list[VectorMatch]:
        nearest = store.query(this.index, vector, topK=max(this.pool, count), filter=filter, includeVectors=True, minScore=this.minScore)
        if len(nearest) < 2:
            return [VectorMatch(match.id, match.score, match.metadata) for match in nearest[:count]]
        links: list[list[int]] = [[] for _match in nearest]
        for first in range(len(nearest)):
            for second in range(first + 1, len(nearest)):
                if similarity(nearest[first].vector or [], nearest[second].vector or []) >= this.threshold:
                    links[first].append(second)
                    links[second].append(first)
        # Each chunk starts with its own closeness to the question, and passes its rank along
        # its links, over and over, until the ranks settle. A chunk with no links has nobody to
        # pass to: its rank is shared out again by closeness.
        closeness = [max(match.score, 0.0) for match in nearest]
        total = sum(closeness) or 1.0
        start = [score / total for score in closeness]
        rank = list(start)
        for _round in range(30):
            passed = [0.0] * len(nearest)
            unlinked = 0.0
            for position, linked in enumerate(links):
                for neighbour in linked:
                    passed[neighbour] += rank[position] / len(linked)
                if not linked:
                    unlinked += rank[position]
            rank = [(1 - this.damping) * start[position] + this.damping * (passed[position] + unlinked * start[position])
                    for position in range(len(nearest))]
        ordered = sorted(range(len(nearest)), key=lambda position: rank[position], reverse=True)
        return [VectorMatch(nearest[position].id, rank[position], nearest[position].metadata) for position in ordered[:count]]


def _chunkId(chunk: Chunk) -> str:
    known = json.dumps(chunk.metadata, sort_keys=True, default=str)
    return hashlib.sha1((chunk.text + "\n" + known).encode("utf-8")).hexdigest()[:32]


# The tool ---------------------------------------------------------------------------------------

class VectorQueryTool(Tool):
    """Searches a Retriever for the model. The result is a list of passages with their score
    and where they came from, or a sentence saying nothing was found."""

    def __init__(this, retriever: Retriever, name: str = "searchDocuments", description: str = "",
                 allowFilter: bool = False, maxLength: int | None = None) -> None:
        this.retriever = retriever
        this.name = name
        this.description = description or ("Search the stored documents for passages about a question. "
                                           "Use it before answering anything the documents may cover.")
        this.allowFilter = allowFilter
        # The most characters of each passage that go back to the model. None sends it whole.
        this.maxLength = maxLength

    def toolParameters(this) -> dict[str, Any]:
        properties: dict[str, Any] = {"query": {"type": "string", "description": "What to look for, as a question or a few words."}}
        if this.allowFilter:
            properties["filter"] = {"type": "object", "description":
                                    "Optional. Only search entries whose metadata matches, for example {\"section\": \"billing\"}."}
        return {"type": "object", "properties": properties, "required": ["query"], "additionalProperties": False}

    def handle(this, query: str, filter: dict[str, Any] | None = None) -> Any:
        matches = this.retriever.search(query, filter=filter if this.allowFilter else None)
        if not matches:
            return "Nothing relevant was found."
        passages = []
        for match in matches:
            details = {key: value for key, value in match.metadata.items() if key != "text"}
            passages.append({"text": match.text[:this.maxLength] if this.maxLength else match.text,
                             "score": round(match.score, 4), **({"metadata": details} if details else {})})
        return passages


def vectorQueryTool(store: VectorStore | None = None, index: str = "documents", *, name: str = "searchDocuments",
                    description: str = "", allowFilter: bool = False, maxLength: int | None = None, **settings: Any) -> Tool:
    """A search tool over one index, in one line:

        tools = [vectorQueryTool(store, 'articles', topK=3, description='Search the help centre.')]

    Other settings (embedder, topK, filter, minScore, reranker) are the Retriever's.
    """
    return Retriever(store, index, **settings).asTool(name=name, description=description, allowFilter=allowFilter, maxLength=maxLength)
