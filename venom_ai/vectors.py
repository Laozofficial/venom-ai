"""Vector stores: where embeddings are kept and searched.

    store = MemoryVectorStore()
    store.createIndex('articles', dimensions=1536)
    store.upsert('articles', vectors, metadata=[{'text': '...', 'section': 'billing'}, ...])
    matches = store.query('articles', Ai.embed('How do refunds work?'), topK=5, filter={'section': 'billing'})

Three stores come with the package: memory (tests and scripts), SQLite (one file, standard
library only) and pgvector (PostgreSQL, through VenomORM). All three take the same filters:

    {'section': 'billing'}                                  equal
    {'section': {'$in': ['billing', 'orders']}}             one of
    {'year': {'$gte': 2024, '$lt': 2026}}                   comparison
    {'$or': [{'section': 'billing'}, {'pinned': True}]}     either
    {'$and': [...]}, {'$not': {...}}                        all, none
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import uuid
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

COSINE = "cosine"
EUCLIDEAN = "euclidean"
DOT_PRODUCT = "dotproduct"
METRICS = (COSINE, EUCLIDEAN, DOT_PRODUCT)

_INDEX_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_COMPARISONS = {"$gt": lambda stored, wanted: stored > wanted, "$gte": lambda stored, wanted: stored >= wanted,
                "$lt": lambda stored, wanted: stored < wanted, "$lte": lambda stored, wanted: stored <= wanted}


@dataclass
class VectorMatch:
    """One result of a search: the entry's id, how close it was, and what was stored with it."""

    id: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    vector: list[float] | None = None

    @property
    def text(this) -> str:
        """The text the vector was made from, when it was stored under 'text'."""
        return str(this.metadata.get("text", ""))

    def toDict(this) -> dict[str, Any]:
        return {"id": this.id, "score": this.score, "metadata": this.metadata}


class VectorStore:
    """The contract every vector store keeps. An index is one named collection of vectors of
    the same size."""

    def createIndex(this, index: str, dimensions: int, metric: str = COSINE) -> None:
        """Make an index. Making one that already exists with the same size does nothing."""
        raise NotImplementedError

    def upsert(this, index: str, vectors: list[list[float]], metadata: list[dict[str, Any]] | None = None,
               ids: list[str] | None = None) -> list[str]:
        """Add vectors, or replace the ones whose id is already there. Returns the ids."""
        raise NotImplementedError

    def query(this, index: str, vector: list[float], topK: int = 10, filter: dict[str, Any] | None = None,
              includeVectors: bool = False, minScore: float | None = None) -> list[VectorMatch]:
        """The topK entries closest to a vector, closest first, among those the filter lets through."""
        raise NotImplementedError

    def delete(this, index: str, ids: list[str] | None = None, filter: dict[str, Any] | None = None) -> int:
        """Delete entries by id, by filter, or both. Returns how many were deleted."""
        raise NotImplementedError

    def deleteIndex(this, index: str) -> None:
        raise NotImplementedError

    def listIndexes(this) -> list[str]:
        raise NotImplementedError

    def describeIndex(this, index: str) -> dict[str, Any]:
        """{'dimensions': ..., 'metric': ..., 'count': ...}"""
        raise NotImplementedError

    def hasIndex(this, index: str) -> bool:
        return index in this.listIndexes()


# Filters ----------------------------------------------------------------------------------------

def matchesFilter(metadata: dict[str, Any], filter: dict[str, Any] | None) -> bool:
    """Whether one entry's metadata passes a filter."""
    if not filter:
        return True
    for key, condition in filter.items():
        if key == "$and":
            passed = all(matchesFilter(metadata, part) for part in condition)
        elif key == "$or":
            passed = any(matchesFilter(metadata, part) for part in condition)
        elif key == "$not":
            passed = not matchesFilter(metadata, condition)
        elif key.startswith("$"):
            raise ValueError(f"'{key}' is not a filter word. Use $and, $or or $not around field conditions.")
        else:
            found, stored = _fieldValue(metadata, key)
            passed = _fieldPasses(found, stored, condition)
        if not passed:
            return False
    return True


def _fieldValue(metadata: dict[str, Any], path: str) -> tuple[bool, Any]:
    """The value at 'author.name', and whether there is one."""
    if path in metadata:
        return True, metadata[path]
    value: Any = metadata
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return False, None
        value = value[part]
    return True, value


def _fieldPasses(found: bool, stored: Any, condition: Any) -> bool:
    if not (isinstance(condition, dict) and any(str(word).startswith("$") for word in condition)):
        return found and _equal(stored, condition)
    for word, wanted in condition.items():
        if word == "$eq":
            passed = found and _equal(stored, wanted)
        elif word == "$ne":
            passed = not (found and _equal(stored, wanted))
        elif word == "$in":
            passed = found and any(_equal(stored, option) for option in wanted)
        elif word == "$nin":
            passed = not (found and any(_equal(stored, option) for option in wanted))
        elif word == "$exists":
            passed = found == bool(wanted)
        elif word in _COMPARISONS:
            passed = found and _comparable(stored, wanted) and _COMPARISONS[word](stored, wanted)
        else:
            raise ValueError(f"'{word}' is not a filter word. Use $eq, $ne, $in, $nin, $gt, $gte, $lt, $lte or $exists.")
        if not passed:
            return False
    return True


def _equal(stored: Any, wanted: Any) -> bool:
    # A field that holds a list matches when the list has the value: {'tags': 'billing'}
    if isinstance(stored, list) and not isinstance(wanted, list):
        return any(_equal(item, wanted) for item in stored)
    if isinstance(stored, bool) != isinstance(wanted, bool):
        return False
    return stored == wanted


def _comparable(stored: Any, wanted: Any) -> bool:
    numbers = (int, float)
    if isinstance(stored, bool) or isinstance(wanted, bool):
        return False
    return (isinstance(stored, numbers) and isinstance(wanted, numbers)) or (isinstance(stored, str) and isinstance(wanted, str))


def bothFilters(first: dict[str, Any] | None, second: dict[str, Any] | None) -> dict[str, Any] | None:
    """One filter that passes only what both pass."""
    if not first:
        return second or None
    if not second:
        return first
    return {"$and": [first, second]}


# Scoring ----------------------------------------------------------------------------------------

def similarity(first: list[float], second: list[float], metric: str = COSINE) -> float:
    """How close two vectors are under a metric. Higher is always closer."""
    dot = sum(left * right for left, right in zip(first, second))
    if metric == DOT_PRODUCT:
        return dot
    if metric == EUCLIDEAN:
        return 1.0 / (1.0 + math.sqrt(sum((left - right) ** 2 for left, right in zip(first, second))))
    lengths = math.sqrt(sum(number * number for number in first)) * math.sqrt(sum(number * number for number in second))
    return dot / lengths if lengths else 0.0


def _checkIndexName(index: str) -> str:
    if not _INDEX_NAME.match(index or ""):
        raise ValueError(f"'{index}' is not a valid index name. Use letters, digits and underscores, starting with a letter.")
    return index


def _checkMetric(metric: str) -> str:
    if metric not in METRICS:
        raise ValueError(f"'{metric}' is not a metric. Use 'cosine', 'euclidean' or 'dotproduct'.")
    return metric


def _prepared(vectors: list[list[float]], metadata: list[dict[str, Any]] | None, ids: list[str] | None,
              dimensions: int, index: str) -> list[tuple[str, list[float], dict[str, Any]]]:
    """The entries of one upsert, checked: one id and one metadata per vector, every vector the index's size."""
    if metadata is not None and len(metadata) != len(vectors):
        raise ValueError(f"{len(vectors)} vectors were given with {len(metadata)} metadata entries. Give one per vector.")
    if ids is not None and len(ids) != len(vectors):
        raise ValueError(f"{len(vectors)} vectors were given with {len(ids)} ids. Give one per vector.")
    entries = []
    for position, vector in enumerate(vectors):
        if len(vector) != dimensions:
            raise ValueError(f"The index '{index}' holds vectors of size {dimensions}; one of size {len(vector)} was given.")
        entries.append((str(ids[position]) if ids is not None else uuid.uuid4().hex, [float(number) for number in vector],
                        dict(metadata[position]) if metadata is not None else {}))
    return entries


def _ranked(entries: list[tuple[str, list[float], dict[str, Any]]], vector: list[float], metric: str, topK: int,
            filter: dict[str, Any] | None, includeVectors: bool, minScore: float | None) -> list[VectorMatch]:
    matches = []
    for entryId, stored, metadata in entries:
        if not matchesFilter(metadata, filter):
            continue
        score = similarity(vector, stored, metric)
        if minScore is not None and score < minScore:
            continue
        matches.append(VectorMatch(entryId, score, dict(metadata), list(stored) if includeVectors else None))
    matches.sort(key=lambda match: match.score, reverse=True)
    return matches[:max(topK, 0)]


def _missing(index: str) -> ValueError:
    return ValueError(f"There is no vector index named '{index}'. Make it first with createIndex().")


# In the process ---------------------------------------------------------------------------------

class MemoryVectorStore(VectorStore):
    """Kept in the process. Gone when it ends: for tests, scripts and small collections."""

    def __init__(this) -> None:
        this.indexes: dict[str, dict[str, Any]] = {}
        this._lock = threading.Lock()

    def createIndex(this, index: str, dimensions: int, metric: str = COSINE) -> None:
        _checkIndexName(index)
        _checkMetric(metric)
        with this._lock:
            existing = this.indexes.get(index)
            if existing is None:
                this.indexes[index] = {"dimensions": int(dimensions), "metric": metric, "entries": {}}
            elif existing["dimensions"] != int(dimensions):
                raise ValueError(f"The index '{index}' already exists with vectors of size {existing['dimensions']}, not {dimensions}.")

    def _index(this, index: str) -> dict[str, Any]:
        if index not in this.indexes:
            raise _missing(index)
        return this.indexes[index]

    def upsert(this, index: str, vectors: list[list[float]], metadata: list[dict[str, Any]] | None = None,
               ids: list[str] | None = None) -> list[str]:
        with this._lock:
            held = this._index(index)
            entries = _prepared(vectors, metadata, ids, held["dimensions"], index)
            for entryId, vector, entryMetadata in entries:
                held["entries"][entryId] = (vector, entryMetadata)
        return [entryId for entryId, _vector, _metadata in entries]

    def query(this, index: str, vector: list[float], topK: int = 10, filter: dict[str, Any] | None = None,
              includeVectors: bool = False, minScore: float | None = None) -> list[VectorMatch]:
        with this._lock:
            held = this._index(index)
            entries = [(entryId, stored, entryMetadata) for entryId, (stored, entryMetadata) in held["entries"].items()]
        if len(vector) != held["dimensions"]:
            raise ValueError(f"The index '{index}' holds vectors of size {held['dimensions']}; the query has size {len(vector)}.")
        return _ranked(entries, vector, held["metric"], topK, filter, includeVectors, minScore)

    def delete(this, index: str, ids: list[str] | None = None, filter: dict[str, Any] | None = None) -> int:
        if ids is None and not filter:
            raise ValueError("Give ids, a filter, or both. To empty an index, delete it with deleteIndex().")
        with this._lock:
            entries = this._index(index)["entries"]
            doomed = [entryId for entryId, (_vector, entryMetadata) in entries.items()
                      if (ids is None or entryId in ids) and matchesFilter(entryMetadata, filter)]
            for entryId in doomed:
                del entries[entryId]
        return len(doomed)

    def deleteIndex(this, index: str) -> None:
        with this._lock:
            this.indexes.pop(index, None)

    def listIndexes(this) -> list[str]:
        return sorted(this.indexes)

    def describeIndex(this, index: str) -> dict[str, Any]:
        held = this._index(index)
        return {"dimensions": held["dimensions"], "metric": held["metric"], "count": len(held["entries"])}


# One SQLite file --------------------------------------------------------------------------------

class SqliteVectorStore(VectorStore):
    """One SQLite file, with nothing to install. Every search reads the index and compares in
    Python, which is fine up to some tens of thousands of entries. Beyond that, use pgvector."""

    def __init__(this, path: str | Path = ":memory:") -> None:
        this.path = str(path)
        if this.path != ":memory:":
            Path(this.path).parent.mkdir(parents=True, exist_ok=True)
        this._connection = sqlite3.connect(this.path, check_same_thread=False)
        this._lock = threading.Lock()
        with this._lock, this._connection:
            this._connection.execute(
                "CREATE TABLE IF NOT EXISTS vector_indexes (name TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, metric TEXT NOT NULL)")
            this._connection.execute(
                "CREATE TABLE IF NOT EXISTS vector_entries (index_name TEXT NOT NULL, id TEXT NOT NULL, vector BLOB NOT NULL, "
                "metadata TEXT NOT NULL, PRIMARY KEY (index_name, id))")

    def close(this) -> None:
        this._connection.close()

    def createIndex(this, index: str, dimensions: int, metric: str = COSINE) -> None:
        _checkIndexName(index)
        _checkMetric(metric)
        with this._lock, this._connection:
            existing = this._connection.execute("SELECT dimensions FROM vector_indexes WHERE name = ?", (index,)).fetchone()
            if existing is None:
                this._connection.execute("INSERT INTO vector_indexes (name, dimensions, metric) VALUES (?, ?, ?)",
                                         (index, int(dimensions), metric))
            elif existing[0] != int(dimensions):
                raise ValueError(f"The index '{index}' already exists with vectors of size {existing[0]}, not {dimensions}.")

    def _settings(this, index: str) -> tuple[int, str]:
        row = this._connection.execute("SELECT dimensions, metric FROM vector_indexes WHERE name = ?", (index,)).fetchone()
        if row is None:
            raise _missing(index)
        return int(row[0]), str(row[1])

    def upsert(this, index: str, vectors: list[list[float]], metadata: list[dict[str, Any]] | None = None,
               ids: list[str] | None = None) -> list[str]:
        with this._lock, this._connection:
            dimensions, _metric = this._settings(index)
            entries = _prepared(vectors, metadata, ids, dimensions, index)
            this._connection.executemany(
                "INSERT OR REPLACE INTO vector_entries (index_name, id, vector, metadata) VALUES (?, ?, ?, ?)",
                [(index, entryId, array("d", vector).tobytes(), json.dumps(entryMetadata, default=str))
                 for entryId, vector, entryMetadata in entries])
        return [entryId for entryId, _vector, _metadata in entries]

    def _entries(this, index: str) -> list[tuple[str, list[float], dict[str, Any]]]:
        rows = this._connection.execute("SELECT id, vector, metadata FROM vector_entries WHERE index_name = ? ORDER BY rowid", (index,)).fetchall()
        entries = []
        for entryId, packed, stored in rows:
            vector = array("d")
            vector.frombytes(packed)
            entries.append((entryId, vector.tolist(), json.loads(stored)))
        return entries

    def query(this, index: str, vector: list[float], topK: int = 10, filter: dict[str, Any] | None = None,
              includeVectors: bool = False, minScore: float | None = None) -> list[VectorMatch]:
        with this._lock:
            dimensions, metric = this._settings(index)
            entries = this._entries(index)
        if len(vector) != dimensions:
            raise ValueError(f"The index '{index}' holds vectors of size {dimensions}; the query has size {len(vector)}.")
        return _ranked(entries, vector, metric, topK, filter, includeVectors, minScore)

    def delete(this, index: str, ids: list[str] | None = None, filter: dict[str, Any] | None = None) -> int:
        if ids is None and not filter:
            raise ValueError("Give ids, a filter, or both. To empty an index, delete it with deleteIndex().")
        with this._lock, this._connection:
            this._settings(index)
            doomed = [entryId for entryId, _vector, entryMetadata in this._entries(index)
                      if (ids is None or entryId in ids) and matchesFilter(entryMetadata, filter)]
            this._connection.executemany("DELETE FROM vector_entries WHERE index_name = ? AND id = ?",
                                         [(index, entryId) for entryId in doomed])
        return len(doomed)

    def deleteIndex(this, index: str) -> None:
        with this._lock, this._connection:
            this._connection.execute("DELETE FROM vector_entries WHERE index_name = ?", (index,))
            this._connection.execute("DELETE FROM vector_indexes WHERE name = ?", (index,))

    def listIndexes(this) -> list[str]:
        with this._lock:
            return [row[0] for row in this._connection.execute("SELECT name FROM vector_indexes ORDER BY name").fetchall()]

    def describeIndex(this, index: str) -> dict[str, Any]:
        with this._lock:
            dimensions, metric = this._settings(index)
            count = this._connection.execute("SELECT COUNT(*) FROM vector_entries WHERE index_name = ?", (index,)).fetchone()[0]
        return {"dimensions": dimensions, "metric": metric, "count": int(count)}


# PostgreSQL with pgvector -----------------------------------------------------------------------

_PG_OPERATORS = {COSINE: "<=>", EUCLIDEAN: "<->", DOT_PRODUCT: "<#>"}
_PG_OPERATOR_CLASSES = {COSINE: "vector_cosine_ops", EUCLIDEAN: "vector_l2_ops", DOT_PRODUCT: "vector_ip_ops"}
_PG_SCORES = {COSINE: "1 - ({distance})", EUCLIDEAN: "1 / (1 + ({distance}))", DOT_PRODUCT: "-({distance})"}
_PG_COMPARISONS = {"$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}


class PgVectorStore(VectorStore):
    """PostgreSQL with the pgvector extension, through VenomORM. Each index is a table: id,
    embedding (vector) and metadata (jsonb). The search and the filter both run in the database.

        PgVectorStore()                      the default database connection
        PgVectorStore('pgsql')               a connection by its name in config/database.py
        PgVectorStore(connection)            anything with select(sql, bindings) and statement(sql, bindings)

    VenomORM is imported only when a store is used, so the package does not need it otherwise.
    """

    def __init__(this, connection: Any = None, registry: str = "ai_vector_indexes", approximate: bool = True) -> None:
        this._connection = connection
        this.registry = _checkIndexName(registry)
        # True: an HNSW index is made with each table, so a search does not read every row
        this.approximate = approximate
        this._known: dict[str, tuple[int, str]] = {}
        this._ready = False

    def connection(this) -> Any:
        if this._connection is None or isinstance(this._connection, str):
            from venomorm import DB

            return DB.connection(this._connection)
        return this._connection

    def _prepare(this) -> Any:
        connection = this.connection()
        if not this._ready:
            connection.statement("CREATE EXTENSION IF NOT EXISTS vector")
            connection.statement(f'CREATE TABLE IF NOT EXISTS "{this.registry}" '
                                 "(name TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, metric TEXT NOT NULL)")
            this._ready = True
        return connection

    def _settings(this, index: str) -> tuple[int, str]:
        _checkIndexName(index)
        if index not in this._known:
            rows = this._prepare().select(f'SELECT dimensions, metric FROM "{this.registry}" WHERE name = ?', [index])
            if not rows:
                raise _missing(index)
            this._known[index] = (int(rows[0]["dimensions"]), str(rows[0]["metric"]))
        return this._known[index]

    def createIndex(this, index: str, dimensions: int, metric: str = COSINE) -> None:
        _checkIndexName(index)
        _checkMetric(metric)
        try:
            existing, _metric = this._settings(index)
        except ValueError:
            existing = None
        if existing is not None:
            if existing != int(dimensions):
                raise ValueError(f"The index '{index}' already exists with vectors of size {existing}, not {dimensions}.")
            return
        connection = this._prepare()
        connection.statement(f'CREATE TABLE IF NOT EXISTS "{index}" (id TEXT PRIMARY KEY, embedding vector({int(dimensions)}) NOT NULL, '
                             "metadata JSONB NOT NULL DEFAULT '{}'::jsonb)")
        if this.approximate:
            connection.statement(f'CREATE INDEX IF NOT EXISTS "{index}_embedding_index" ON "{index}" '
                                 f"USING hnsw (embedding {_PG_OPERATOR_CLASSES[metric]})")
        connection.statement(f'INSERT INTO "{this.registry}" (name, dimensions, metric) VALUES (?, ?, ?) ON CONFLICT (name) DO NOTHING',
                             [index, int(dimensions), metric])
        this._known[index] = (int(dimensions), metric)

    def upsert(this, index: str, vectors: list[list[float]], metadata: list[dict[str, Any]] | None = None,
               ids: list[str] | None = None) -> list[str]:
        dimensions, _metric = this._settings(index)
        entries = _prepared(vectors, metadata, ids, dimensions, index)
        connection = this.connection()
        for entryId, vector, entryMetadata in entries:
            connection.statement(
                f'INSERT INTO "{index}" (id, embedding, metadata) VALUES (?, ?::vector, ?::jsonb) '
                "ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding, metadata = EXCLUDED.metadata",
                [entryId, _vectorText(vector), json.dumps(entryMetadata, default=str)])
        return [entryId for entryId, _vector, _metadata in entries]

    def query(this, index: str, vector: list[float], topK: int = 10, filter: dict[str, Any] | None = None,
              includeVectors: bool = False, minScore: float | None = None) -> list[VectorMatch]:
        dimensions, metric = this._settings(index)
        if len(vector) != dimensions:
            raise ValueError(f"The index '{index}' holds vectors of size {dimensions}; the query has size {len(vector)}.")
        distance = f"embedding {_PG_OPERATORS[metric]} ?::vector"
        score = _PG_SCORES[metric].format(distance=distance)
        columns = "id, metadata, " + ("embedding::text AS embedding, " if includeVectors else "") + f"{score} AS score"
        vectorText = _vectorText(vector)
        bindings: list[Any] = [vectorText]
        conditions = []
        where, whereBindings = filterSql(filter)
        if where:
            conditions.append(where)
            bindings.extend(whereBindings)
        if minScore is not None:
            conditions.append(f"{score} >= ?")
            bindings.extend([vectorText, float(minScore)])
        sql = f'SELECT {columns} FROM "{index}"' + (" WHERE " + " AND ".join(conditions) if conditions else "") \
            + f" ORDER BY {distance} LIMIT ?"
        bindings.extend([vectorText, int(topK)])
        matches = []
        for row in this.connection().select(sql, bindings):
            stored = row.get("metadata") or {}
            matches.append(VectorMatch(
                str(row["id"]), float(row["score"]), json.loads(stored) if isinstance(stored, str) else dict(stored),
                [float(number) for number in json.loads(row["embedding"])] if includeVectors else None))
        return matches

    def delete(this, index: str, ids: list[str] | None = None, filter: dict[str, Any] | None = None) -> int:
        if ids is None and not filter:
            raise ValueError("Give ids, a filter, or both. To empty an index, delete it with deleteIndex().")
        this._settings(index)
        conditions, bindings = [], []
        if ids is not None:
            if not ids:
                return 0
            conditions.append("id IN (" + ", ".join("?" for _id in ids) + ")")
            bindings.extend(str(entryId) for entryId in ids)
        where, whereBindings = filterSql(filter)
        if where:
            conditions.append(where)
            bindings.extend(whereBindings)
        connection = this.connection()
        sql = f'DELETE FROM "{index}" WHERE ' + " AND ".join(conditions)
        remove = getattr(connection, "delete", None)
        if callable(remove):
            return int(remove(sql, bindings) or 0)
        connection.statement(sql, bindings)
        return 0

    def deleteIndex(this, index: str) -> None:
        _checkIndexName(index)
        connection = this._prepare()
        connection.statement(f'DROP TABLE IF EXISTS "{index}"')
        connection.statement(f'DELETE FROM "{this.registry}" WHERE name = ?', [index])
        this._known.pop(index, None)

    def listIndexes(this) -> list[str]:
        return [str(row["name"]) for row in this._prepare().select(f'SELECT name FROM "{this.registry}" ORDER BY name')]

    def describeIndex(this, index: str) -> dict[str, Any]:
        dimensions, metric = this._settings(index)
        rows = this.connection().select(f'SELECT COUNT(*) AS entries FROM "{index}"')
        return {"dimensions": dimensions, "metric": metric, "count": int(rows[0]["entries"]) if rows else 0}

    def hasIndex(this, index: str) -> bool:
        try:
            this._settings(index)
        except ValueError:
            return False
        return True


def _vectorText(vector: list[float]) -> str:
    """A vector the way pgvector reads it: '[0.1,0.2,0.3]'."""
    return "[" + ",".join(repr(float(number)) for number in vector) + "]"


def filterSql(filter: dict[str, Any] | None, column: str = "metadata") -> tuple[str, list[Any]]:
    """A filter as a PostgreSQL condition on a jsonb column, with its bindings. Values are
    always bound, never written into the SQL."""
    if not filter:
        return "", []
    parts: list[str] = []
    bindings: list[Any] = []
    for key, condition in filter.items():
        if key in ("$and", "$or"):
            inner = [filterSql(part, column) for part in condition]
            inner = [(sql, values) for sql, values in inner if sql]
            if not inner:
                continue
            parts.append("(" + (" AND " if key == "$and" else " OR ").join(sql for sql, _values in inner) + ")")
            for _sql, values in inner:
                bindings.extend(values)
        elif key == "$not":
            sql, values = filterSql(condition, column)
            if sql:
                parts.append(f"NOT ({sql})")
                bindings.extend(values)
        elif key.startswith("$"):
            raise ValueError(f"'{key}' is not a filter word. Use $and, $or or $not around field conditions.")
        else:
            sql, values = _fieldSql(key, condition, column)
            parts.append(sql)
            bindings.extend(values)
    return " AND ".join(parts), bindings


def _fieldSql(path: str, condition: Any, column: str) -> tuple[str, list[Any]]:
    def holds(value: Any) -> tuple[str, list[Any]]:
        # jsonb containment: true for an equal value, and for a list that has the value
        nested: Any = value
        for part in reversed(path.split(".")):
            nested = {part: nested}
        return f"{column} @> ?::jsonb", [json.dumps(nested, default=str)]

    if not (isinstance(condition, dict) and any(str(word).startswith("$") for word in condition)):
        return holds(condition)
    pathText = "{" + ",".join(path.split(".")) + "}"
    parts: list[str] = []
    bindings: list[Any] = []
    for word, wanted in condition.items():
        if word == "$eq":
            sql, values = holds(wanted)
        elif word == "$ne":
            sql, values = holds(wanted)
            sql = f"NOT ({sql})"
        elif word in ("$in", "$nin"):
            options = [holds(option) for option in wanted]
            sql = "(" + " OR ".join(option for option, _values in options) + ")" if options else "FALSE"
            values = [value for _option, optionValues in options for value in optionValues]
            if word == "$nin":
                sql = f"NOT {sql}"
        elif word == "$exists":
            sql, values = f"{column} #> ?::text[] IS " + ("NOT NULL" if wanted else "NULL"), [pathText]
        elif word in _PG_COMPARISONS:
            if isinstance(wanted, (int, float)) and not isinstance(wanted, bool):
                sql, values = f"({column} #>> ?::text[])::numeric {_PG_COMPARISONS[word]} ?", [pathText, wanted]
            else:
                sql, values = f"{column} #>> ?::text[] {_PG_COMPARISONS[word]} ?", [pathText, str(wanted)]
        else:
            raise ValueError(f"'{word}' is not a filter word. Use $eq, $ne, $in, $nin, $gt, $gte, $lt, $lte or $exists.")
        parts.append(sql)
        bindings.extend(values)
    return "(" + " AND ".join(parts) + ")", bindings
