import pytest

from venom_ai import (
    Ai,
    ConfigurationError,
    MemoryVectorStore,
    PgVectorStore,
    SqliteVectorStore,
    VectorMatch,
    matchesFilter,
)
from venom_ai.vectors import bothFilters, filterSql, similarity


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "memory":
        yield MemoryVectorStore()
    else:
        made = SqliteVectorStore(tmp_path / "vectors" / "store.sqlite")
        yield made
        made.close()


ARTICLES = [
    ("refunds", [1.0, 0.0, 0.0], {"text": "Refunds take five days.", "section": "billing", "year": 2024, "tags": ["money", "orders"]}),
    ("invoices", [0.9, 0.1, 0.0], {"text": "Invoices are sent monthly.", "section": "billing", "year": 2026, "pinned": True}),
    ("shipping", [0.0, 1.0, 0.0], {"text": "Shipping takes two days.", "section": "orders", "year": 2025, "author": {"name": "Ada"}}),
    ("returns", [0.0, 0.9, 0.1], {"text": "Returns are free.", "section": "orders", "year": 2023}),
]


def filled(store):
    store.createIndex("articles", dimensions=3)
    store.upsert("articles", [vector for _id, vector, _metadata in ARTICLES], [metadata for _id, _vector, metadata in ARTICLES],
                 [entryId for entryId, _vector, _metadata in ARTICLES])
    return store


def found(matches):
    return [match.id for match in matches]


def test_the_closest_entries_come_first(store):
    matches = filled(store).query("articles", [1.0, 0.05, 0.0], topK=2)
    assert found(matches) == ["refunds", "invoices"]
    assert matches[0].score > matches[1].score > 0.9
    assert matches[0].text == "Refunds take five days." and matches[0].metadata["section"] == "billing"
    assert matches[0].vector is None and matches[0].toDict()["id"] == "refunds"


def test_vectors_come_back_when_asked_for(store):
    match = filled(store).query("articles", [0.0, 1.0, 0.0], topK=1, includeVectors=True)[0]
    assert match.id == "shipping" and match.vector == [0.0, 1.0, 0.0]


def test_a_filter_narrows_the_search(store):
    filled(store)
    query = [1.0, 0.0, 0.0]
    assert found(store.query("articles", query, filter={"section": "orders"})) == ["shipping", "returns"]
    assert found(store.query("articles", query, filter={"section": {"$in": ["billing"]}})) == ["refunds", "invoices"]
    assert found(store.query("articles", query, filter={"section": {"$nin": ["billing"]}})) == ["shipping", "returns"]
    assert found(store.query("articles", query, filter={"year": {"$gte": 2025}})) == ["invoices", "shipping"]
    assert found(store.query("articles", query, filter={"year": {"$gt": 2023, "$lt": 2026}})) == ["refunds", "shipping"]
    assert found(store.query("articles", query, filter={"year": {"$lte": 2023}})) == ["returns"]
    assert found(store.query("articles", query, filter={"section": {"$ne": "billing"}, "year": 2025})) == ["shipping"]
    assert found(store.query("articles", query, filter={"$or": [{"pinned": True}, {"year": 2023}]})) == ["invoices", "returns"]
    assert found(store.query("articles", query, filter={"$and": [{"section": "billing"}, {"year": {"$lt": 2025}}]})) == ["refunds"]
    assert found(store.query("articles", query, filter={"$not": {"section": "billing"}})) == ["shipping", "returns"]
    assert found(store.query("articles", query, filter={"tags": "money"})) == ["refunds"]
    assert found(store.query("articles", query, filter={"author.name": "Ada"})) == ["shipping"]
    assert found(store.query("articles", query, filter={"pinned": {"$exists": True}})) == ["invoices"]
    assert store.query("articles", query, filter={"section": "nowhere"}) == []


def test_a_minimum_score_leaves_the_far_ones_out(store):
    assert found(filled(store).query("articles", [1.0, 0.0, 0.0], minScore=0.5)) == ["refunds", "invoices"]


def test_upserting_an_id_again_replaces_it(store):
    filled(store)
    store.upsert("articles", [[0.0, 0.0, 1.0]], [{"text": "Refunds now take three days."}], ["refunds"])
    assert store.describeIndex("articles") == {"dimensions": 3, "metric": "cosine", "count": 4}
    match = store.query("articles", [0.0, 0.0, 1.0], topK=1)[0]
    assert match.id == "refunds" and match.text == "Refunds now take three days."


def test_ids_are_made_when_none_are_given(store):
    store.createIndex("notes", 2)
    ids = store.upsert("notes", [[1.0, 0.0], [0.0, 1.0]])
    assert len(set(ids)) == 2 and store.describeIndex("notes")["count"] == 2
    assert store.query("notes", [1.0, 0.0], topK=1)[0].metadata == {}


def test_entries_are_deleted_by_id_and_by_filter(store):
    filled(store)
    assert store.delete("articles", ids=["refunds", "nothing"]) == 1
    assert store.delete("articles", filter={"section": "orders"}) == 2
    assert found(store.query("articles", [1.0, 0.0, 0.0])) == ["invoices"]
    assert store.delete("articles", ids=["invoices"], filter={"section": "orders"}) == 0
    with pytest.raises(ValueError, match="ids, a filter"):
        store.delete("articles")


def test_indexes_are_listed_and_deleted(store):
    filled(store)
    store.createIndex("notes", 2, metric="euclidean")
    assert store.listIndexes() == ["articles", "notes"] and store.hasIndex("notes") and not store.hasIndex("other")
    store.deleteIndex("articles")
    assert store.listIndexes() == ["notes"]
    with pytest.raises(ValueError, match="no vector index named 'articles'"):
        store.query("articles", [1.0, 0.0, 0.0])
    store.deleteIndex("never-made")


def test_making_an_index_twice_is_fine_unless_the_size_differs(store):
    store.createIndex("articles", 3)
    store.createIndex("articles", 3)
    with pytest.raises(ValueError, match="already exists"):
        store.createIndex("articles", 4)
    with pytest.raises(ValueError, match="not a valid index name"):
        store.createIndex("articles; drop table users", 3)
    with pytest.raises(ValueError, match="not a metric"):
        store.createIndex("other", 3, metric="manhattan")


def test_wrong_sizes_and_counts_are_reported(store):
    store.createIndex("articles", 3)
    with pytest.raises(ValueError, match="size 3; one of size 2"):
        store.upsert("articles", [[1.0, 0.0]])
    with pytest.raises(ValueError, match="one per vector"):
        store.upsert("articles", [[1.0, 0.0, 0.0]], metadata=[{}, {}])
    with pytest.raises(ValueError, match="one per vector"):
        store.upsert("articles", [[1.0, 0.0, 0.0]], ids=["a", "b"])
    with pytest.raises(ValueError, match="query has size 2"):
        store.query("articles", [1.0, 0.0])
    with pytest.raises(ValueError, match="no vector index"):
        store.upsert("missing", [[1.0, 0.0, 0.0]])


def test_other_metrics(store):
    store.createIndex("near", 2, metric="euclidean")
    store.upsert("near", [[0.0, 0.0], [3.0, 4.0]], ids=["origin", "far"])
    matches = store.query("near", [0.0, 0.0])
    assert found(matches) == ["origin", "far"] and matches[0].score == 1.0 and matches[1].score == pytest.approx(1 / 6)
    store.createIndex("dots", 2, metric="dotproduct")
    store.upsert("dots", [[1.0, 1.0], [5.0, 5.0]], ids=["small", "large"])
    assert found(store.query("dots", [1.0, 1.0])) == ["large", "small"]


def test_the_sqlite_store_keeps_its_entries_between_runs(tmp_path):
    path = tmp_path / "store.sqlite"
    first = filled(SqliteVectorStore(path))
    first.close()
    second = SqliteVectorStore(path)
    assert second.describeIndex("articles")["count"] == 4
    assert found(second.query("articles", [0.0, 1.0, 0.0], topK=1)) == ["shipping"]
    second.close()


def test_filters_on_their_own():
    metadata = {"section": "billing", "year": 2024, "tags": ["a", "b"], "pinned": False}
    assert matchesFilter(metadata, None) and matchesFilter(metadata, {})
    assert matchesFilter(metadata, {"section": {"$eq": "billing"}}) and not matchesFilter(metadata, {"missing": "x"})
    assert matchesFilter(metadata, {"missing": {"$ne": "x"}}) and matchesFilter(metadata, {"missing": {"$exists": False}})
    assert not matchesFilter(metadata, {"year": {"$gt": "2020"}})          # a number is not compared with text
    assert not matchesFilter(metadata, {"pinned": 0}) and matchesFilter(metadata, {"pinned": False})
    assert matchesFilter(metadata, {"tags": {"$in": ["b", "z"]}}) and matchesFilter(metadata, {"tags": ["a", "b"]})
    with pytest.raises(ValueError, match="not a filter word"):
        matchesFilter(metadata, {"year": {"$between": [1, 2]}})
    with pytest.raises(ValueError, match="not a filter word"):
        matchesFilter(metadata, {"$xor": []})
    assert bothFilters(None, None) is None and bothFilters({"a": 1}, None) == {"a": 1}
    assert bothFilters({"a": 1}, {"b": 2}) == {"$and": [{"a": 1}, {"b": 2}]}
    assert similarity([1.0, 0.0], [0.0, 0.0]) == 0.0


def test_the_store_comes_from_the_configuration(tmp_path):
    assert isinstance(Ai.vectors(), MemoryVectorStore) and Ai.vectors() is Ai.vectors()
    Ai.configure({"vectors": {"store": "sqlite", "path": str(tmp_path / "vectors.sqlite")}})
    assert isinstance(Ai.vectors(), SqliteVectorStore)
    Ai.vectors().close()
    Ai.configure({"vectors": {"store": "pgvector", "connection": "pgsql"}})
    assert isinstance(Ai.vectors(), PgVectorStore)
    Ai.configure({"vectors": {"store": "punch-cards"}})
    with pytest.raises(ConfigurationError, match="no vector store named 'punch-cards'"):
        Ai.vectors()
    own = MemoryVectorStore()
    assert Ai.useVectors(own).vectors() is own


# pgvector: the SQL it writes, against a connection that records it ------------------------------------

class RecordingConnection:
    def __init__(this):
        this.statements = []
        this.registry = {}
        this.rows = []

    def statement(this, sql, bindings=()):
        this.statements.append((sql, list(bindings)))
        if sql.startswith('INSERT INTO "ai_vector_indexes"'):
            this.registry[bindings[0]] = {"dimensions": bindings[1], "metric": bindings[2]}
        if sql.startswith('DELETE FROM "ai_vector_indexes"'):
            this.registry.pop(bindings[0], None)
        return True

    def select(this, sql, bindings=()):
        this.statements.append((sql, list(bindings)))
        if "FROM \"ai_vector_indexes\" WHERE name" in sql:
            return [this.registry[bindings[0]]] if bindings[0] in this.registry else []
        if sql.startswith('SELECT name FROM'):
            return [{"name": name} for name in sorted(this.registry)]
        if "COUNT(*)" in sql:
            return [{"entries": 7}]
        return this.rows

    def delete(this, sql, bindings=()):
        this.statements.append((sql, list(bindings)))
        return 2


def test_pgvector_makes_a_table_per_index():
    connection = RecordingConnection()
    store = PgVectorStore(connection)
    store.createIndex("articles", 3)
    store.createIndex("articles", 3)
    written = [sql for sql, _bindings in connection.statements if not sql.startswith("SELECT")]
    assert written[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert 'CREATE TABLE IF NOT EXISTS "articles" (id TEXT PRIMARY KEY, embedding vector(3) NOT NULL' in written[2]
    assert written[3] == 'CREATE INDEX IF NOT EXISTS "articles_embedding_index" ON "articles" USING hnsw (embedding vector_cosine_ops)'
    assert len(written) == 5
    assert store.listIndexes() == ["articles"] and store.hasIndex("articles") and not store.hasIndex("other")
    assert store.describeIndex("articles") == {"dimensions": 3, "metric": "cosine", "count": 7}
    with pytest.raises(ValueError, match="already exists"):
        store.createIndex("articles", 4)
    with pytest.raises(ValueError, match="not a valid index name"):
        store.createIndex('articles"; DROP TABLE users; --', 3)


def test_pgvector_upserts_and_searches_in_the_database():
    connection = RecordingConnection()
    store = PgVectorStore(connection)
    store.createIndex("articles", 2)
    assert store.upsert("articles", [[0.5, 1.0]], [{"section": "billing"}], ["refunds"]) == ["refunds"]
    sql, bindings = connection.statements[-1]
    assert sql.startswith('INSERT INTO "articles" (id, embedding, metadata) VALUES (?, ?::vector, ?::jsonb) ON CONFLICT (id) DO UPDATE')
    assert bindings == ["refunds", "[0.5,1.0]", '{"section": "billing"}']

    connection.rows = [{"id": "refunds", "metadata": '{"section": "billing", "text": "Refunds."}', "score": 0.93, "embedding": "[0.5,1.0]"}]
    matches = store.query("articles", [1.0, 0.0], topK=3, filter={"section": "billing", "year": {"$gte": 2024}},
                          includeVectors=True, minScore=0.2)
    sql, bindings = connection.statements[-1]
    assert sql == ('SELECT id, metadata, embedding::text AS embedding, 1 - (embedding <=> ?::vector) AS score FROM "articles" '
                   "WHERE metadata @> ?::jsonb AND ((metadata #>> ?::text[])::numeric >= ?) AND 1 - (embedding <=> ?::vector) >= ? "
                   "ORDER BY embedding <=> ?::vector LIMIT ?")
    assert bindings == ["[1.0,0.0]", '{"section": "billing"}', "{year}", 2024, "[1.0,0.0]", 0.2, "[1.0,0.0]", 3]
    assert sql.count("?") == len(bindings)
    assert matches == [VectorMatch("refunds", 0.93, {"section": "billing", "text": "Refunds."}, [0.5, 1.0])]

    connection.rows = [{"id": "refunds", "metadata": {"section": "billing"}, "score": 0.5}]
    assert store.query("articles", [1.0, 0.0])[0].metadata == {"section": "billing"}
    with pytest.raises(ValueError, match="query has size 3"):
        store.query("articles", [1.0, 0.0, 0.0])


def test_pgvector_deletes():
    connection = RecordingConnection()
    store = PgVectorStore(connection, approximate=False)
    store.createIndex("articles", 2, metric="euclidean")
    assert not any("hnsw" in sql for sql, _bindings in connection.statements)
    assert store.delete("articles", ids=["a", "b"], filter={"section": "billing"}) == 2
    assert connection.statements[-1] == ('DELETE FROM "articles" WHERE id IN (?, ?) AND metadata @> ?::jsonb', ["a", "b", '{"section": "billing"}'])
    assert store.delete("articles", ids=[]) == 0
    with pytest.raises(ValueError, match="ids, a filter"):
        store.delete("articles")
    connection.rows = []
    store.query("articles", [1.0, 0.0])
    assert "1 / (1 + (embedding <-> ?::vector)) AS score" in connection.statements[-1][0]
    store.deleteIndex("articles")
    assert connection.statements[-2][0] == 'DROP TABLE IF EXISTS "articles"' and store.listIndexes() == []
    with pytest.raises(ValueError, match="no vector index"):
        store.upsert("articles", [[1.0, 0.0]])


def test_filters_as_sql_never_write_a_value_into_the_statement():
    assert filterSql(None) == ("", [])
    assert filterSql({"author.name": "Ada"}) == ("metadata @> ?::jsonb", ['{"author": {"name": "Ada"}}'])
    assert filterSql({"section": {"$in": ["a", "b"]}}) == ("((metadata @> ?::jsonb OR metadata @> ?::jsonb))", ['{"section": "a"}', '{"section": "b"}'])
    assert filterSql({"section": {"$nin": ["a"]}}) == ("(NOT (metadata @> ?::jsonb))", ['{"section": "a"}'])
    assert filterSql({"section": {"$ne": "a"}}) == ("(NOT (metadata @> ?::jsonb))", ['{"section": "a"}'])
    assert filterSql({"name": {"$lt": "m"}}) == ("(metadata #>> ?::text[] < ?)", ["{name}", "m"])
    assert filterSql({"pinned": {"$exists": False}}) == ("(metadata #> ?::text[] IS NULL)", ["{pinned}"])
    assert filterSql({"$or": [{"a": 1}, {"$not": {"b": "x'; DROP TABLE users; --"}}]}) == (
        "(metadata @> ?::jsonb OR NOT (metadata @> ?::jsonb))", ['{"a": 1}', '{"b": "x\'; DROP TABLE users; --"}'])
    assert filterSql({"$and": [{"a": 1}, {"b": {"$gt": 2, "$lte": 9}}]}) == (
        "(metadata @> ?::jsonb AND ((metadata #>> ?::text[])::numeric > ? AND (metadata #>> ?::text[])::numeric <= ?))",
        ['{"a": 1}', "{b}", 2, "{b}", 9])
    with pytest.raises(ValueError, match="not a filter word"):
        filterSql({"a": {"$regex": "x"}})
