"""Conversations and workflow runs saved by several requests at the same moment.

The database tests run on SQLite. Set AI_TEST_DATABASES to a JSON list of connection settings
to run them on other databases too."""

import json
import os
import sys
import threading
from contextlib import contextmanager

import pytest

from venom_ai import DatabaseStore, FileStore
from venom_ai.messages import Message
from venom_ai.workflows import FileRunStore

DATABASES = [{"driver": "sqlite"}, *json.loads(os.environ.get("AI_TEST_DATABASES", "[]"))]


def together(count, action):
    """Run action(number) in `count` threads that start at the same moment; return what they raised."""
    start, errors = threading.Barrier(count), []

    def run(number):
        try:
            start.wait()
            action(number)
        except Exception as error:  # noqa: BLE001
            errors.append(error)
        finally:
            # Each thread opens connections of its own, and a server takes only so many
            orm = sys.modules.get("venomorm")
            for connection in list(orm.DB._connections.values()) if orm else []:
                connection.disconnect()

    threads = [threading.Thread(target=run, args=(number,)) for number in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


def said(number):
    """A conversation long enough that a half-written one would show."""
    return [Message.user(f"{number} " * 2000), Message.assistant(f"answer {number}")]


@contextmanager
def openDatabase(settings, tmp_path):
    venomorm = pytest.importorskip("venomorm")
    settings = dict(settings)
    if settings["driver"] == "sqlite":
        settings["database"] = str(tmp_path / "ai.sqlite")
    venomorm.DB._connections.clear()
    venomorm.DB.configure({"default": "main", "connections": {"main": settings}})
    venomorm.Schema.dropIfExists("ai_conversations")
    with venomorm.Schema.create("ai_conversations") as table:
        table.string("id").primary()
        table.string("agent").nullable().index()
        table.longText("messages")
        table.integer("updated_at").index()
    yield venomorm.DB
    venomorm.Schema.dropIfExists("ai_conversations")
    for connection in list(venomorm.DB._connections.values()):
        connection.disconnect()
    venomorm.DB._connections.clear()


@pytest.fixture(params=DATABASES, ids=lambda settings: settings["driver"])
def database(request, tmp_path):
    with openDatabase(request.param, tmp_path) as opened:
        yield opened


class LateStore(DatabaseStore):
    """Looks for the conversation a moment before another request saves it."""

    looked = False

    def query(this):
        query = super().query()
        where = query.where

        def lookedTooEarly(*arguments):
            found = where(*arguments)
            if not this.looked:
                this.looked = True
                found.exists = lambda: False
            return found

        query.where = lookedTooEarly
        return query


def test_a_new_conversation_can_be_saved_by_several_requests_at_once(database):
    store = DatabaseStore()
    for round in range(15):
        assert together(6, lambda number: store.save(f"chat{round}", said(number), "Support")) == []
        assert store.load(f"chat{round}") in [said(number) for number in range(6)]
    assert database.table("ai_conversations").count() == 15


def test_the_request_that_comes_second_still_saves_its_conversation(database):
    DatabaseStore().save("chat", said(1))
    LateStore().save("chat", said(2))
    assert DatabaseStore().load("chat") == said(2)
    assert database.table("ai_conversations").count() == 1


def test_the_same_conversation_saved_twice_at_once_is_not_an_error(database):
    for round in range(10):
        assert together(6, lambda number: DatabaseStore().save(f"same{round}", said(1))) == []
    assert database.table("ai_conversations").count() == 10


def test_coming_second_does_not_break_the_transaction_around_it(database):
    DatabaseStore().save("chat", said(1))
    with database.transaction():
        LateStore().save("chat", said(2))
        DatabaseStore().save("other", said(3))
    assert DatabaseStore().load("chat") == said(2) and DatabaseStore().load("other") == said(3)


def test_a_conversation_that_cannot_be_saved_is_reported(database):
    with pytest.raises(Exception, match="(?i)no_such_table"):
        DatabaseStore("no_such_table").save("chat", said(1))


def test_a_file_conversation_survives_saves_and_reads_at_once(tmp_path):
    store = FileStore(tmp_path / "ai")
    store.save("chat", said(0))
    possible = [said(number) for number in range(6)]
    seen = []

    def use(number):
        for _ in range(25):
            store.save("chat", said(number))
            seen.append(store.load("chat"))

    assert together(6, use) == []
    assert all(conversation in possible for conversation in seen)
    assert [file.name for file in (tmp_path / "ai").iterdir()] == ["chat.json"]


def test_a_workflow_run_survives_saves_and_reads_at_once(tmp_path):
    store = FileRunStore(tmp_path / "runs")
    possible = [{"step": str(number) * 4000} for number in range(6)]
    store.save("run", possible[0])
    seen = []

    def use(number):
        for _ in range(25):
            store.save("run", possible[number])
            seen.append(store.load("run"))

    assert together(6, use) == []
    assert all(snapshot in possible for snapshot in seen)
    assert [file.name for file in (tmp_path / "runs").iterdir()] == ["run.json"]


@pytest.mark.parametrize("store", [FileStore, FileRunStore])
def test_a_save_that_fails_leaves_the_last_one_and_no_loose_file(store, tmp_path, monkeypatch):
    kept = store(tmp_path)
    first = said(1) if store is FileStore else {"step": "1"}
    kept.save("one", first)

    def full(*arguments):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", full)
    with pytest.raises(OSError, match="disk full"):
        kept.save("one", said(2) if store is FileStore else {"step": "2"})
    assert kept.load("one") == first
    assert [file.name for file in tmp_path.iterdir()] == ["one.json"]
