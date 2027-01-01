"""Where conversations are kept between requests.

An agent that is given a conversation id loads the earlier messages before it answers and
saves the new ones after. Three stores come with the package: memory (tests and scripts),
file (one JSON file per conversation) and database (a table, through VenomORM).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Callable

from venom_ai.messages import TOOL, USER, Message


def whenFree(action: Callable[[], Any]) -> Any:
    """Run an action on a file, waiting up to two seconds while another request holds it.
    Windows refuses to read or replace a file in the moment somebody else has it open."""
    limit = time.monotonic() + 2
    while True:
        try:
            return action()
        except PermissionError:
            if os.name != "nt" or time.monotonic() > limit:
                raise
            time.sleep(0.002)


def writeWhole(target: Path, text: str) -> None:
    """Write beside the file and move it into place, so a reader never sees half a file. Each
    write has a name of its own: two requests saving the same file do not touch each other's."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.{secrets.token_hex(4)}.partial")
    try:
        partial.write_text(text, encoding="utf-8")
        whenFree(lambda: os.replace(partial, target))
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


class FileLock:
    """Held by one request at a time, on this server. The operating system lets go of it when
    the program ends, so one that crashed never leaves it locked."""

    def __init__(this, path: Path) -> None:
        this.path = path
        this.file: Any = None

    def __enter__(this) -> FileLock:
        this.path.parent.mkdir(parents=True, exist_ok=True)
        this.file = open(this.path, "a+b")  # noqa: SIM115  (closed in __exit__)
        try:
            limit = time.monotonic() + 10
            while not this.taken():
                if time.monotonic() > limit:
                    raise TimeoutError(f"Another request has held {this.path} for ten seconds.")
                time.sleep(0.002)
        except BaseException:
            this.file.close()
            raise
        return this

    def taken(this) -> bool:
        this.file.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(this.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(this.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError):
            return False
        return True

    def __exit__(this, *_error: Any) -> None:
        if os.name == "nt":
            import msvcrt

            this.file.seek(0)
            msvcrt.locking(this.file.fileno(), msvcrt.LK_UNLCK, 1)
        this.file.close()


class ConversationStore:
    """The contract: load, save and forget the messages of one conversation, and update them."""

    def load(this, conversationId: str) -> list[Message]:
        raise NotImplementedError

    def save(this, conversationId: str, messages: list[Message], agent: str = "") -> None:
        raise NotImplementedError

    def forget(this, conversationId: str) -> None:
        raise NotImplementedError

    def update(this, conversationId: str, change: Callable[[list[Message]], list[Message]], agent: str = "") -> list[Message]:
        """Load the messages, change them and save them, and return what was saved. The stores
        that come with the package do it in one step, so that no other request can save in
        between. This one does not: a store of your own should override it if it can. `change`
        may be called more than once."""
        messages = change(this.load(conversationId))
        this.save(conversationId, messages, agent)
        return messages


def updateStored(store: Any, conversationId: str, change: Callable[[list[Message]], list[Message]], agent: str = "") -> list[Message]:
    """store.update(), also for a store of the application's own that does not have it."""
    update = getattr(store, "update", None)
    return update(conversationId, change, agent) if update else ConversationStore.update(store, conversationId, change, agent)


class MemoryStore(ConversationStore):
    """Kept in the process. Gone when it ends: for tests, scripts and the console."""

    def __init__(this) -> None:
        this.conversations: dict[str, list[dict[str, Any]]] = {}
        this._lock = threading.RLock()

    def load(this, conversationId: str) -> list[Message]:
        with this._lock:
            return [Message.fromDict(stored) for stored in this.conversations.get(conversationId, [])]

    def save(this, conversationId: str, messages: list[Message], agent: str = "") -> None:
        with this._lock:
            this.conversations[conversationId] = [message.toDict() for message in messages]

    def forget(this, conversationId: str) -> None:
        with this._lock:
            this.conversations.pop(conversationId, None)

    def update(this, conversationId: str, change: Callable[[list[Message]], list[Message]], agent: str = "") -> list[Message]:
        with this._lock:
            return super().update(conversationId, change, agent)


class FileStore(ConversationStore):
    """One JSON file per conversation in a folder, storage/framework/ai in a Venom app."""

    def __init__(this, folder: str | Path) -> None:
        this.folder = Path(folder)

    def path(this, conversationId: str) -> Path:
        # A conversation id may come from a URL: only safe characters reach the file system
        return this.folder / (re.sub(r"[^A-Za-z0-9_.-]", "_", conversationId)[:150] + ".json")

    def load(this, conversationId: str) -> list[Message]:
        try:
            stored = json.loads(whenFree(lambda: this.path(conversationId).read_text(encoding="utf-8")))
        except (FileNotFoundError, ValueError):
            return []
        return [Message.fromDict(entry) for entry in stored.get("messages", [])]

    def save(this, conversationId: str, messages: list[Message], agent: str = "") -> None:
        payload = {"agent": agent, "updated_at": int(time.time()), "messages": [message.toDict() for message in messages]}
        writeWhole(this.path(conversationId), json.dumps(payload, default=str))

    def forget(this, conversationId: str) -> None:
        if not this.path(conversationId).exists():
            return
        with this.lock(conversationId):
            whenFree(lambda: this.path(conversationId).unlink(missing_ok=True))

    def lock(this, conversationId: str) -> FileLock:
        # A fixed number of lock files shared by all conversations, so they do not pile up
        slot = zlib.crc32(this.path(conversationId).name.encode()) % 64
        return FileLock(this.folder / ".locks" / f"{slot:02d}")

    def update(this, conversationId: str, change: Callable[[list[Message]], list[Message]], agent: str = "") -> list[Message]:
        with this.lock(conversationId):
            return super().update(conversationId, change, agent)


class DatabaseStore(ConversationStore):
    """A table through VenomORM's DB facade: id, agent, messages (JSON text), updated_at.
    `venom ai:install` publishes the migration that creates it."""

    def __init__(this, table: str = "ai_conversations", connection: str | None = None) -> None:
        this.table = table
        this.connection = connection

    def database(this) -> Any:
        from venomorm import DB

        return DB.connection(this.connection) if this.connection else DB

    def query(this) -> Any:
        return this.database().table(this.table)

    def load(this, conversationId: str) -> list[Message]:
        return this.messagesIn(this.query().where("id", conversationId).first())

    @staticmethod
    def messagesIn(row: Any) -> list[Message]:
        if row is None:
            return []
        stored = row["messages"] if isinstance(row, dict) else getattr(row, "messages", "[]")
        try:
            return [Message.fromDict(entry) for entry in json.loads(stored or "[]")]
        except ValueError:
            return []

    def save(this, conversationId: str, messages: list[Message], agent: str = "") -> None:
        values = this.values(messages, agent)
        if this.query().where("id", conversationId).exists():
            this.query().where("id", conversationId).update(values)
            return
        try:
            # In a transaction of its own: on Postgres a refused insert would otherwise end the
            # one the application may have open around this call
            with this.database().transaction():
                this.query().insert({"id": conversationId, **values})
        except Exception:  # noqa: BLE001  (another request saved this conversation first)
            # MySQL counts only the rows that changed, so a count of 0 alone does not mean "not there"
            saved = this.query().where("id", conversationId)
            if not saved.update(values) and not saved.exists():
                raise

    def forget(this, conversationId: str) -> None:
        this.query().where("id", conversationId).delete()

    @staticmethod
    def values(messages: list[Message], agent: str) -> dict[str, Any]:
        return {"agent": agent, "messages": json.dumps([message.toDict() for message in messages], default=str),
                "updated_at": int(time.time())}

    def update(this, conversationId: str, change: Callable[[list[Message]], list[Message]], agent: str = "") -> list[Message]:
        known = this.query().where("id", conversationId).exists()
        refused: Exception | None = None
        for _ in range(5):
            if known:
                changed = this.updateRow(conversationId, change, agent)
                if changed is not None:
                    return changed
            messages = change([])
            try:
                with this.database().transaction():
                    this.query().insert({"id": conversationId, **this.values(messages, agent)})
                return messages
            except Exception as error:  # noqa: BLE001  (another request saved this conversation first)
                refused, known = error, True
        assert refused is not None
        raise refused

    def updateRow(this, conversationId: str, change: Callable[[list[Message]], list[Message]], agent: str) -> list[Message] | None:
        """Change a conversation that is there, or return None when it is not."""
        with this.database().transaction():
            # Written to before it is read: that locks the row on every database, and on SQLite,
            # which has no row locks, keeps other writers out until this is done
            this.query().where("id", conversationId).update({"updated_at": int(time.time())})
            row = this.query().where("id", conversationId).lockForUpdate().first()
            if row is None:
                return None
            messages = change(this.messagesIn(row))
            this.query().where("id", conversationId).update(this.values(messages, agent))
            return messages


def trimHistory(messages: list[Message], keep: int | None) -> list[Message]:
    """The last `keep` messages, starting at a user's message. A cut is never made between a
    tool call and its result: providers reject a result whose call is missing."""
    if not keep or len(messages) <= keep:
        return messages
    start = len(messages) - keep
    while start < len(messages) and messages[start].role != USER:
        start += 1
    trimmed = messages[start:]
    return trimmed if trimmed and trimmed[0].role != TOOL else messages
