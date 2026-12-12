"""venom-ai inside a Venom app: config/ai.py, the queue, streamed responses and events.

Venom finds AiServiceProvider by itself (the `venom.providers` entry point), so installing the
package is all it takes. Nothing in this module is imported outside a Venom app.
"""

from __future__ import annotations

import importlib
import json
import logging
from collections.abc import Iterable, Iterator
from typing import Any

from venom_ai.manager import Ai
from venom_ai.messages import StreamEvent

log = logging.getLogger("venom_ai")


class AiServiceProvider:
    def __init__(this, app: Any) -> None:
        this.app = app

    def register(this) -> None:
        from venom.support.config import config

        Ai.resolveConfigUsing(lambda: this.appConfig(config))

    def boot(this) -> None:
        from venom.support.config import config

        settings = config("ai") or {}
        # 'tracing': {'exporters': ['log', 'file']} in config/ai.py turns tracing on
        if settings.get("tracing"):
            from venom_ai.tracing import Tracing

            Tracing.stop()
            Tracing.configure(settings["tracing"], storagePath=this.app.storagePath)
        # The playground: only while developing, and never when config/ai.py says 'playground': False
        if settings.get("playground", True) is not False:
            from venom_ai.playground import Playground, developing

            if developing(config):
                options = settings.get("playground") if isinstance(settings.get("playground"), dict) else {}
                this.playground = Playground(path=options.get("path") or "/ai/playground", config=config)
                this.playground.register()

    def appConfig(this, config: Any) -> dict[str, Any] | None:
        """config/ai.py when the app has one (`venom ai:install` writes it), else the defaults
        read from the environment. A file store, or a SQLite vector store, with no path keeps
        its files in storage/."""
        settings = config("ai")
        if not settings:
            return None
        memory = settings.get("memory") or {}
        if memory.get("store") == "file" and not memory.get("path"):
            settings = {**settings, "memory": {**memory, "path": str(this.app.storagePath("framework", "ai"))}}
        vectors = settings.get("vectors") or {}
        if vectors.get("store") == "sqlite" and not vectors.get("path"):
            settings = {**settings, "vectors": {**vectors, "path": str(this.app.storagePath("framework", "ai", "vectors.sqlite"))}}
        return settings


def streamResponse(events: Iterable[StreamEvent]) -> Any:
    """An agent's stream as a server-sent events response, for a controller to return:

        return streamResponse(SupportAgent().stream(request.input('message')))

    The browser reads it with EventSource or fetch. Each event is one JSON object: a piece of
    text, a tool starting or finishing, then 'done' with the full answer.
    """
    from starlette.responses import StreamingResponse

    return StreamingResponse(serverSentEvents(events), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-transform",
        # Proxies hold a response back to compress or buffer it; this asks nginx not to
        "X-Accel-Buffering": "no",
    })


def streamText(events: Iterable[StreamEvent]) -> Any:
    """An agent's stream as plain text, written as it arrives. For a client that only wants the
    words: a command line tool, a script, or a page that appends whatever it reads.

        return streamText(SupportAgent().stream(request.input('message')))
    """
    from starlette.responses import StreamingResponse

    def words() -> Iterator[str]:
        try:
            for event in events:
                if event.type == "text":
                    yield event.text
        except Exception:  # noqa: BLE001  (the response has started: the log has the detail)
            log.exception("An agent's stream failed")
            yield chr(10) + "[The assistant could not finish its answer.]"

    return StreamingResponse(words(), media_type="text/plain; charset=utf-8", headers={
        "Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"})


def serverSentEvents(events: Iterable[StreamEvent]) -> Iterator[str]:
    try:
        for event in events:
            yield f"data: {json.dumps(event.toDict(), default=str)}\n\n"
    except Exception:  # noqa: BLE001  (the response has started: the browser is told, the log has the detail)
        log.exception("An agent's stream failed")
        yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant could not finish its answer.'})}\n\n"


def _jobBase() -> Any:
    from venom.queue import Job

    return Job


class RunAgent(_jobBase()):
    """An agent run on the queue: SupportAgent().queue('Summarise ticket 81').

    The job carries the agent's class path and the message, never the agent itself, so it can
    be stored by any queue driver. Give then= a 'module.function' path to be handed the
    AgentResponse when the run is over.
    """

    def __init__(this, agentClass: str, text: str, conversationId: str | None = None, then: str | None = None) -> None:
        this.agentClass = agentClass
        this.text = text
        this.conversationId = conversationId
        this.then = then

    def handle(this) -> Any:
        agent = _resolve(this.agentClass)()
        if this.conversationId:
            agent.conversation(this.conversationId)
        response = agent.prompt(this.text)
        if this.then:
            _resolve(this.then)(response)
        return response


def _resolve(path: str) -> Any:
    module, _, name = path.rpartition(".")
    target = importlib.import_module(module)
    for part in name.split("."):
        target = getattr(target, part)
    return target
