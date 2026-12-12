"""Tracing: see what an agent did, step by step, and how long each step took.

    from venom_ai import Tracing

    Tracing.toFile('storage/logs/ai-traces.jsonl')     # one JSON line per span
    Tracing.toLog()                                     # one log line per span
    Tracing.toOpenTelemetry()                           # your OpenTelemetry setup

One run of an agent is one trace. Inside it there is a span for the run, a span for every
call to the model (model, tokens, how long it took) and a span for every tool call. An agent
asked by another agent appears under the tool call that asked it.

Nothing is recorded, and nothing is slowed down, until an exporter is added.

Other features open their own spans with Tracing.span():

    with Tracing.span('charge the card', kind='workflow', order=order.id) as span:
        ...
        span.set('amount', 4200)

An agent that runs inside that block appears under it in the same trace.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from venom_ai.manager import Ai

log = logging.getLogger("venom_ai.trace")

AGENT = "agent"
MODEL = "model"
TOOL = "tool"

# How much of a prompt, an answer or a tool result is kept on a span.
CONTENT_LIMIT = 2000


@dataclass
class Span:
    """One timed step of a trace. kind is 'agent', 'model', 'tool', or a word of your own."""

    traceId: str
    spanId: str
    name: str
    kind: str = ""
    parentId: str | None = None
    startedAt: float = 0.0          # seconds since 1970, as time.time() gives them
    endedAt: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ok"              # 'ok' or 'error'
    error: str = ""

    @property
    def duration(this) -> float:
        """How long the step took, in milliseconds. A span still open counts up to now."""
        return round(((this.endedAt if this.endedAt is not None else time.time()) - this.startedAt) * 1000, 3)

    def set(this, name: str, value: Any) -> Span:
        this.attributes[name] = value
        return this

    def event(this, name: str, **details: Any) -> Span:
        """Something that happened at one moment inside the step: a retry, a failover."""
        this.events.append({"name": name, "at": time.time(), **details})
        return this

    def fail(this, error: Any) -> Span:
        this.status = "error"
        this.error = error if isinstance(error, str) else f"{type(error).__name__}: {error}"
        return this

    def toDict(this) -> dict[str, Any]:
        return {"traceId": this.traceId, "spanId": this.spanId, "parentId": this.parentId, "name": this.name,
                "kind": this.kind, "startedAt": this.startedAt, "endedAt": this.endedAt, "duration": this.duration,
                "status": this.status, "error": this.error, "attributes": this.attributes, "events": this.events}


class Exporter:
    """Where finished spans go. Write export(); start() is for an exporter that has to know a
    span the moment it opens."""

    def start(this, span: Span) -> None:
        pass

    def export(this, span: Span) -> None:
        raise NotImplementedError

    def shutdown(this) -> None:
        pass


class MemoryExporter(Exporter):
    """Keeps spans in a list, for tests and for the playground. limit keeps only the newest."""

    def __init__(this, limit: int | None = None) -> None:
        this.spans: list[Span] = []
        this.limit = limit
        this._lock = threading.Lock()

    def export(this, span: Span) -> None:
        with this._lock:
            this.spans.append(span)
            if this.limit is not None and len(this.spans) > this.limit:
                del this.spans[: len(this.spans) - this.limit]

    def clear(this) -> None:
        with this._lock:
            this.spans.clear()

    def named(this, name: str) -> list[Span]:
        return [span for span in list(this.spans) if span.name == name]

    def ofKind(this, kind: str) -> list[Span]:
        return [span for span in list(this.spans) if span.kind == kind]

    def traces(this) -> list[list[Span]]:
        """The spans grouped by trace, oldest trace first, each in the order its steps began."""
        grouped: dict[str, list[Span]] = {}
        for span in list(this.spans):
            grouped.setdefault(span.traceId, []).append(span)
        ordered = [sorted(spans, key=lambda span: span.startedAt) for spans in grouped.values()]
        return sorted(ordered, key=lambda spans: spans[0].startedAt)

    def assertTraced(this, kind: str, name: str | None = None) -> None:
        found = [span for span in this.ofKind(kind) if name is None or span.name == name]
        assert found, f"No '{kind}' span" + (f" named {name!r}" if name else "") + \
            f" was recorded. Recorded: {[(span.kind, span.name) for span in this.spans]!r}"

    def assertNothingTraced(this) -> None:
        assert not this.spans, f"{len(this.spans)} span(s) were recorded, none were expected."


class LogExporter(Exporter):
    """One log line per span, on the 'venom_ai.trace' logger or one you pass."""

    def __init__(this, logger: logging.Logger | None = None, level: int = logging.INFO) -> None:
        this.logger = logger or log
        this.level = level

    def export(this, span: Span) -> None:
        this.logger.log(logging.ERROR if span.status == "error" else this.level, "%s", oneLine(span))


class ConsoleExporter(Exporter):
    """One line per span on the terminal (standard error), for a script or a quick look."""

    def export(this, span: Span) -> None:
        import sys

        print(oneLine(span), file=sys.stderr)


def oneLine(span: Span) -> str:
    """'[1f0c9a2e] model step 1 812.4ms model=... inputTokens=...': a span a person can read."""
    details = " ".join(f"{name}={value}" for name, value in span.attributes.items()
                       if name not in ("input", "output") and value is not None and not isinstance(value, (dict, list)))
    failed = f" error={span.error!r}" if span.status == "error" else ""
    return f"[{span.traceId[:8]}] {span.kind or 'span'} {span.name} {span.duration:.1f}ms {details}{failed}".rstrip()


class FileExporter(Exporter):
    """Appends one JSON object per span to a file: easy to tail, grep and load."""

    def __init__(this, path: str | Path) -> None:
        this.path = Path(path)
        this._lock = threading.Lock()

    def export(this, span: Span) -> None:
        line = json.dumps(span.toDict(), default=str, ensure_ascii=False)
        with this._lock:
            this.path.parent.mkdir(parents=True, exist_ok=True)
            with this.path.open("a", encoding="utf-8", newline="\n") as file:
                file.write(line + "\n")


class OpenTelemetryExporter(Exporter):
    """Sends spans to OpenTelemetry: pip install venom-ai[otel].

    It uses the tracer provider your app already set up, so spans go wherever that sends them
    (Jaeger, Tempo, Honeycomb, Datadog, Langfuse and the rest). Attribute names follow
    OpenTelemetry's conventions for generative AI. Pass tracer= to use a tracer of your own.
    """

    OPERATIONS = {AGENT: "invoke_agent", MODEL: "chat", TOOL: "execute_tool"}

    def __init__(this, tracer: Any = None, name: str = "venom_ai") -> None:
        if tracer is None:
            try:
                from opentelemetry import trace
            except ImportError as error:
                raise RuntimeError(
                    "The OpenTelemetry exporter needs OpenTelemetry's package. Install it with: pip install venom-ai[otel]") from error
            tracer = trace.get_tracer(name)
        this.tracer = tracer
        this._open: dict[str, Any] = {}
        this._lock = threading.Lock()

    def start(this, span: Span) -> None:
        from opentelemetry import trace

        with this._lock:
            parent = this._open.get(span.parentId or "")
        context = trace.set_span_in_context(parent) if parent is not None else None
        started = this.tracer.start_span(span.name, context=context, start_time=int(span.startedAt * 1_000_000_000))
        with this._lock:
            this._open[span.spanId] = started

    def export(this, span: Span) -> None:
        from opentelemetry.trace import Status, StatusCode

        with this._lock:
            started = this._open.pop(span.spanId, None)
        if started is None:
            return
        for name, value in this.attributesOf(span).items():
            started.set_attribute(name, value)
        for event in span.events:
            details = {name: _plainValue(value) for name, value in event.items() if name not in ("name", "at")}
            started.add_event(event["name"], attributes=details, timestamp=int(event["at"] * 1_000_000_000))
        if span.status == "error":
            started.set_status(Status(StatusCode.ERROR, span.error))
        started.end(end_time=int((span.endedAt or time.time()) * 1_000_000_000))

    def attributesOf(this, span: Span) -> dict[str, Any]:
        """A span's attributes under the names OpenTelemetry's tools look for."""
        names = {"agent": "gen_ai.agent.name", "provider": "gen_ai.provider.name", "model": "gen_ai.response.model",
                 "requestedModel": "gen_ai.request.model", "inputTokens": "gen_ai.usage.input_tokens",
                 "outputTokens": "gen_ai.usage.output_tokens", "tool": "gen_ai.tool.name", "callId": "gen_ai.tool.call.id",
                 "conversationId": "gen_ai.conversation.id", "stopReason": "venom_ai.stop_reason"}
        attributes: dict[str, Any] = {}
        if span.kind in this.OPERATIONS:
            attributes["gen_ai.operation.name"] = this.OPERATIONS[span.kind]
        for name, value in span.attributes.items():
            if value is None or value == "":
                continue
            attributes[names.get(name, f"venom_ai.{name}")] = _plainValue(value)
        return attributes


def _plainValue(value: Any) -> Any:
    """OpenTelemetry attributes are text, numbers and booleans. Anything else is written as JSON."""
    return value if isinstance(value, (str, bool, int, float)) else json.dumps(value, default=str)


class Tracer:
    """Opens and closes spans and hands the finished ones to the exporters. Use the shared
    instance, Tracing."""

    def __init__(this) -> None:
        this.exporters: list[Exporter] = []
        # False keeps prompts, answers, tool arguments and tool results out of the spans
        this.content = True
        this._local = threading.local()
        this._lock = threading.Lock()
        this._runs: dict[int, Span] = {}
        this._modelCalls: dict[int, Span] = {}
        this._toolCalls: dict[tuple[int, str], Span] = {}

    # Setting up ---------------------------------------------------------------------------------

    @property
    def active(this) -> bool:
        return bool(this.exporters)

    def export(this, exporter: Exporter) -> Exporter:
        """Add an exporter. Returns it, so a test can keep the MemoryExporter it added."""
        this.exporters.append(exporter)
        return exporter

    def toFile(this, path: str | Path) -> Exporter:
        return this.export(FileExporter(path))

    def toLog(this, logger: logging.Logger | None = None, level: int = logging.INFO) -> Exporter:
        return this.export(LogExporter(logger, level))

    def toConsole(this) -> Exporter:
        return this.export(ConsoleExporter())

    def toOpenTelemetry(this, tracer: Any = None) -> Exporter:
        return this.export(OpenTelemetryExporter(tracer))

    def fake(this) -> MemoryExporter:
        """Record spans in memory and nowhere else, for a test: returns the MemoryExporter."""
        this.stop()
        memory = MemoryExporter()
        this.exporters.append(memory)
        return memory

    def withoutContent(this, hide: bool = True) -> Tracer:
        """Keep what users wrote and what tools returned out of the spans: only names, timings
        and token counts are recorded."""
        this.content = not hide
        return this

    def remove(this, exporter: Exporter) -> Tracer:
        if exporter in this.exporters:
            this.exporters.remove(exporter)
        return this

    def stop(this) -> Tracer:
        """Remove every exporter. Tracing costs nothing again."""
        for exporter in this.exporters:
            exporter.shutdown()
        this.exporters = []
        with this._lock:
            this._runs.clear()
            this._modelCalls.clear()
            this._toolCalls.clear()
        this._local = threading.local()
        if this.onEvent in Ai._listeners:
            Ai._listeners.remove(this.onEvent)
        return this

    def configure(this, settings: dict[str, Any] | None, storagePath: Callable[..., Any] | None = None) -> Tracer:
        """Set tracing up from the 'tracing' part of config/ai.py:

            'tracing': {'exporters': ['log', 'file'], 'path': 'storage/logs/ai-traces.jsonl', 'content': True}
        """
        settings = settings or {}
        for name in settings.get("exporters") or []:
            if isinstance(name, Exporter):
                this.export(name)
            elif name == "log":
                this.toLog()
            elif name == "console":
                this.toConsole()
            elif name == "file":
                path = settings.get("path") or (storagePath("logs", "ai-traces.jsonl") if storagePath else "storage/logs/ai-traces.jsonl")
                this.toFile(path)
            elif name in ("otel", "opentelemetry"):
                this.toOpenTelemetry()
            else:
                raise ValueError(f"There is no trace exporter named '{name}'. Use 'log', 'console', 'file' or 'otel'.")
        if "content" in settings:
            this.content = bool(settings["content"])
        return this

    # Spans --------------------------------------------------------------------------------------

    def current(this) -> Span | None:
        """The span that is open on this thread, if any."""
        stack = getattr(this._local, "stack", None)
        return stack[-1] if stack else None

    def start(this, name: str, kind: str = "", parent: Span | None = None, **attributes: Any) -> Span:
        """Open a span. It is a child of `parent`, or of the span open on this thread, or the
        start of a new trace. Close it with end()."""
        parent = parent or this.current()
        span = Span(traceId=parent.traceId if parent else os.urandom(16).hex(), spanId=os.urandom(8).hex(), name=name, kind=kind,
                    parentId=parent.spanId if parent else None, startedAt=time.time(), attributes=dict(attributes))
        for exporter in list(this.exporters):
            _safely(exporter.start, span)
        return span

    def end(this, span: Span, error: Any = None) -> Span:
        if span.endedAt is not None:
            return span
        if error is not None:
            span.fail(error)
        span.endedAt = time.time()
        for exporter in list(this.exporters):
            _safely(exporter.export, span)
        return span

    @contextmanager
    def span(this, name: str, kind: str = "", **attributes: Any) -> Iterator[Span]:
        """Open a span around a block of code. This is the hook for features built on agents,
        such as a workflow step: agents run inside the block appear under it.

        With no exporter the block runs as usual and the span goes nowhere."""
        if not this.active:
            yield Span(traceId="", spanId="", name=name, kind=kind, attributes=dict(attributes))
            return
        opened = this.start(name, kind, **attributes)
        this.enter(opened)
        try:
            yield opened
        except BaseException as error:
            this.leave(opened)
            this.end(opened, error)
            raise
        this.leave(opened)
        this.end(opened)

    def enter(this, span: Span) -> None:
        """Make a span the current one on this thread, so spans opened next are its children."""
        if not hasattr(this._local, "stack"):
            this._local.stack = []
        this._local.stack.append(span)

    def leave(this, span: Span) -> None:
        stack = getattr(this._local, "stack", None)
        if stack and span in stack:
            stack.remove(span)

    def text(this, value: Any) -> str | None:
        """What a user or a tool wrote, shortened, or None when content is not recorded."""
        if not this.content or value is None:
            return None
        written = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        return written if len(written) <= CONTENT_LIMIT else written[:CONTENT_LIMIT] + "..."

    # Agents -------------------------------------------------------------------------------------

    def follow(this, agent: Any, events: Iterator[Any], text: str | None) -> Iterator[Any]:
        """An agent's run with a span around it. The model calls and tool calls inside are
        heard through Ai.listen and recorded under it."""
        if this.onEvent not in Ai._listeners:
            Ai.listen(this.onEvent)
        # This line runs when the run is first read, so a run nobody reads leaves no span behind
        run = this.runSpan(agent, text)
        try:
            for event in events:
                if event.type == "done" and event.response is not None:
                    this.describeRun(run, event.response)
                yield event
        except GeneratorExit:
            this.finishRun(agent, run, "The run was stopped before it finished.")
            raise
        except BaseException as error:
            this.finishRun(agent, run, error)
            raise
        this.finishRun(agent, run, None)

    def runSpan(this, agent: Any, text: str | None) -> Span:
        run = this.start(agent.agentName(), AGENT, agent=agent.agentName(), agentClass=type(agent).__name__,
                         conversationId=getattr(agent, "_conversationId", None), input=this.text(text))
        with this._lock:
            this._runs[id(agent)] = run
        return run

    def describeRun(this, run: Span, response: Any) -> None:
        run.attributes.update({
            "model": response.model, "provider": response.provider, "steps": response.steps,
            "inputTokens": response.usage.inputTokens, "outputTokens": response.usage.outputTokens,
            "totalTokens": response.usage.totalTokens, "toolCalls": len(response.toolCalls),
            "stopReason": response.stopReason, "output": this.text(response.text)})
        if response.pending:
            run.set("waitingForConfirmation", True)
        if response.blocked:
            run.set("blocked", True)

    def finishRun(this, agent: Any, run: Span, error: Any) -> None:
        with this._lock:
            this._runs.pop(id(agent), None)
            unfinished = [this._modelCalls.pop(id(agent), None)]
            unfinished += [this._toolCalls.pop(key) for key in [key for key in this._toolCalls if key[0] == id(agent)]]
        for span in unfinished:
            if span is not None:
                # A model call that raised never reported back: it ends with the run's error
                this.end(span, error or "Not finished.")
        this.end(run, error)

    def onEvent(this, name: str, details: dict[str, Any]) -> None:
        """What agents report through Ai.emit, turned into spans."""
        if not this.exporters:
            return
        agent = details.get("agent")
        with this._lock:
            run = this._runs.get(id(agent))
        if run is None:
            return
        if name == "prompting":
            request = details["request"]
            started = this.start(f"step {details.get('step', '')}".strip(), MODEL, parent=run, step=details.get("step"),
                                 requestedModel=request.model or None, messages=len(request.messages), tools=len(request.tools))
            with this._lock:
                this._modelCalls[id(agent)] = started
        elif name == "responded":
            with this._lock:
                started = this._modelCalls.pop(id(agent), None)
            if started is not None:
                answer = details["response"]
                started.attributes.update({
                    "model": answer.model, "provider": answer.provider, "inputTokens": answer.usage.inputTokens,
                    "outputTokens": answer.usage.outputTokens, "cacheReadTokens": answer.usage.cacheReadTokens,
                    "cacheWriteTokens": answer.usage.cacheWriteTokens, "totalTokens": answer.usage.totalTokens,
                    "stopReason": answer.stopReason, "toolCalls": [call.name for call in answer.toolCalls],
                    "output": this.text(answer.text)})
                this.end(started)
        elif name in ("retrying", "failed_over"):
            with this._lock:
                started = this._modelCalls.get(id(agent))
            if started is not None:
                started.event(name, **{key: str(value) for key, value in details.items() if key != "agent"})
        elif name == "tool_calling":
            call = details["call"]
            started = this.start(call.name, TOOL, parent=run, tool=call.name, callId=call.id, input=this.text(call.arguments))
            with this._lock:
                this._toolCalls[(id(agent), call.id)] = started
            # Current on this thread while the tool runs, so an agent it asks appears under it
            this.enter(started)
        elif name == "tool_called":
            call = details["call"]
            with this._lock:
                started = this._toolCalls.pop((id(agent), call.id), None)
            if started is not None:
                this.leave(started)
                toolResult = details.get("result")
                started.set("output", this.text(getattr(toolResult, "content", None)))
                failed = bool(getattr(toolResult, "isError", False))
                started.set("isError", failed)
                this.end(started, (details.get("error") or getattr(toolResult, "content", "The tool failed.")) if failed else None)
        elif name in ("confirmation_required", "escalated", "ungrounded"):
            run.event(name)


def _safely(method: Callable[[Span], None], span: Span) -> None:
    """An exporter that fails must never take the agent's run down with it."""
    try:
        method(span)
    except Exception:  # noqa: BLE001
        log.exception("A trace exporter failed")


Tracing = Tracer()


def traced(run: Callable[..., Iterator[Any]]) -> Callable[..., Iterator[Any]]:
    """Put on Agent.run: with an exporter set the run is followed, without one it is untouched."""
    @functools.wraps(run)
    def followed(agent: Any, text: str | None = None, *arguments: Any, **options: Any) -> Iterator[Any]:
        events = run(agent, text, *arguments, **options)
        return Tracing.follow(agent, events, text) if Tracing.exporters else events

    return followed
