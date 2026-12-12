"""Tracing: spans for a run, its model calls and its tool calls, the exporters, and no cost when off."""

import json
import logging

import pytest

from venom_ai import Agent, Ai, MemoryExporter, ToolCall, Tracing, tool
from venom_ai.exceptions import ProviderError
from venom_ai.tracing import FileExporter, OpenTelemetryExporter, Tracer, traced


@pytest.fixture(autouse=True)
def noTracing():
    Tracing.stop()
    Tracing.withoutContent(False)
    yield
    Tracing.stop()
    Tracing.withoutContent(False)


@tool
def lookUpOrder(orderNumber: str) -> dict:
    """Look up an order."""
    return {"number": orderNumber, "status": "shipped"}


@tool
def broken(orderNumber: str) -> str:
    """Always fails."""
    raise RuntimeError("database is down")


class OrdersAgent(Agent):
    instructions = "You help with orders."
    tools = [lookUpOrder, broken]


class ManagerAgent(Agent):
    tools = [OrdersAgent]


def test_a_run_is_one_trace_with_a_span_for_every_model_call_and_tool_call():
    spans = Tracing.fake()
    Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), "It has shipped."])
    response = OrdersAgent().prompt("Where is 1042?")
    assert response.text == "It has shipped."
    [trace] = spans.traces()
    assert [(span.kind, span.name) for span in trace] == [("agent", "orders"), ("model", "step 1"), ("tool", "lookUpOrder"), ("model", "step 2")]
    run, firstCall, toolCall, secondCall = trace
    assert len({span.traceId for span in trace}) == 1 and len(run.traceId) == 32
    assert run.parentId is None and {firstCall.parentId, toolCall.parentId, secondCall.parentId} == {run.spanId}
    assert firstCall.attributes["model"] == "fake-model" and firstCall.attributes["inputTokens"] == 10
    assert firstCall.attributes["outputTokens"] == 5 and firstCall.attributes["toolCalls"] == ["lookUpOrder"]
    assert run.attributes["inputTokens"] == 20 and run.attributes["steps"] == 2 and run.attributes["output"] == "It has shipped."
    assert toolCall.attributes["input"] == '{"orderNumber": "1042"}' and "shipped" in toolCall.attributes["output"]
    assert all(span.endedAt is not None and span.duration >= 0 for span in trace)
    spans.assertTraced("tool", "lookUpOrder")


def test_a_failed_tool_and_a_failed_run_are_marked_as_errors():
    spans = Tracing.fake()
    Ai.fake([ToolCall("1", "broken", {"orderNumber": "1"}), ProviderError("overloaded", provider="fake")])
    with pytest.raises(ProviderError):
        OrdersAgent().prompt("Break it")
    [toolSpan] = spans.ofKind("tool")
    assert toolSpan.status == "error" and "database is down" in toolSpan.error
    [run] = spans.ofKind("agent")
    assert run.status == "error" and "overloaded" in run.error
    # The model call that raised is closed too, never left open
    assert [span.status for span in spans.ofKind("model")] == ["ok", "error"]


def test_an_agent_asked_by_another_appears_under_the_tool_call_that_asked_it():
    spans = Tracing.fake()
    Ai.fake([ToolCall("1", "ask_orders_agent", {"question": "Where is 1042?"}), "Shipped.", "The orders agent says it shipped."])
    ManagerAgent().prompt("Ask about 1042")
    [trace] = spans.traces()
    asking = next(span for span in trace if span.name == "ask_orders_agent")
    asked = next(span for span in trace if span.kind == "agent" and span.name == "orders")
    assert asked.parentId == asking.spanId and asked.traceId == asking.traceId


def test_a_streamed_run_is_traced_when_it_is_read_and_a_run_stopped_early_is_closed():
    spans = Tracing.fake()
    Ai.fake(["one two three", "again"])
    events = list(OrdersAgent().stream("Hello"))
    assert events[-1].type == "done" and spans.ofKind("agent")[0].status == "ok"
    spans.clear()
    stream = OrdersAgent().stream("Hello")
    next(stream)
    stream.close()
    [run] = spans.ofKind("agent")
    assert run.status == "error" and "stopped" in run.error


def test_spans_opened_by_other_features_hold_the_agents_run_inside_them():
    spans = Tracing.fake()
    Ai.fake(["Done."])
    with Tracing.span("refund workflow", kind="workflow", order="1042") as step:
        OrdersAgent().prompt("Go")
        step.set("amount", 4200)
    workflow = spans.named("refund workflow")[0]
    run = spans.ofKind("agent")[0]
    assert run.parentId == workflow.spanId and run.traceId == workflow.traceId
    assert workflow.attributes == {"order": "1042", "amount": 4200} and workflow.kind == "workflow"
    with pytest.raises(ValueError):
        with Tracing.span("fails"):
            raise ValueError("no")
    assert spans.named("fails")[0].status == "error"


def test_content_can_be_kept_out_of_the_spans():
    spans = Tracing.fake()
    Tracing.withoutContent()
    Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), "Secret answer."])
    OrdersAgent().prompt("My secret question")
    for span in spans.spans:
        assert span.attributes.get("input") is None and span.attributes.get("output") is None
    assert spans.ofKind("model")[0].attributes["inputTokens"] == 10


def test_nothing_is_recorded_and_nothing_wraps_the_run_without_an_exporter():
    assert not Tracing.active
    Ai.fake(["Hello."])
    events = OrdersAgent().stream("Hi")
    # Without an exporter the run is the agent's own generator, not one that follows it
    assert events.gi_code.co_name == "run"
    list(events)
    assert Tracing.onEvent not in Ai._listeners
    with Tracing.span("anything") as span:
        span.set("ignored", True)
    assert span.traceId == ""


def test_the_file_exporter_writes_one_json_line_per_span(tmp_path):
    path = tmp_path / "logs" / "traces.jsonl"
    Tracing.toFile(path)
    Ai.fake(["Hi there."])
    OrdersAgent().prompt("Hello")
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["kind"] for line in lines] == ["model", "agent"]
    assert lines[1]["attributes"]["agent"] == "orders" and lines[0]["parentId"] == lines[1]["spanId"]


def test_the_log_exporter_writes_one_readable_line_per_span(caplog):
    Tracing.toLog()
    Ai.fake(["Hi there."])
    with caplog.at_level(logging.INFO, logger="venom_ai.trace"):
        OrdersAgent().prompt("Hello")
    lines = [record.getMessage() for record in caplog.records if record.name == "venom_ai.trace"]
    assert len(lines) == 2 and "model step 1" in lines[0] and "inputTokens=10" in lines[0]
    assert "agent orders" in lines[1]


def test_an_exporter_that_fails_never_breaks_the_run():
    class Broken(MemoryExporter):
        def export(this, span):
            raise RuntimeError("disk full")

    Tracing.export(Broken())
    Ai.fake(["Still works."])
    assert OrdersAgent().prompt("Hello").text == "Still works."


def test_tracing_is_set_up_from_config(tmp_path):
    tracer = Tracer()
    tracer.configure({"exporters": ["log", "file"], "content": False}, storagePath=lambda *parts: tmp_path.joinpath(*parts))
    assert [type(exporter).__name__ for exporter in tracer.exporters] == ["LogExporter", "FileExporter"]
    assert isinstance(tracer.exporters[1], FileExporter) and tracer.exporters[1].path == tmp_path / "logs" / "ai-traces.jsonl"
    assert tracer.content is False
    with pytest.raises(ValueError, match="no trace exporter named 'nope'"):
        tracer.configure({"exporters": ["nope"]})


class FakeOtelSpan:
    def __init__(this, name, parent):
        this.name, this.parent, this.attributes, this.events, this.ended, this.status = name, parent, {}, [], None, None

    def set_attribute(this, name, value):
        this.attributes[name] = value

    def add_event(this, name, attributes=None, timestamp=None):
        this.events.append(name)

    def set_status(this, status):
        this.status = status

    def end(this, end_time=None):
        this.ended = end_time


class FakeOtelTracer:
    def __init__(this):
        this.started = []

    def start_span(this, name, context=None, start_time=None):
        # The parent travels in the OpenTelemetry context the exporter built
        parent = next((value for value in (context or {}).values() if isinstance(value, FakeOtelSpan)), None)
        span = FakeOtelSpan(name, parent)
        this.started.append(span)
        return span


def test_the_opentelemetry_exporter_sends_nested_spans_with_gen_ai_names():
    pytest.importorskip("opentelemetry")
    tracer = FakeOtelTracer()
    Tracing.toOpenTelemetry(tracer)
    Ai.fake([ToolCall("1", "broken", {"orderNumber": "1"}), "Sorry."])
    OrdersAgent().prompt("Hello")
    byName = {span.name: span for span in tracer.started}
    assert set(byName) == {"orders", "step 1", "broken", "step 2"}
    assert byName["step 1"].parent is byName["orders"] and byName["broken"].parent is byName["orders"]
    assert byName["orders"].attributes["gen_ai.operation.name"] == "invoke_agent"
    assert byName["step 1"].attributes["gen_ai.usage.input_tokens"] == 10
    assert byName["broken"].attributes["gen_ai.tool.name"] == "broken" and byName["broken"].status is not None
    assert all(span.ended for span in tracer.started)


def test_the_opentelemetry_mapping_without_the_package():
    exporter = OpenTelemetryExporter.__new__(OpenTelemetryExporter)
    span = Tracing.start("step 1", "model", inputTokens=10, outputTokens=5, model="gpt-x", provider="openai", messages=3)
    span.endedAt = span.startedAt
    attributes = exporter.attributesOf(span)
    assert attributes["gen_ai.operation.name"] == "chat" and attributes["gen_ai.usage.input_tokens"] == 10
    assert attributes["gen_ai.response.model"] == "gpt-x" and attributes["venom_ai.messages"] == 3


def test_the_opentelemetry_exporter_without_the_package_says_how_to_install_it(monkeypatch):
    import builtins

    real = builtins.__import__

    def refuse(name, *arguments, **options):
        if name.startswith("opentelemetry"):
            raise ImportError(name)
        return real(name, *arguments, **options)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(RuntimeError, match=r"venom-ai\[otel\]"):
        OpenTelemetryExporter()


def test_traced_leaves_a_plain_generator_alone_when_off():
    def run(agent, text, *rest, **options):
        yield "event"

    assert list(traced(run)(object(), "hi")) == ["event"]
