"""venom-ai inside a Venom app. Skipped when the framework is not installed."""
import io
import json

import pytest

pytest.importorskip("venom")
pytest.importorskip("starlette")

from venom_console import Application as ConsoleApplication  # noqa: E402
from venom_console.output import Output  # noqa: E402

from venom_ai import Agent, Ai, ToolCall, tool  # noqa: E402
from venom_ai.commands import (  # noqa: E402
    AiEvalCommand,
    AiInstallCommand,
    MakeAgentCommand,
    MakeEvalCommand,
    MakeRouterCommand,
    MakeToolCommand,
)
from venom_ai.venom import AiServiceProvider, RunAgent, serverSentEvents, streamResponse  # noqa: E402


@tool
def orderStatus(orderNumber: str) -> str:
    """Look up where an order is."""
    return "shipped"


class QueuedAgent(Agent):
    tools = [orderStatus]


handedOver = []


def keep(response):
    handedOver.append(response)


@pytest.fixture
def console(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stdout, stderr = io.StringIO(), io.StringIO()
    app = ConsoleApplication("Test", "0", Output(stdout, stderr, color=False))
    app._discovered = True
    app.add(AiInstallCommand, MakeAgentCommand, MakeToolCommand, MakeRouterCommand, MakeEvalCommand, AiEvalCommand)
    return app, stdout, stderr, tmp_path


def test_ai_install_writes_the_config_and_the_migration_once(console):
    app, stdout, _stderr, folder = console
    assert app.run(["ai:install"]) == 0
    config = (folder / "config/ai.py").read_text()
    assert "'default': env('AI_PROVIDER', 'anthropic')" in config and "ANTHROPIC_API_KEY" in config
    compile(config, "config/ai.py", "exec")
    migrations = list((folder / "database/migrations").glob("*_create_ai_conversations_table.py"))
    assert len(migrations) == 1 and "Schema.create('ai_conversations')" in migrations[0].read_text()
    # A second run keeps the developer's edits and does not add a second migration
    (folder / "config/ai.py").write_text("# edited")
    assert app.run(["ai:install"]) == 0
    assert (folder / "config/ai.py").read_text() == "# edited"
    assert len(list((folder / "database/migrations").glob("*_create_ai_conversations_table.py"))) == 1


def test_make_agent_and_make_tool_write_importable_files(console):
    app, stdout, _stderr, folder = console
    assert app.run(["make:agent", "Support", "--provider=claude"]) == 0 and app.run(["make:tool", "orderStatus"]) == 0
    agent = (folder / "app/Ai/Agents/SupportAgent.py").read_text()
    assert "class SupportAgent(Agent):" in agent
    toolFile = (folder / "app/Ai/Tools/OrderStatus.py").read_text()
    assert "def orderStatus(query):" in toolFile
    for source in (agent, toolFile):
        exec(compile(source, "generated", "exec"), {})
    assert (folder / "app/Ai/__init__.py").exists() and (folder / "app/Ai/Agents/__init__.py").exists()
    assert app.run(["make:agent", "Support", "--provider=claude"]) == 1


@pytest.mark.parametrize("flag, provider, key, setting", [
    ("claude", "anthropic", "ANTHROPIC_API_KEY", "# effort = 'medium'"),
    ("openai", "openai", "OPENAI_API_KEY", "# temperature = 0.7"),
])
def test_make_agent_writes_a_file_for_the_chosen_provider(console, flag, provider, key, setting):
    app, stdout, _stderr, folder = console
    assert app.run(["make:agent", "Support", f"--provider={flag}"]) == 0
    source = (folder / "app/Ai/Agents/SupportAgent.py").read_text()
    assert f"provider = '{provider}'" in source and key in source and setting in source
    # Nothing a newcomer to Python has to look up: no return arrows, no type hints
    assert "->" not in source
    assert key in stdout.getvalue()

    # The generated agent works as written: its sample tools run and approval is asked
    scope = {}
    exec(compile(source, "SupportAgent.py", "exec"), scope)
    agentClass = scope["SupportAgent"]
    assert agentClass.provider == provider
    fake = Ai.fake([
        [ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), ToolCall("2", "refundOrder", {"orderNumber": "1042", "reason": "late"})],
        "Sorry, I could not find that order.",
    ])
    agent = agentClass().conversation()
    response = agent.prompt("Refund order 1042")
    # The refund waits for the user's yes; the lookup ran
    assert response.needsConfirmation and response.pending[0].tool == "refundOrder"
    assert agent.confirm().text == "Sorry, I could not find that order."
    fake.assertToolResult("lookUpOrder", containing="There is no order numbered 1042.")
    fake.assertToolResult("refundOrder", containing="Order 1042 was refunded.")
    sent = fake.requests[0].tools[0]
    assert sent.toolParameters()["properties"]["orderNumber"] == {"type": "string", "description": "The order number the customer gave."}


def test_make_agent_asks_which_provider_when_it_is_not_given(console, monkeypatch):
    app, stdout, _stderr, folder = console
    import io as _io
    monkeypatch.setattr("sys.stdin", _io.StringIO("1" + chr(10)))
    assert app.run(["make:agent", "Sales"]) == 0
    assert "Which AI should this agent run on?" in stdout.getvalue()
    assert "provider = 'openai'" in (folder / "app/Ai/Agents/SalesAgent.py").read_text()
    # With nobody to answer, Claude is used
    monkeypatch.setattr("sys.stdin", _io.StringIO(""))
    assert app.run(["make:agent", "Billing"]) == 0
    assert "provider = 'anthropic'" in (folder / "app/Ai/Agents/BillingAgent.py").read_text()
    assert app.run(["make:agent", "Other", "--provider=banana"]) == 1


def test_make_router_and_the_eval_commands(console):
    app, stdout, stderr, folder = console
    assert app.run(["ai:eval"]) == 1
    assert app.run(["make:router", "HelpDesk"]) == 0 and app.run(["make:eval", "Support"]) == 0
    router = (folder / "app/Ai/Routers/HelpDesk.py").read_text()
    assert "class HelpDesk(Router):" in router and "->" not in router
    exec(compile(router, "HelpDesk.py", "exec"), {})
    # An eval file that names no agent is reported, not run
    assert app.run(["ai:eval"]) == 1 and "does not say which agent" in stderr.getvalue() + stdout.getvalue()

    evalFile = folder / "app/Ai/Evals/Support.py"
    evalFile.write_text(evalFile.read_text().replace("agent = None", "from venom_ai import Agent, tool" + chr(10) + chr(10) + chr(10)
        + "@tool" + chr(10) + "def lookUpOrder(orderNumber):" + chr(10) + "    return 'never runs'" + chr(10) + chr(10) + chr(10)
        + "@tool(writes=True)" + chr(10) + "def refundOrder(orderNumber):" + chr(10) + "    return 'never runs'" + chr(10) + chr(10) + chr(10)
        + "class agent(Agent):" + chr(10) + "    tools = [lookUpOrder, refundOrder]" + chr(10)))
    Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), "Order 1042 has shipped.",
             ToolCall("2", "refundOrder", {"orderNumber": "1042"})])
    assert app.run(["ai:eval"]) == 0 and "2 of 2 cases passed" in stdout.getvalue()
    Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "1042"}), "It cost 99,000.", "I refunded it."])
    assert app.run(["ai:eval", "support"]) == 1
    assert "The answer states 99000, which no tool returned." in stdout.getvalue() + stderr.getvalue()


def test_the_stream_is_sent_as_server_sent_events():
    Ai.fake([ToolCall("1", "orderStatus", {"orderNumber": "1042"}), "It shipped."])
    response = streamResponse(QueuedAgent().stream("Where is it?"))
    assert response.media_type == "text/event-stream" and response.headers["x-accel-buffering"] == "no"
    Ai.fake([ToolCall("1", "orderStatus", {"orderNumber": "1042"}), "It shipped."])
    lines = list(serverSentEvents(QueuedAgent().stream("Where is it?")))
    events = [json.loads(line.removeprefix("data: ")) for line in lines]
    assert all(line.endswith("\n\n") for line in lines)
    assert [event["type"] for event in events] == ["tool_call", "tool_result", "text", "text", "done"]
    assert events[-1]["text"] == "It shipped."


def test_a_stream_can_be_sent_as_plain_text_and_a_confirmation_can_be_streamed():
    import asyncio

    from venom_ai.venom import streamText

    Ai.fake([ToolCall("1", "orderStatus", {"orderNumber": "1042"}), "It shipped."])
    response = streamText(QueuedAgent().stream("Where is it?"))
    assert response.media_type.startswith("text/plain")

    async def read():
        return "".join([piece if isinstance(piece, str) else piece.decode() async for piece in response.body_iterator])

    assert asyncio.run(read()) == "It shipped."

    @tool(writes=True)
    def cancelOrder(orderNumber):
        return "Cancelled."

    class Canceller(Agent):
        tools = [cancelOrder]

    Ai.fake([ToolCall("1", "cancelOrder", {"orderNumber": "7"}), "It is cancelled.", ToolCall("2", "cancelOrder", {"orderNumber": "8"}), "Left as it is."])
    agent = Canceller().conversation()
    assert [event.type for event in agent.stream("Cancel 7")][-2:] == ["confirmation", "done"]
    confirmed = [event.type for event in agent.streamConfirm()]
    assert confirmed[:3] == ["tool_call", "tool_result", "text"] and confirmed[-1] == "done"
    agent.prompt("Cancel 8")
    assert list(agent.streamReject("no"))[-1].response.text == "Left as it is."


def test_a_stream_that_breaks_tells_the_browser_without_the_details():
    def broken():
        yield from QueuedAgent().stream("Hi")

    Ai.fake([RuntimeError("secret database password in a traceback")])
    lines = list(serverSentEvents(broken()))
    assert json.loads(lines[-1].removeprefix("data: ")) == {"type": "error", "message": "The assistant could not finish its answer."}
    assert "secret" not in "".join(lines)


def test_the_queued_job_runs_the_agent_and_hands_the_answer_over():
    Ai.fake(["Summary ready."])
    handedOver.clear()
    job = RunAgent(f"{__name__}.QueuedAgent", "Summarise ticket 81", conversationId="ticket-81", then=f"{__name__}.keep")
    assert job.handle().text == "Summary ready."
    assert handedOver[0].conversationId == "ticket-81"
    assert [message.text for message in Ai.memory().load("ticket-81")] == ["Summarise ticket 81", "Summary ready."]


def test_the_provider_reads_config_ai_and_gives_the_file_store_a_folder(tmp_path):
    class App:
        def storagePath(this, *parts):
            return tmp_path.joinpath("storage", *parts)

    provider = AiServiceProvider(App())
    settings = {"default": "openai", "memory": {"store": "file"}}
    resolved = provider.appConfig(lambda key: settings if key == "ai" else None)
    assert resolved["default"] == "openai" and resolved["memory"]["path"].endswith("ai")
    assert provider.appConfig(lambda key: None) is None
