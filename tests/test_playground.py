"""The playground: shown only while developing, never in production, and working when it is shown."""

import asyncio
import json

import pytest

pytest.importorskip("starlette")

from venom_ai import Agent, Ai, ToolCall, Tracing, tool  # noqa: E402
from venom_ai.playground import PAGE, Playground, developing, discoverAgents  # noqa: E402


@pytest.fixture(autouse=True)
def noTracing():
    Tracing.stop()
    yield
    Tracing.stop()


@tool
def lookUpOrder(orderNumber: str) -> dict:
    """Look up an order."""
    return {"number": orderNumber, "status": "shipped"}


@tool(writes=True)
def cancelOrder(orderNumber: str) -> str:
    """Cancel an order."""
    return "Cancelled."


class SupportAgent(Agent):
    """Answers questions about orders."""

    tools = [lookUpOrder, cancelOrder]


def settings(debug, environment="local"):
    values = {"app.debug": debug, "app.env": environment}
    return lambda key, default=None: values.get(key, default)


class Routes:
    """Stands in for Venom's Route: records what is registered."""

    def __init__(this):
        this.added = []

    def get(this, path, action):
        this.added.append(("GET", path, action))

    def post(this, path, action):
        this.added.append(("POST", path, action))


class Request:
    def __init__(this, body=None, headers=None, method="POST"):
        this.method = method
        this.headers = {"host": "localhost:8000", "content-type": "application/json", **(headers or {})}
        this.body = json.dumps(body).encode() if isinstance(body, dict) else (body or b"")


def read(response):
    async def collect():
        return "".join([piece if isinstance(piece, str) else piece.decode() async for piece in response.body_iterator])

    return [json.loads(line.removeprefix("data: ")) for line in asyncio.run(collect()).split("\n\n") if line]


# Never in production -------------------------------------------------------------------------

@pytest.mark.parametrize("debug, environment, expected", [
    (True, "local", True), (True, "development", True), ("true", "staging", True),
    (False, "local", False), ("false", "local", False), (None, "local", False),
    (True, "production", False), (True, "Production", False), (True, "prod", False), (True, None, False),
])
def test_it_is_on_only_while_developing(debug, environment, expected):
    assert developing(settings(debug, environment)) is expected


def test_no_route_is_registered_in_production_or_without_debug():
    for config in (settings(True, "production"), settings(False, "local")):
        routes = Routes()
        assert Playground(config=config).register(routes) is False
        assert routes.added == []
    assert not Tracing.active


def test_the_routes_are_registered_while_developing_and_traces_are_kept():
    routes = Routes()
    playground = Playground(agents=[SupportAgent], config=settings(True))
    assert playground.register(routes) is True
    assert [(method, path) for method, path, _action in routes.added] == [
        ("GET", "/ai/playground"), ("GET", "/ai/playground/agents"), ("POST", "/ai/playground/chat"), ("GET", "/ai/playground/traces")]
    assert playground.traces in Tracing.exporters


def test_every_request_checks_again_so_a_registered_playground_goes_dark_in_production():
    values = {"app.debug": True, "app.env": "local"}
    playground = Playground(agents=[SupportAgent], config=lambda key, default=None: values.get(key, default))
    playground.register(Routes())
    assert playground.page(Request(method="GET")).status_code == 200
    values["app.env"] = "production"
    for handler in (playground.page, playground.agentList, playground.chat, playground.traceList):
        assert handler(Request({"agent": "support", "message": "hi"})).status_code == 404
    Ai.fake().assertNothingSent()


def test_the_service_provider_registers_nothing_in_production(monkeypatch):
    pytest.importorskip("venom")
    from venom.routing.route import Route
    from venom.support import config as venomConfig

    from venom_ai.venom import AiServiceProvider

    class App:
        def storagePath(this, *parts):
            return "storage/" + "/".join(parts)

    def routesNow():
        return [route.uri for route in Route.router.routes if route.uri.startswith("/ai/playground")]

    Route.router.reset()
    for environment, debug, expected in (("production", True, []), ("local", False, []), ("production", False, [])):
        monkeypatch.setattr(venomConfig, "config", settings(debug, environment))
        AiServiceProvider(App()).boot()
        assert routesNow() == expected
    monkeypatch.setattr(venomConfig, "config", lambda key, default=None: {"app.debug": True, "app.env": "local", "ai": {"playground": False}}.get(key, default))
    AiServiceProvider(App()).boot()
    assert routesNow() == []
    monkeypatch.setattr(venomConfig, "config", settings(True, "local"))
    AiServiceProvider(App()).boot()
    assert routesNow() == ["/ai/playground", "/ai/playground/agents", "/ai/playground/chat", "/ai/playground/traces"]
    assert all(route.isInternal for route in Route.router.routes if route.uri.startswith("/ai/playground"))
    Route.router.reset()


# Working while developing --------------------------------------------------------------------

def test_the_page_is_one_self_contained_file():
    page = Playground(config=settings(True), path="/tools/try").page(Request(method="GET"))
    html = page.body.decode()
    assert html.startswith("<!DOCTYPE html>") and 'const base = "/tools/try";' in html
    # No build step and nothing fetched from elsewhere: no external scripts, styles or fonts
    assert "<script src" not in html and "<link" not in html and "http://" not in PAGE and "https://" not in PAGE
    assert "noindex" in html and page.headers["cache-control"] == "no-store"


def test_it_lists_the_agents_and_their_tools():
    answer = json.loads(Playground(agents=[SupportAgent], config=settings(True)).agentList(Request(method="GET")).body)
    [agent] = answer["agents"]
    assert agent["name"] == "support" and agent["description"] == "Answers questions about orders."
    assert [(tool["name"], tool["writes"]) for tool in agent["tools"]] == [("lookUpOrder", False), ("cancelOrder", True)]


def test_a_chat_streams_the_agents_answer_and_the_trace_appears():
    playground = Playground(agents=[SupportAgent], config=settings(True))
    playground.register(Routes())
    Ai.fake([ToolCall("1", "lookUpOrder", {"orderNumber": "7"}), "Order 7 has shipped."])
    events = read(playground.chat(Request({"agent": "support", "message": "Where is 7?", "conversationId": "c1"})))
    assert [event["type"] for event in events] == ["tool_call", "tool_result", "text", "text", "text", "text", "done"]
    assert events[-1]["text"] == "Order 7 has shipped."
    traces = json.loads(playground.traceList(Request(method="GET")).body)["traces"]
    assert [span["kind"] for span in traces[0]] == ["agent", "model", "tool", "model"]


def test_an_action_waits_for_the_confirm_button():
    playground = Playground(agents=[SupportAgent], config=settings(True))
    Ai.fake([ToolCall("1", "cancelOrder", {"orderNumber": "7"}), "Order 7 is cancelled."])
    first = read(playground.chat(Request({"agent": "support", "message": "Cancel 7", "conversationId": "c2"})))
    assert [event["type"] for event in first][-2:] == ["confirmation", "done"]
    second = read(playground.chat(Request({"agent": "support", "decision": "confirm", "conversationId": "c2"})))
    assert second[1] == {"type": "tool_result", "tool": "cancelOrder", "isError": False}
    assert second[-1]["text"] == "Order 7 is cancelled."


def test_other_sites_and_plain_forms_are_turned_away():
    playground = Playground(agents=[SupportAgent], config=settings(True))
    body = {"agent": "support", "message": "hi"}
    assert playground.chat(Request(body, {"origin": "https://evil.example"})).status_code == 403
    assert playground.chat(Request(body, {"origin": "http://localhost:8000"})).status_code == 200
    assert playground.chat(Request(body, {"content-type": "application/x-www-form-urlencoded"})).status_code == 415
    assert playground.chat(Request({"agent": "nobody"})).status_code == 404
    assert playground.chat(Request(b"{not json")).status_code == 400


def test_agents_are_found_in_the_apps_folder(tmp_path, monkeypatch):
    folder = tmp_path / "app" / "Ai" / "Agents"
    folder.mkdir(parents=True)
    for package in (tmp_path / "app", tmp_path / "app" / "Ai", folder):
        (package / "__init__.py").write_text("")
    (folder / "BillingAgent.py").write_text("from venom_ai import Agent\n\n\nclass BillingAgent(Agent):\n    instructions = 'Bills.'\n")
    (folder / "Broken.py").write_text("raise RuntimeError('broken file')\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert [agent.__name__ for agent in discoverAgents(folder)] == ["BillingAgent"]
    assert list(Playground(config=settings(True)).agents()) == ["billing"]
