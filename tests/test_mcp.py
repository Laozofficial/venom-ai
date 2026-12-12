"""MCP: the client against a real subprocess and against servers in this process, and the server
over standard streams and HTTP. No network: HTTP goes through an opener that answers from here."""

import io
import json
import sys
import time
from pathlib import Path

import pytest

from venom_ai import Agent, Ai, Mcp, McpClient, McpDisconnected, McpError, McpServer, McpTimeout, StrayRequest, ToolCall, tool
from venom_ai.mcp.transport import STATELESS_VERSION, HttpTransport, headerValue, plainHeaderValue

SCRIPT = str(Path(__file__).with_name("fake_mcp_server.py"))
ROOT = str(Path(__file__).resolve().parents[1])


@pytest.fixture(autouse=True)
def allowSubprocesses():
    # The shared fixture blocks real providers; these tests start their own local servers on purpose
    Ai.preventStrayRequests(False)
    yield
    Mcp.close()


def stdioClient(*arguments, **options):
    return McpClient.stdio(sys.executable, [SCRIPT, *arguments], env={"PYTHONPATH": ROOT}, **options)


@tool
def lookUpOrder(orderNumber: str) -> dict:
    """Look up an order."""
    return {"number": orderNumber, "status": "shipped"}


@tool(writes=True)
def refundOrder(orderNumber: str) -> str:
    """Refund an order."""
    return "Refunded."


class OrdersAgent(Agent):
    """Answers questions about orders."""

    instructions = "You help with orders."
    tools = [lookUpOrder]


# A subprocess of the older kind ---------------------------------------------------------------

def test_a_stdio_server_falls_back_to_the_handshake_and_its_tools_work():
    client = stdioClient(timeout=10)
    with client:
        assert client.protocolVersion == "2025-06-18" and not client.stateless
        assert client.serverInfo["name"] == "fake-legacy" and client.instructions == "Use add for sums."
        # Two pages of tools/list, read to the end
        assert [definition["name"] for definition in client.listTools()] == ["add", "slow", "crash", "delete.file"]
        answer = client.callTool("add", {"a": 2, "b": 3})
        assert answer.text == "The sum is 5." and answer.structured == {"sum": 5} and not answer.isError
        process = client.transport.process
    assert process.poll() is not None, "the server process is still running after close()"


def test_an_agent_calls_a_stdio_servers_tool_like_its_own():
    client = stdioClient(prefix="calc_", only=["add"], timeout=10)

    class MathAgent(Agent):
        tools = [client]

    fake = Ai.fake([ToolCall("1", "calc_add", {"a": 20, "b": 22}), "It is 42."])
    try:
        response = MathAgent().prompt("What is 20 plus 22?")
    finally:
        client.close()
    assert response.text == "It is 42."
    assert [tool.toolName() for tool in fake.requests[0].tools] == ["calc_add"]
    fake.assertToolResult("calc_add", "The sum is 42.")


def test_a_server_error_reaches_the_model_and_names_are_made_safe():
    client = stdioClient(timeout=10, writes="hints")
    try:
        tools = {tool.toolName(): tool for tool in client.tools()}
        assert "delete_file" in tools and tools["delete_file"].writes and not tools["add"].writes
        result = tools["delete_file"].run(ToolCall("1", "delete_file", {}))
        assert result.isError and "No such file." in result.content
    finally:
        client.close()


def test_a_server_that_never_answers_the_probe_is_given_the_handshake_after_a_short_wait():
    client = stdioClient("silent", timeout=10, probeTimeout=0.5)
    started = time.time()
    try:
        client.connect()
        assert client.protocolVersion == "2025-06-18"
        assert time.time() - started < 8
    finally:
        client.close()


def test_a_slow_tool_times_out_and_the_server_still_shuts_down():
    client = stdioClient(timeout=10)
    try:
        client.connect()
        with pytest.raises(McpTimeout):
            client.callTool("slow", {}, timeout=0.5)
        # The connection is still usable for other calls
        assert client.callTool("add", {"a": 1, "b": 1}).text == "The sum is 2."
    finally:
        started = time.time()
        client.close()
    assert time.time() - started < 10


def test_a_server_that_exits_is_reported_with_what_it_wrote_and_starts_again_on_the_next_call():
    client = stdioClient(timeout=10)
    try:
        client.connect()
        with pytest.raises(McpDisconnected) as raised:
            client.callTool("crash", {})
        assert "the fake server was told to stop" in str(raised.value)
        assert client.callTool("add", {"a": 2, "b": 2}).text == "The sum is 4."
    finally:
        client.close()


def test_a_command_that_does_not_exist_is_a_clear_error():
    client = McpClient.stdio("this-command-does-not-exist-anywhere")
    with pytest.raises(McpError, match="could not be started"):
        client.connect()


# A subprocess running venom_ai's own server ---------------------------------------------------

def test_the_modern_revision_is_used_with_a_server_that_speaks_it():
    client = stdioClient("modern", timeout=10)
    with client:
        assert client.stateless and client.protocolVersion == STATELESS_VERSION
        assert client.serverInfo == {"name": "fake-modern", "version": "2.0"}
        # What the tool printed went to standard error, not into the protocol
        assert client.callTool("greet", {"name": "Ada"}).text == "Hello, Ada!"


# A server in this process ---------------------------------------------------------------------

def test_an_in_process_server_offers_reading_tools_and_agents_but_not_writing_ones():
    server = McpServer("orders", tools=[lookUpOrder, refundOrder, OrdersAgent])
    assert set(server.tools()) == {"lookUpOrder", "ask_orders_agent"}
    client = McpClient.to(server)
    names = [definition["name"] for definition in client.listTools()]
    assert names == ["lookUpOrder", "ask_orders_agent"]
    assert json.loads(client.callTool("lookUpOrder", {"orderNumber": "1042"}).text)["status"] == "shipped"
    # Arguments that do not fit are reported as a tool error the calling model can correct
    assert client.callTool("lookUpOrder", {}).isError
    with pytest.raises(McpError, match="Unknown tool"):
        client.callTool("refundOrder", {"orderNumber": "1"})
    assert set(McpServer("orders", tools=[refundOrder], exposeWrites=True).tools()) == {"refundOrder"}


def test_an_agent_offered_over_mcp_answers_a_question():
    Ai.fake(["Order 1042 has shipped."])
    client = McpClient.to(McpServer("orders", tools=[OrdersAgent]))
    assert client.callTool("ask_orders_agent", {"question": "Where is 1042?"}).text == "orders answered: Order 1042 has shipped."


def test_both_kinds_of_client_are_served():
    server = McpServer("orders", tools=[lookUpOrder], instructions="Orders only.")
    handshake = McpClient.to(server, protocol="2025-11-25")
    handshake.connect()
    assert not handshake.stateless and handshake.instructions == "Orders only."
    modern = McpClient.to(server)
    modern.connect()
    assert modern.stateless
    sent = modern.transport.sent[-1]
    assert sent["method"] == "server/discover" and sent["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] == STATELESS_VERSION
    answer = server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/list", "params": {"_meta": {
        "io.modelcontextprotocol/protocolVersion": "1900-01-01", "io.modelcontextprotocol/clientCapabilities": {}}}})
    assert answer["error"]["code"] == -32022 and STATELESS_VERSION in answer["error"]["data"]["supported"]
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handleText(b"not json")["error"]["code"] == -32700


def test_the_server_over_standard_streams():
    server = McpServer("orders", tools=[lookUpOrder])
    requests = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                                               "clientInfo": {"name": "test", "version": "1"}}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "lookUpOrder", "arguments": {"orderNumber": "7"}}}]
    reading = io.BytesIO(b"".join(json.dumps(request).encode() + b"\n" for request in requests))
    writing = io.BytesIO()
    server.serveStdio(reading, writing)
    answers = [json.loads(line) for line in writing.getvalue().splitlines()]
    assert [answer["id"] for answer in answers] == [1, 2]
    assert answers[0]["result"]["protocolVersion"] == "2025-06-18"
    assert json.loads(answers[1]["result"]["content"][0]["text"])["number"] == "7"


def test_mcp_fake_stands_in_for_a_configured_server_and_stray_servers_are_refused():
    Ai.preventStrayRequests()
    with pytest.raises(StrayRequest):
        stdioClient().connect()
    Ai.configure({"mcp": {"servers": {"docs": {"command": "never-started"}}}})

    class DocsAgent(Agent):
        # Written before the fake, as an agent class in the app is
        tools = [Mcp.client("docs")]

    Mcp.fake("docs", [lookUpOrder])

    fake = Ai.fake([ToolCall("1", "docs_lookUpOrder", {"orderNumber": "5"}), "Shipped."])
    assert DocsAgent().prompt("Order 5?").text == "Shipped."
    fake.assertToolResult("docs_lookUpOrder", "shipped")


def test_configured_servers_are_made_from_config():
    Ai.configure({"mcp": {"servers": {"calc": {"command": sys.executable, "args": [SCRIPT], "timeout": 10}}}})
    client = Mcp.client("calc")
    assert client.prefix == "calc_" and client.transport.kind == "stdio"
    with pytest.raises(Exception, match="No MCP server named 'nope'"):
        Mcp.client("nope")


# HTTP, through an opener that hands the request to a server in this process -----------------

class Answer:
    def __init__(this, status, headers, body):
        this.status, this.headers, this.body = status, headers, body

    def read(this):
        return this.body

    def __iter__(this):
        return iter(io.BytesIO(this.body))

    def __enter__(this):
        return this

    def __exit__(this, *exception):
        pass

    def close(this):
        pass


class Opener:
    """Stands in for urllib's opener: each request goes to `answer(method, headers, body)`."""

    def __init__(this, answer):
        this.answer = answer
        this.seen = []

    def open(this, request, timeout=None):
        import urllib.error

        headers = {name.lower(): value for name, value in request.header_items()}
        body = request.data
        this.seen.append((request.get_method(), headers, json.loads(body) if body else None))
        status, answerHeaders, text = this.answer(request.get_method(), headers, body)
        payload = text.encode() if isinstance(text, str) else text
        if status >= 400:
            raise urllib.error.HTTPError(request.full_url, status, "refused", answerHeaders, io.BytesIO(payload))
        return Answer(status, answerHeaders, payload)


def test_the_http_client_and_the_http_endpoint_speak_the_modern_revision():
    server = McpServer("orders", tools=[lookUpOrder])
    opener = Opener(lambda method, headers, body: server.handleHttp(method, headers, body, host="example.test"))
    client = McpClient(HttpTransport("https://example.test/mcp", opener=opener))
    assert json.loads(client.callTool("lookUpOrder", {"orderNumber": "88"}).text)["number"] == "88"
    method, headers, body = opener.seen[-1]
    assert headers["mcp-method"] == "tools/call" and headers["mcp-name"] == "lookUpOrder"
    assert headers["mcp-protocol-version"] == STATELESS_VERSION
    assert "text/event-stream" in headers["accept"]


def test_the_http_endpoint_checks_origin_token_method_and_headers():
    server = McpServer("orders", tools=[lookUpOrder], token="secret-token")
    listing = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": {
        "io.modelcontextprotocol/protocolVersion": STATELESS_VERSION, "io.modelcontextprotocol/clientCapabilities": {}}}})
    good = {"Authorization": "Bearer secret-token", "MCP-Protocol-Version": STATELESS_VERSION, "Mcp-Method": "tools/list"}
    assert server.handleHttp("POST", good, listing)[0] == 200
    assert server.handleHttp("POST", {**good, "Origin": "https://evil.example"}, listing, host="example.test")[0] == 403
    assert server.handleHttp("POST", {**good, "Origin": "https://example.test"}, listing, host="example.test")[0] == 200
    assert server.handleHttp("POST", {**good, "Authorization": "Bearer wrong"}, listing)[0] == 401
    assert server.handleHttp("GET", good, "")[0] == 405
    status, _headers, text = server.handleHttp("POST", {**good, "Mcp-Method": "tools/call"}, listing)
    assert status == 400 and json.loads(text)["error"]["code"] == -32020


def test_the_http_client_falls_back_to_a_server_of_the_older_kind_and_reads_its_event_stream():
    def legacyServer(method, headers, body):
        message = json.loads(body) if body else {}
        if method == "DELETE":
            return 200, {}, ""
        if message.get("method") == "server/discover":
            return 400, {"Content-Type": "application/json"}, json.dumps({"error": "Bad Request: no session"})
        if message.get("method") == "initialize":
            return 200, {"Content-Type": "application/json", "MCP-Session-Id": "session-1"}, json.dumps({
                "jsonrpc": "2.0", "id": message["id"], "result": {"protocolVersion": "2025-03-26",
                                                                  "capabilities": {"tools": {}}, "serverInfo": {"name": "old"}}})
        if "id" not in message:
            return 202, {}, ""
        assert headers["mcp-session-id"] == "session-1" and headers["mcp-protocol-version"] == "2025-03-26"
        if message["method"] == "tools/list":
            result = {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}
        else:
            result = {"content": [{"type": "text", "text": "echoed " + message["params"]["arguments"]["text"]}]}
        stream = (": keep-alive\n\n"
                  + "event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}) + "\n\n"
                  + "data: " + json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}) + "\n\n")
        return 200, {"Content-Type": "text/event-stream"}, stream

    opener = Opener(legacyServer)
    client = McpClient(HttpTransport("https://old.example.test/mcp", opener=opener))
    assert client.callTool("echo", {"text": "hi"}).text == "echoed hi"
    assert client.protocolVersion == "2025-03-26" and not client.stateless
    client.close()
    assert opener.seen[-1][0] == "DELETE"


def test_header_values_that_are_not_plain_ascii_travel_as_base64():
    assert headerValue("us-west1") == "us-west1"
    assert headerValue("Hello, \u4e16\u754c") == "=?base64?SGVsbG8sIOS4lueVjA==?="
    assert headerValue(" padded ") == "=?base64?IHBhZGRlZCA=?="
    assert headerValue(True) == "true"
    assert plainHeaderValue(headerValue("line1\nline2")) == "line1\nline2"


def test_the_server_endpoint_mounts_on_a_venom_route():
    pytest.importorskip("starlette")
    server = McpServer("orders", tools=[lookUpOrder])

    class Request:
        method = "POST"
        headers = {"content-type": "application/json"}
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}).encode()

    response = server.respond(Request())
    assert response.status_code == 200 and json.loads(response.body)["result"]["serverInfo"]["name"] == "orders"


def test_no_server_process_is_left_behind_by_the_suite():
    # Every client opened above was closed: nothing the tests started is still running
    from venom_ai.mcp.client import _openClients

    assert not [client for client in _openClients if getattr(client.transport, "running", False)]


SHOP_SERVER = '''from venom_ai import McpServer, tool


@tool
def stock(item: str) -> int:
    """How many are in stock."""
    return 3


server = McpServer('shop', tools=[stock])
'''


def test_the_ai_mcp_command_finds_the_apps_server(tmp_path, monkeypatch):
    pytest.importorskip("venom_console")
    from venom_console import Application as ConsoleApplication
    from venom_console.output import Output

    from venom_ai.commands import AiMcpCommand

    (tmp_path / "shop_mcp.py").write_text(SHOP_SERVER)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    stdout, stderr = io.StringIO(), io.StringIO()
    app = ConsoleApplication("Test", "0", Output(stdout, stderr, color=False))
    app._discovered = True
    app.add(AiMcpCommand)
    assert app.run(["ai:mcp", "shop_mcp", "--list"]) == 0
    assert "stock  How many are in stock." in stdout.getvalue()
    assert app.run(["ai:mcp", "shop_mcp:missing"]) == 1
    assert app.run(["ai:mcp", "no_such_module_here"]) == 1
