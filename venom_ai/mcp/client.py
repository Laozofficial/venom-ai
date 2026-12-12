"""McpClient: use the tools of an MCP server as if they were tools of your own.

    from venom_ai import Agent, McpClient

    docs = McpClient.stdio('npx', ['-y', '@acme/docs-server'], prefix='docs_')
    crm = McpClient.http('https://crm.example.com/mcp', headers={'Authorization': 'Bearer ...'})

    class SupportAgent(Agent):
        tools = [orderStatus, docs, crm]

The server is started (or reached) the first time an agent needs it, asked for its tools once,
and each of them becomes a Tool the model can call. MCP is the Model Context Protocol: an open
way for programs to offer tools to AI agents. Nothing but the standard library is used.
"""

from __future__ import annotations

import atexit
import json
import logging
import re
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any

from venom_ai.exceptions import ConfigurationError, ToolError
from venom_ai.manager import Ai
from venom_ai.mcp.transport import (
    CLIENT_CAPABILITIES_KEY,
    CLIENT_INFO_KEY,
    HANDSHAKE_VERSIONS,
    SERVER_INFO_KEY,
    STATELESS_ERRORS,
    STATELESS_VERSION,
    UNSUPPORTED_VERSION,
    VERSION_KEY,
    DirectTransport,
    HttpTransport,
    McpDisconnected,
    McpError,
    McpTimeout,
    StdioTransport,
    Transport,
    headerValue,
)
from venom_ai.tools import Tool

log = logging.getLogger("venom_ai.mcp")

_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_NOT_IN_A_TOOL_NAME = re.compile(r"[^A-Za-z0-9_-]")
_openClients: weakref.WeakSet[McpClient] = weakref.WeakSet()


@dataclass
class McpToolResult:
    """What a server's tool gave back. text is every text part joined, with a short note in
    place of a picture, a sound or a file."""

    text: str = ""
    isError: bool = False
    content: list[dict[str, Any]] = field(default_factory=list)
    structured: Any = None


class McpTool(Tool):
    """One tool of an MCP server. Calling it sends the call to the server."""

    def __init__(this, client: McpClient, definition: dict[str, Any], *, name: str, writes: bool = False,
                 needsApproval: bool = False, permission: str = "") -> None:
        this.client = client
        this.definition = definition
        this.remoteName = str(definition["name"])
        this.name = name
        this.description = str(definition.get("description") or definition.get("title") or f"The {this.remoteName} tool.")
        this.parameters = definition.get("inputSchema") or {"type": "object"}
        this.writes = writes
        this.needsApproval = needsApproval
        this.permission = permission

    def handle(this, **arguments: Any) -> str:
        answer = this.client.callTool(this.remoteName, arguments)
        if answer.isError:
            raise ToolError(answer.text or "The tool failed.")
        return answer.text or "Done."

    def wantsContext(this) -> bool:
        return False


class McpClient:
    """A connection to one MCP server.

    timeout is how long one request may take, in seconds. protocol is 'auto' (ask the server
    which revision it speaks, the newest first), or one revision such as '2025-11-25'.

    The rest decides how the server's tools appear to an agent: prefix is put in front of every
    name, only / excluding choose which are offered, writes names the tools that change something
    (True for all of them, 'hints' to believe the server's own read-only hints) so the user is
    asked first, needsApproval names the ones your agent's approve() decides, and permission is
    a permission the agent must have to call any of them.
    """

    def __init__(this, transport: Transport, *, name: str = "", timeout: float = 30.0, protocol: str = "auto",
                 probeTimeout: float = 5.0, prefix: str = "", only: list[str] | None = None, excluding: list[str] | None = None,
                 writes: Any = None, needsApproval: Any = None, permission: str = "",
                 clientName: str = "venom-ai", clientVersion: str = "") -> None:
        this.transport = transport
        this.name = name
        this.timeout = timeout
        this.protocol = protocol
        this.probeTimeout = probeTimeout
        this.prefix = prefix
        this.only = only
        this.excluding = excluding
        this.writes = writes
        this.needsApproval = needsApproval
        this.permission = permission
        this.clientInfo = {"name": clientName, "version": clientVersion or _packageVersion()}
        # Filled in by connect()
        this.protocolVersion = ""
        this.stateless = False
        this.serverInfo: dict[str, Any] = {}
        this.capabilities: dict[str, Any] = {}
        this.instructions = ""
        this._connected = False
        this._connecting = threading.RLock()
        this._lastId = 0
        this._definitions: list[dict[str, Any]] | None = None
        transport.onNotification = this.onNotification

    # Making one ---------------------------------------------------------------------------------

    @classmethod
    def stdio(cls, command: str, args: list[str] | tuple[str, ...] = (), *, env: dict[str, str] | None = None,
              cwd: str | None = None, **options: Any) -> McpClient:
        """A server this app starts as a subprocess and talks to over its standard streams."""
        return cls(StdioTransport(command, args, env=env, cwd=cwd), **options)

    @classmethod
    def http(cls, url: str, *, headers: dict[str, str] | None = None, **options: Any) -> McpClient:
        """A server reached over HTTP. headers carries what the server asks for, such as a token."""
        return cls(HttpTransport(url, headers=headers), **options)

    @classmethod
    def to(cls, server: Any, **options: Any) -> McpClient:
        """An McpServer in this same process: no subprocess and no network. For tests."""
        return cls(DirectTransport(server), **options)

    @classmethod
    def fromConfig(cls, settings: dict[str, Any], name: str = "") -> McpClient:
        """A client from one entry of 'mcp.servers' in config/ai.py: a command with args and
        env, or a url with headers, and any of the options above."""
        settings = dict(settings)
        options = {key: settings[key] for key in ("timeout", "protocol", "probeTimeout", "prefix", "only", "excluding",
                                                  "writes", "needsApproval", "permission") if key in settings}
        if settings.get("url"):
            return cls.http(settings["url"], headers=settings.get("headers"), name=name, **options)
        if settings.get("command"):
            return cls.stdio(settings["command"], settings.get("args") or (), env=settings.get("env"),
                             cwd=settings.get("cwd"), name=name, **options)
        raise ConfigurationError(f"The MCP server '{name}' needs a 'command' (to start it) or a 'url' (to reach it).")

    # Connecting ---------------------------------------------------------------------------------

    def connect(this) -> McpClient:
        """Start or reach the server and agree on a protocol revision. Called for you the first
        time the server is needed; calling it again does nothing."""
        with this._connecting:
            if this._connected:
                return this
            if getattr(Ai, "_preventStray", False) and this.transport.kind != "direct":
                from venom_ai.exceptions import StrayRequest

                raise StrayRequest(f"An MCP server ({this.name or this.transport.kind}) was about to be reached. "
                                   "Use Mcp.fake() or McpClient.to(server) in this test.")
            this.transport.open()
            try:
                if this.protocol in ("auto", STATELESS_VERSION):
                    chosen = this.discover()
                    if chosen is None and this.protocol == STATELESS_VERSION:
                        raise McpError(f"The MCP server does not speak revision {STATELESS_VERSION}.")
                    if chosen == STATELESS_VERSION:
                        this.protocolVersion, this.stateless = chosen, True
                    else:
                        this.initialize(chosen or HANDSHAKE_VERSIONS[0])
                else:
                    this.initialize(this.protocol)
            except BaseException:
                this.transport.close()
                raise
            this._connected = True
            _openClients.add(this)
            return this

    def discover(this) -> str | None:
        """Ask a server which revisions it speaks, the way the newest revision does it. Returns
        the revision to use, or None for a server that only knows the `initialize` handshake:
        such a server answers with an error of its own, or not at all."""
        message = {"jsonrpc": "2.0", "id": this.nextId(), "method": "server/discover",
                   "params": {"_meta": this.requestMeta(STATELESS_VERSION)}}
        try:
            answer = this.transport.send(message, min(this.timeout, this.probeTimeout))
        except McpTimeout:
            return None
        except McpDisconnected:
            raise
        except McpError as error:
            if error.code not in STATELESS_ERRORS:
                return None
            answer = {"error": {"code": error.code, "message": str(error), "data": error.data}}
        if answer is None:
            return None
        if "error" in answer:
            problem = answer["error"] if isinstance(answer["error"], dict) else {}
            if problem.get("code") == UNSUPPORTED_VERSION:
                return this.choose((problem.get("data") or {}).get("supported") or [])
            if problem.get("code") in STATELESS_ERRORS:
                raise McpError(f"The MCP server refused the request: {problem.get('message')}", code=problem.get("code"), data=problem.get("data"))
            return None
        discovered = answer.get("result")
        if not isinstance(discovered, dict) or not isinstance(discovered.get("supportedVersions"), list):
            return None
        this.capabilities = dict(discovered.get("capabilities") or {})
        this.serverInfo = dict((discovered.get("_meta") or {}).get(SERVER_INFO_KEY) or {})
        this.instructions = str(discovered.get("instructions") or "")
        return this.choose(discovered["supportedVersions"])

    def choose(this, supported: list[Any]) -> str:
        """The newest revision both sides speak."""
        for version in (STATELESS_VERSION, *HANDSHAKE_VERSIONS):
            if version in supported:
                return version
        raise McpError(f"The MCP server speaks {supported!r}, and this client speaks none of those revisions.")

    def initialize(this, version: str) -> None:
        """The handshake of the earlier revisions: say who we are, hear who the server is, and
        confirm. No other request is sent before the server has answered."""
        answer = this.transport.send({"jsonrpc": "2.0", "id": this.nextId(), "method": "initialize", "params": {
            "protocolVersion": version, "capabilities": {}, "clientInfo": this.clientInfo}}, this.timeout)
        described = this.resultOf(answer)
        agreed = str(described.get("protocolVersion") or "")
        if agreed not in HANDSHAKE_VERSIONS:
            raise McpError(f"The MCP server speaks revision {agreed!r}, which this client does not.")
        this.protocolVersion, this.stateless = agreed, False
        this.capabilities = dict(described.get("capabilities") or {})
        this.serverInfo = dict(described.get("serverInfo") or {})
        this.instructions = str(described.get("instructions") or "")
        if isinstance(this.transport, HttpTransport):
            this.transport.protocolVersion = agreed
        this.transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"}, this.timeout)

    def close(this) -> None:
        """Leave the server. A subprocess is given a moment to exit by itself, then stopped."""
        with this._connecting:
            this._connected = False
            this._definitions = None
            this.transport.close()
            _openClients.discard(this)

    def __enter__(this) -> McpClient:
        return this.connect()

    def __exit__(this, *exception: Any) -> None:
        this.close()

    # Requests -----------------------------------------------------------------------------------

    def nextId(this) -> int:
        with this._connecting:
            this._lastId += 1
            return this._lastId

    def requestMeta(this, version: str) -> dict[str, Any]:
        return {VERSION_KEY: version, CLIENT_INFO_KEY: this.clientInfo, CLIENT_CAPABILITIES_KEY: {}}

    def request(this, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = None,
                headers: dict[str, str] | None = None) -> dict[str, Any]:
        """Send one request and return its result. An error from the server is raised as McpError."""
        this.connect()
        try:
            return this.resultOf(this.transport.send(this.message(method, params), timeout or this.timeout, headers))
        except McpDisconnected as gone:
            this._connected = False
            this._definitions = None
            if gone.status != 404:
                # A subprocess that died is started again by the next request, not by this one:
                # nobody knows how far a call that changes something got
                this.transport.close()
                raise
        # The server ended the HTTP session: a new one is opened and the request sent again
        this.connect()
        return this.resultOf(this.transport.send(this.message(method, params), timeout or this.timeout, headers))

    def message(this, method: str, params: dict[str, Any] | None) -> dict[str, Any]:
        params = dict(params or {})
        if this.stateless:
            params["_meta"] = {**(params.get("_meta") or {}), **this.requestMeta(this.protocolVersion)}
        message: dict[str, Any] = {"jsonrpc": "2.0", "id": this.nextId(), "method": method}
        if params:
            message["params"] = params
        return message

    def resultOf(this, answer: dict[str, Any] | None) -> dict[str, Any]:
        if answer is None:
            raise McpError("The MCP server accepted the request but sent no answer.")
        if "error" in answer:
            problem = answer["error"] if isinstance(answer["error"], dict) else {}
            raise McpError(f"The MCP server answered with an error: {problem.get('message') or 'no reason given'}",
                           code=problem.get("code"), data=problem.get("data"))
        outcome = answer.get("result")
        if not isinstance(outcome, dict):
            raise McpError("The MCP server's answer has no result.")
        # A result with no resultType comes from an earlier revision and is complete
        kind = outcome.get("resultType", "complete")
        if kind not in ("complete", "input_required"):
            raise McpError(f"The MCP server answered with a kind of result this client does not know: {kind!r}.")
        return outcome

    def onNotification(this, message: dict[str, Any]) -> None:
        if message.get("method") == "notifications/tools/list_changed":
            this._definitions = None

    # Tools --------------------------------------------------------------------------------------

    def listTools(this, refresh: bool = False) -> list[dict[str, Any]]:
        """The server's tools as it describes them: name, description, inputSchema. Asked once
        and kept; refresh=True asks again."""
        if this._definitions is not None and not refresh:
            return this._definitions
        this.connect()
        if "tools" not in this.capabilities:
            this._definitions = []
            return this._definitions
        definitions: list[dict[str, Any]] = []
        cursor: str | None = None
        for _page in range(100):
            page = this.request("tools/list", {"cursor": cursor} if cursor else None)
            definitions.extend(item for item in page.get("tools") or [] if isinstance(item, dict) and item.get("name"))
            cursor = page.get("nextCursor")
            if not cursor:
                break
        if this.transport.kind == "http":
            # A tool whose header annotations are wrong must not be offered at all
            usable = []
            for definition in definitions:
                if headerParameters(definition.get("inputSchema") or {}) is None:
                    log.warning("The MCP tool %s is left out: its x-mcp-header annotations are not valid.", definition["name"])
                else:
                    usable.append(definition)
            definitions = usable
        this._definitions = definitions
        return definitions

    def callTool(this, name: str, arguments: dict[str, Any] | None = None, *, timeout: float | None = None) -> McpToolResult:
        """Call one of the server's tools by the name the server gave it."""
        arguments = dict(arguments or {})
        headers: dict[str, str] = {}
        if this.stateless and this.transport.kind == "http":
            definition = next((item for item in this.listTools() if item["name"] == name), None)
            for path, header in (headerParameters((definition or {}).get("inputSchema") or {}) or {}).items():
                value: Any = arguments
                for step in path:
                    value = value.get(step) if isinstance(value, dict) else None
                if value is not None:
                    headers[f"Mcp-Param-{header}"] = headerValue(value)
        outcome = this.request("tools/call", {"name": name, "arguments": arguments}, timeout=timeout, headers=headers or None)
        if outcome.get("resultType") == "input_required":
            return McpToolResult("The server asked the user for more input, which is not supported here. The call was not completed.", True)
        content = [part for part in outcome.get("content") or [] if isinstance(part, dict)]
        structured = outcome.get("structuredContent")
        text = contentText(content)
        if not text and structured is not None:
            text = json.dumps(structured, ensure_ascii=False)
        return McpToolResult(text, bool(outcome.get("isError")), content, structured)

    def tools(this, *, only: list[str] | None = None, excluding: list[str] | None = None, prefix: str | None = None,
              writes: Any = None, needsApproval: Any = None, permission: str | None = None) -> list[Tool]:
        """The server's tools as Tool objects an agent can be given. Each option overrides the
        one the client was made with."""
        only = only if only is not None else this.only
        excluding = excluding if excluding is not None else this.excluding
        prefix = prefix if prefix is not None else this.prefix
        writes = writes if writes is not None else this.writes
        needsApproval = needsApproval if needsApproval is not None else this.needsApproval
        permission = permission if permission is not None else this.permission
        made: list[Tool] = []
        for definition in this.listTools():
            remoteName = str(definition["name"])
            if (only is not None and remoteName not in only) or (excluding and remoteName in excluding):
                continue
            # Model providers accept letters, digits, _ and - in a tool's name, up to 64 characters
            name = (prefix + _NOT_IN_A_TOOL_NAME.sub("_", remoteName))[:64]
            made.append(McpTool(this, definition, name=name, writes=_marks(writes, definition),
                                needsApproval=_marks(needsApproval, definition), permission=permission or ""))
        return made

    def toTools(this) -> list[Tool]:
        """What an agent calls when a client is listed among its tools. In a test where
        Mcp.fake() stands in for this server, the fake's tools are given instead, even to an
        agent class written before the fake was made."""
        standIn = Mcp._fakes.get(this.name) if this.name else None
        if standIn is not None and standIn is not this:
            return standIn.tools()
        return this.tools()


def _marks(setting: Any, definition: dict[str, Any]) -> bool:
    """Whether a tool is one of those a setting names: True for all, a list of names, or
    'hints' for every tool the server does not itself call read-only."""
    if setting is True:
        return True
    if setting == "hints":
        return (definition.get("annotations") or {}).get("readOnlyHint") is not True
    return bool(setting) and definition["name"] in setting


def contentText(content: list[dict[str, Any]]) -> str:
    """The parts of a tool's result as text for the model."""
    pieces: list[str] = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            pieces.append(str(part.get("text", "")))
        elif kind in ("image", "audio"):
            pieces.append(f"[{kind}: {part.get('mimeType', 'unknown type')}]")
        elif kind == "resource_link":
            pieces.append(f"[link: {part.get('name') or part.get('uri')} ({part.get('uri')})]")
        elif kind == "resource":
            resource = part.get("resource") or {}
            pieces.append(str(resource["text"]) if "text" in resource else f"[file: {resource.get('uri')}]")
    return "\n".join(piece for piece in pieces if piece)


def headerParameters(schema: dict[str, Any]) -> dict[tuple[str, ...], str] | None:
    """The parameters a tool wants mirrored into HTTP headers: {path: header name}. None when
    an annotation breaks the rules, in which case the tool is not to be used over HTTP."""
    found: dict[tuple[str, ...], str] = {}

    def walk(node: Any, path: tuple[str, ...]) -> bool:
        properties = node.get("properties") if isinstance(node, dict) else None
        for name, described in (properties.items() if isinstance(properties, dict) else []):
            if not isinstance(described, dict):
                continue
            if "x-mcp-header" in described:
                header = described["x-mcp-header"]
                if not isinstance(header, str) or not _HEADER_NAME.match(header) \
                        or described.get("type") not in ("string", "integer", "boolean") \
                        or header.lower() in {known.lower() for known in found.values()}:
                    return False
                found[(*path, name)] = header
            if not walk(described, (*path, name)):
                return False
        return True

    if not walk(schema, ()):
        return None
    # An annotation anywhere the walk above did not reach (inside items, anyOf, $defs...) is not allowed
    return found if _countAnnotations(schema) == len(found) else None


def _countAnnotations(node: Any) -> int:
    if isinstance(node, dict):
        own = 1 if "x-mcp-header" in node and not isinstance(node.get("x-mcp-header"), dict) else 0
        return own + sum(_countAnnotations(value) for key, value in node.items() if key != "x-mcp-header")
    if isinstance(node, list):
        return sum(_countAnnotations(item) for item in node)
    return 0


def _packageVersion() -> str:
    try:
        from importlib.metadata import version

        return version("venom-ai")
    except Exception:  # noqa: BLE001  (not installed as a package: a source checkout)
        return "0.0.0"


class McpManager:
    """The MCP servers named in config/ai.py, by name:

        'mcp': {'servers': {
            'docs': {'command': 'npx', 'args': ['-y', '@acme/docs-server']},
            'crm': {'url': env('CRM_MCP_URL'), 'headers': {'Authorization': 'Bearer ' + env('CRM_TOKEN', '')}},
        }}

        class SupportAgent(Agent):
            tools = [orderStatus, Mcp.client('docs')]

    Use the shared instance, Mcp.
    """

    def __init__(this) -> None:
        this._clients: dict[str, McpClient] = {}
        this._fakes: dict[str, McpClient] = {}
        this._lock = threading.Lock()

    def client(this, name: str) -> McpClient:
        """The client for one configured server. It is made once and connects when first used."""
        with this._lock:
            if name not in this._clients:
                settings = Ai.config(f"mcp.servers.{name}")
                if not settings:
                    known = ", ".join(sorted(Ai.config("mcp.servers", {}) or {})) or "none"
                    raise ConfigurationError(f"No MCP server named '{name}' is configured. Configured servers: {known}.")
                settings = {"prefix": f"{name}_", **settings}
                this._clients[name] = McpClient.fromConfig(settings, name)
            return this._clients[name]

    def tools(this, *names: str) -> list[Tool]:
        """The tools of the named servers, or of every configured server. Each tool's name
        starts with its server's name, so two servers may both have a `search`."""
        chosen = names or tuple(sorted({*(Ai.config("mcp.servers", {}) or {}), *this._clients}))
        return [tool for name in chosen for tool in this.client(name).tools()]

    def fake(this, name: str, tools: Any = (), **options: Any) -> McpClient:
        """In a test, stand a named server in with tools of your own: no subprocess, no network.

            Mcp.fake('docs', [searchDocs])
        """
        from venom_ai.mcp.server import McpServer

        client = McpClient.to(McpServer(name, tools=list(tools), exposeWrites=True), name=name, **{"prefix": f"{name}_", **options})
        with this._lock:
            this._clients[name] = client
            this._fakes[name] = client
        return client

    def close(this) -> None:
        """Leave every server and forget the fakes. Called when the process ends; call it
        yourself to stop them sooner, or after a test that used Mcp.fake()."""
        with this._lock:
            clients, this._clients, this._fakes = list(this._clients.values()), {}, {}
        for client in clients:
            client.close()


Mcp = McpManager()


@atexit.register
def _closeEverything() -> None:
    """No server subprocess is left running when the app exits."""
    for client in list(_openClients):
        try:
            client.close()
        except Exception:  # noqa: BLE001
            pass
