"""McpServer: offer your tools and agents to other AI programs over MCP.

    from venom_ai import McpServer

    server = McpServer('orders', tools=[orderStatus, SupportAgent], version='1.0.0')

    server.serveStdio()                      # for a desktop AI app that starts your server
    Route.post('/mcp', server.respond)       # or over HTTP, from a Venom route

An agent in the list becomes one tool that takes a question. It may look things up but not
change anything, exactly as when one of your own agents asks it.

Both kinds of client are served: those that open with the `initialize` handshake, and those of
the newest revision, where every request says which version it speaks and nothing is remembered
between requests.
"""

from __future__ import annotations

import hmac
import json
import sys
from typing import Any
from urllib.parse import urlsplit

from venom_ai.mcp.transport import (
    CLIENT_CAPABILITIES_KEY,
    HANDSHAKE_VERSIONS,
    HEADER_MISMATCH,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    NAMED_METHODS,
    PARSE_ERROR,
    SERVER_INFO_KEY,
    STATELESS_VERSION,
    UNSUPPORTED_VERSION,
    VERSION_KEY,
    isResponse,
    plainHeaderValue,
)
from venom_ai.messages import ToolCall
from venom_ai.tools import Tool, asTool

# How many tools one page of tools/list holds
PAGE_SIZE = 100


class McpServer:
    """A set of tools served over MCP.

    exposeWrites: tools marked writes=True or needsApproval=True are left out unless this is
    True, because the program on the other side is outside your agent's confirmation step.
    permissions: the permissions the caller has; a tool that asks for one not listed is left out.
    context: handed to tools that take an input named `context`.
    """

    def __init__(this, name: str = "venom-ai", tools: Any = (), *, version: str = "1.0.0", instructions: str = "",
                 title: str = "", exposeWrites: bool = False, permissions: list[str] | None = None,
                 context: dict[str, Any] | None = None, token: str | None = None,
                 allowedOrigins: list[str] | None = None) -> None:
        this.name = name
        this.version = version
        this.title = title
        this.instructions = instructions
        this.exposeWrites = exposeWrites
        this.permissions = list(permissions or [])
        this.context = dict(context or {})
        # Over HTTP: the bearer token a caller must send, and the web origins allowed to call
        this.token = token
        this.allowedOrigins = list(allowedOrigins or [])
        this._listed = list(tools)

    def add(this, *tools: Any) -> McpServer:
        """Offer more tools: functions marked @tool, Tool classes, or agents."""
        this._listed.extend(tools)
        return this

    def tools(this) -> dict[str, Tool]:
        """The tools a caller may see and call, by name."""
        offered: dict[str, Tool] = {}
        for candidate in this._listed:
            for tool in (candidate.toTools() if hasattr(candidate, "toTools") else [asTool(candidate)]):
                if (tool.writes or tool.needsApproval) and not this.exposeWrites:
                    continue
                if tool.permission and tool.permission not in this.permissions:
                    continue
                offered[tool.toolName()] = tool
        return offered

    def serverInfo(this) -> dict[str, Any]:
        info = {"name": this.name, "version": this.version}
        if this.title:
            info["title"] = this.title
        return info

    # Messages -----------------------------------------------------------------------------------

    def handle(this, message: Any) -> dict[str, Any] | None:
        """Answer one JSON-RPC message. A notification, and anything that is not a request, gets
        no answer (None)."""
        return this.answer(message)[0]

    def answer(this, message: Any) -> tuple[dict[str, Any] | None, int]:
        """The answer to one message, and the HTTP status it travels with over HTTP."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _failure(None, INVALID_REQUEST, "A message must be one JSON-RPC 2.0 object."), 400
        if isResponse(message):
            return None, 202
        method, requestId = message.get("method"), message.get("id")
        if not isinstance(method, str):
            return _failure(requestId, INVALID_REQUEST, "The message names no method."), 400
        if "id" not in message:
            return None, 202  # a notification: notifications/initialized, notifications/cancelled
        if requestId is None or isinstance(requestId, bool) or not isinstance(requestId, (str, int)):
            return _failure(None, INVALID_REQUEST, "A request's id must be text or a whole number."), 400
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _failure(requestId, INVALID_PARAMS, "params must be an object."), 200
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        stateless = VERSION_KEY in meta
        if stateless:
            if meta[VERSION_KEY] != STATELESS_VERSION:
                return _failure(requestId, UNSUPPORTED_VERSION, "Unsupported protocol version",
                                {"supported": [STATELESS_VERSION, *HANDSHAKE_VERSIONS], "requested": meta[VERSION_KEY]}), 400
            if not isinstance(meta.get(CLIENT_CAPABILITIES_KEY), dict):
                return _failure(requestId, INVALID_PARAMS, f"The request's _meta must carry {CLIENT_CAPABILITIES_KEY}."), 400
        try:
            outcome = this.dispatch(method, params, stateless)
        except _Refused as refused:
            # A server of the newest revision says "no such method" with a 404 over HTTP
            status = 404 if stateless and refused.code == METHOD_NOT_FOUND else 200
            return _failure(requestId, refused.code, refused.message, refused.data), status
        except Exception as error:  # noqa: BLE001  (the caller is told something failed, not what)
            this.lastError = error
            return _failure(requestId, INTERNAL_ERROR, "The server failed to handle the request."), 200
        if stateless:
            outcome = {"resultType": "complete", **outcome,
                       "_meta": {**(outcome.get("_meta") or {}), SERVER_INFO_KEY: this.serverInfo()}}
        return {"jsonrpc": "2.0", "id": requestId, "result": outcome}, 200

    lastError: Exception | None = None

    def dispatch(this, method: str, params: dict[str, Any], stateless: bool) -> dict[str, Any]:
        if method == "tools/list":
            return this.listTools(params)
        if method == "tools/call":
            return this.callTool(params)
        if method == "server/discover" and stateless:
            discovered: dict[str, Any] = {"supportedVersions": [STATELESS_VERSION, *HANDSHAKE_VERSIONS],
                                          "capabilities": {"tools": {}}}
            if this.instructions:
                discovered["instructions"] = this.instructions
            return discovered
        if method == "initialize" and not stateless:
            return this.initialize(params)
        if method == "ping" and not stateless:
            return {}
        raise _Refused(METHOD_NOT_FOUND, f"Method not found: {method}")

    def initialize(this, params: dict[str, Any]) -> dict[str, Any]:
        """The handshake: answer with the caller's revision when we speak it, else our newest."""
        requested = params.get("protocolVersion")
        described: dict[str, Any] = {
            "protocolVersion": requested if requested in HANDSHAKE_VERSIONS else HANDSHAKE_VERSIONS[0],
            "capabilities": {"tools": {}}, "serverInfo": this.serverInfo()}
        if this.instructions:
            described["instructions"] = this.instructions
        return described

    def listTools(this, params: dict[str, Any]) -> dict[str, Any]:
        offered = list(this.tools().values())
        cursor = params.get("cursor")
        try:
            start = int(cursor) if cursor else 0
        except (TypeError, ValueError):
            raise _Refused(INVALID_PARAMS, "The cursor is not one this server gave out.") from None
        if start < 0 or start > len(offered):
            raise _Refused(INVALID_PARAMS, "The cursor is not one this server gave out.")
        listed: dict[str, Any] = {"tools": [this.definition(tool) for tool in offered[start:start + PAGE_SIZE]]}
        if start + PAGE_SIZE < len(offered):
            listed["nextCursor"] = str(start + PAGE_SIZE)
        return listed

    def definition(this, tool: Tool) -> dict[str, Any]:
        schema = dict(tool.toolParameters() or {})
        schema.setdefault("type", "object")
        return {"name": tool.toolName(), "description": tool.toolDescription(), "inputSchema": schema,
                "annotations": {"readOnlyHint": not tool.writes}}

    def callTool(this, params: dict[str, Any]) -> dict[str, Any]:
        name, arguments = params.get("name"), params.get("arguments", {})
        tool = this.tools().get(name) if isinstance(name, str) else None
        if tool is None:
            raise _Refused(INVALID_PARAMS, f"Unknown tool: {name}")
        if not isinstance(arguments, dict):
            raise _Refused(INVALID_PARAMS, "arguments must be an object.")
        # Tool.run checks the arguments and reports a failure in words, so the calling model can correct itself
        outcome = tool.run(ToolCall("mcp", tool.toolName(), arguments), dict(this.context))
        return {"content": [{"type": "text", "text": outcome.content}], "isError": bool(outcome.isError)}

    # Standard streams ---------------------------------------------------------------------------

    def serveStdio(this, input: Any = None, output: Any = None) -> None:
        """Serve one client over standard input and output until the input is closed.

        Only MCP messages may appear on standard output, so while serving, anything the app
        prints goes to standard error instead."""
        reading = input if input is not None else sys.stdin.buffer
        writing = output if output is not None else sys.stdout.buffer
        printed, sys.stdout = sys.stdout, sys.stderr
        try:
            while True:
                line = reading.readline()
                if not line:
                    break  # the client closed our input: time to leave
                if not line.strip():
                    continue
                answer = this.handleText(line)
                if answer is not None:
                    writing.write(json.dumps(answer, separators=(",", ":")).encode("utf-8") + b"\n")
                    writing.flush()
        except (BrokenPipeError, KeyboardInterrupt):
            pass
        finally:
            sys.stdout = printed

    def handleText(this, text: bytes | str) -> dict[str, Any] | None:
        try:
            message = json.loads(text.decode("utf-8") if isinstance(text, (bytes, bytearray)) else text)
        except ValueError:
            return _failure(None, PARSE_ERROR, "The message is not valid JSON.")
        return this.handle(message)

    # HTTP ---------------------------------------------------------------------------------------

    def handleHttp(this, method: str, headers: dict[str, str], body: bytes | str | dict[str, Any] | None,
                   host: str = "") -> tuple[int, dict[str, str], str]:
        """Answer one HTTP request to the MCP endpoint: (status, headers, body). It works with
        any web framework; respond() wraps it for Venom."""
        headers = {str(name).lower(): str(value) for name, value in (headers or {}).items()}
        asJson = {"Content-Type": "application/json"}
        origin = headers.get("origin")
        if origin and not this.originAllowed(origin, host or headers.get("host", "")):
            # A page on another site must not be able to drive a server on this machine
            return 403, asJson, json.dumps(_failure(None, INVALID_REQUEST, "This origin may not call the server."))
        if this.token is not None:
            sent = headers.get("authorization", "")
            given = sent[7:] if sent.lower().startswith("bearer ") else ""
            if not hmac.compare_digest(given.encode("utf-8"), this.token.encode("utf-8")):
                return 401, {**asJson, "WWW-Authenticate": "Bearer"}, json.dumps(_failure(None, INVALID_REQUEST, "A valid token is required."))
        if method.upper() != "POST":
            # No stream to listen on and no session to end: everything is a POST
            return 405, {"Allow": "POST"}, ""
        if isinstance(body, dict):
            message: Any = body
        else:
            try:
                message = json.loads(body.decode("utf-8") if isinstance(body, (bytes, bytearray)) else (body or ""))
            except ValueError:
                return 400, asJson, json.dumps(_failure(None, PARSE_ERROR, "The message is not valid JSON."))
        if not isinstance(message, dict):
            return 400, asJson, json.dumps(_failure(None, INVALID_REQUEST, "A message must be one JSON-RPC 2.0 object."))
        mismatch = this.headerMismatch(message, headers)
        if mismatch:
            return 400, asJson, json.dumps(mismatch)
        answer, status = this.answer(message)
        if answer is None:
            return 202, {}, ""
        return status, asJson, json.dumps(answer)

    def headerMismatch(this, message: dict[str, Any], headers: dict[str, str]) -> dict[str, Any] | None:
        """The headers repeat parts of the message so proxies can read them. A request whose
        headers say something else than its body is refused."""
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        requestId = message.get("id")
        sentVersion = headers.get("mcp-protocol-version")
        if VERSION_KEY not in meta:
            if sentVersion and sentVersion not in HANDSHAKE_VERSIONS and message.get("method") != "initialize":
                return _failure(requestId, UNSUPPORTED_VERSION, "Unsupported protocol version",
                                {"supported": [STATELESS_VERSION, *HANDSHAKE_VERSIONS], "requested": sentVersion})
            return None
        if "id" not in message:
            return None
        expected = {"mcp-protocol-version": meta[VERSION_KEY], "mcp-method": message.get("method")}
        target = NAMED_METHODS.get(str(message.get("method")))
        if target and params.get(target) is not None:
            expected["mcp-name"] = params[target]
        for header, value in expected.items():
            sent = headers.get(header)
            if sent is None:
                return _failure(requestId, HEADER_MISMATCH, f"Header mismatch: the {header} header is missing.")
            if plainHeaderValue(sent) != str(value):
                return _failure(requestId, HEADER_MISMATCH,
                                f"Header mismatch: {header} header value '{plainHeaderValue(sent)}' does not match body value '{value}'")
        return None

    def originAllowed(this, origin: str, host: str) -> bool:
        if origin in this.allowedOrigins or "*" in this.allowedOrigins:
            return True
        return bool(host) and urlsplit(origin).netloc.lower() == host.lower()

    def respond(this, request: Any) -> Any:
        """The MCP endpoint as a Venom route:

            Route.post('/mcp', server.respond)

        Set token= on the server, or put the route behind your own auth middleware."""
        from starlette.responses import Response

        body = getattr(request, "body", None)
        if not isinstance(body, (bytes, bytearray, str)):
            body = request.json() if callable(getattr(request, "json", None)) else None
        status, headers, text = this.handleHttp(getattr(request, "method", "POST"), dict(getattr(request, "headers", {}) or {}), body)
        return Response(text, status_code=status, headers=headers)


class _Refused(Exception):
    def __init__(this, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        this.code, this.message, this.data = code, message, data


def _failure(requestId: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    problem: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        problem["data"] = data
    answer: dict[str, Any] = {"jsonrpc": "2.0", "error": problem}
    if requestId is not None:
        answer["id"] = requestId
    return answer
