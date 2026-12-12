"""How MCP messages travel: a subprocess's standard streams, HTTP, or a call in this process.

Every message is one JSON-RPC 2.0 object. A transport sends one and, for a request, waits for
the response that carries the same id.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable
from typing import Any

from venom_ai.exceptions import AiError

# The newest revision: no handshake, every request says which version it speaks.
STATELESS_VERSION = "2026-07-28"
# The revisions that open with an `initialize` handshake, newest first.
HANDSHAKE_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

VERSION_KEY = "io.modelcontextprotocol/protocolVersion"
CLIENT_INFO_KEY = "io.modelcontextprotocol/clientInfo"
CLIENT_CAPABILITIES_KEY = "io.modelcontextprotocol/clientCapabilities"
SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
HEADER_MISMATCH = -32020
MISSING_CLIENT_CAPABILITY = -32021
UNSUPPORTED_VERSION = -32022
# Only a server of the newest revision answers with these
STATELESS_ERRORS = (HEADER_MISMATCH, MISSING_CLIENT_CAPABILITY, UNSUPPORTED_VERSION)

# Methods whose target is mirrored into the Mcp-Name header on HTTP
NAMED_METHODS = {"tools/call": "name", "prompts/get": "name", "resources/read": "uri"}


class McpError(AiError):
    """An MCP server answered with an error, or could not be reached. code and data are the
    JSON-RPC error's, when the server sent one."""

    def __init__(this, message: str, *, code: int | None = None, data: Any = None, status: int | None = None) -> None:
        super().__init__(message)
        this.code = code
        this.data = data
        this.status = status


class McpTimeout(McpError):
    """The server did not answer in time."""


class McpDisconnected(McpError):
    """The connection to the server is gone: the process exited, or the session ended."""


def isResponse(message: Any) -> bool:
    return isinstance(message, dict) and "method" not in message and ("result" in message or "error" in message)


def statelessVersion(message: dict[str, Any]) -> str | None:
    """The version a message of the newest revision declares in its _meta, if it does."""
    meta = (message.get("params") or {}).get("_meta") if isinstance(message.get("params"), dict) else None
    version = meta.get(VERSION_KEY) if isinstance(meta, dict) else None
    return version if isinstance(version, str) else None


def headerValue(value: Any) -> str:
    """A value as an HTTP header: as it is when plain ASCII, otherwise base64 between markers."""
    text = ("true" if value else "false") if isinstance(value, bool) else str(value)
    plain = all(0x21 <= ord(character) <= 0x7E or character in " \t" for character in text)
    if not plain or text != text.strip() or (text.startswith("=?base64?") and text.endswith("?=")):
        return "=?base64?" + base64.b64encode(text.encode("utf-8")).decode("ascii") + "?="
    return text


def plainHeaderValue(value: str) -> str:
    """headerValue() undone."""
    if value.startswith("=?base64?") and value.endswith("?="):
        try:
            return base64.b64decode(value[9:-2]).decode("utf-8")
        except ValueError:
            return value
    return value


class Transport:
    """One way of reaching a server."""

    # 'stdio', 'http' or 'direct'
    kind = ""
    # Called with every notification the server sends
    onNotification: Callable[[dict[str, Any]], None] | None = None

    def open(this) -> None:
        pass

    def send(this, message: dict[str, Any], timeout: float | None = None, headers: dict[str, str] | None = None) -> dict[str, Any] | None:
        """Send one message. A request (it has an id) returns the response; a notification returns None."""
        raise NotImplementedError

    def close(this) -> None:
        pass

    def notified(this, message: dict[str, Any]) -> None:
        if this.onNotification is not None:
            try:
                this.onNotification(message)
            except Exception:  # noqa: BLE001  (a listener must not break the connection)
                pass


class DirectTransport(Transport):
    """A server in this same process: messages are handed to it as they are. For tests, and for
    giving an agent the tools of an McpServer the app itself defines."""

    kind = "direct"

    def __init__(this, server: Any) -> None:
        this.server = server
        this.sent: list[dict[str, Any]] = []

    def send(this, message: dict[str, Any], timeout: float | None = None, headers: dict[str, str] | None = None) -> dict[str, Any] | None:
        # Through JSON and back, so nothing crosses that could not cross a real connection
        this.sent.append(json.loads(json.dumps(message)))
        answer = this.server.handle(json.loads(json.dumps(message)))
        return json.loads(json.dumps(answer)) if answer is not None else None


class _Waiting:
    def __init__(this) -> None:
        this.arrived = threading.Event()
        this.response: dict[str, Any] | None = None


class StdioTransport(Transport):
    """A server started as a subprocess. Messages are lines of JSON on its standard input and
    output; what it writes to standard error is kept for error messages and otherwise ignored."""

    kind = "stdio"

    def __init__(this, command: str, args: list[str] | tuple[str, ...] = (), *, env: dict[str, str] | None = None,
                 cwd: str | None = None, shutdownWait: float = 2.0) -> None:
        this.command = command
        this.args = [str(argument) for argument in args]
        this.env = dict(env or {})
        this.cwd = cwd
        this.shutdownWait = shutdownWait
        this.process: subprocess.Popen | None = None
        this.errors: deque[str] = deque(maxlen=20)
        this._waiting: dict[Any, _Waiting] = {}
        this._lock = threading.Lock()
        this._writing = threading.Lock()
        this._threads: list[threading.Thread] = []

    def open(this) -> None:
        # On Windows a command such as `npx` is really npx.cmd: which() finds the file to run
        executable = shutil.which(this.command, path={**os.environ, **this.env}.get("PATH")) or this.command
        options: dict[str, Any] = {}
        if sys.platform == "win32":
            options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            this.process = subprocess.Popen(
                [executable, *this.args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env={**os.environ, **this.env}, cwd=this.cwd, **options)
        except OSError as error:
            raise McpError(f"The MCP server could not be started ({this.command}): {error}") from error
        this.errors.clear()
        this._threads = [threading.Thread(target=this.readMessages, args=(this.process,), daemon=True, name="mcp-stdout"),
                         threading.Thread(target=this.readErrors, args=(this.process,), daemon=True, name="mcp-stderr")]
        for thread in this._threads:
            thread.start()

    @property
    def running(this) -> bool:
        return this.process is not None and this.process.poll() is None

    def send(this, message: dict[str, Any], timeout: float | None = None, headers: dict[str, str] | None = None) -> dict[str, Any] | None:
        if not this.running:
            raise McpDisconnected("The MCP server is not running." + this.lastErrors())
        requestId = message.get("id") if "method" in message else None
        waiting = _Waiting() if requestId is not None else None
        if waiting is not None:
            with this._lock:
                this._waiting[requestId] = waiting
        try:
            this.write(message)
            if waiting is None:
                return None
            if not waiting.arrived.wait(timeout):
                if message.get("method") != "initialize":
                    # Tell the server to stop working on a request nobody waits for any more
                    try:
                        this.write({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                    "params": {"requestId": requestId, "reason": "The client stopped waiting."}})
                    except McpError:
                        pass
                raise McpTimeout(f"The MCP server did not answer '{message.get('method')}' within {timeout:g} seconds.")
            if waiting.response is None:
                raise McpDisconnected("The MCP server exited before it answered." + this.lastErrors())
            return waiting.response
        finally:
            if waiting is not None:
                with this._lock:
                    this._waiting.pop(requestId, None)

    def write(this, message: dict[str, Any]) -> None:
        # json.dumps never writes a raw newline, so one message is always exactly one line
        line = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
        with this._writing:
            try:
                this.process.stdin.write(line)
                this.process.stdin.flush()
            except (OSError, ValueError, AttributeError) as error:
                raise McpDisconnected(f"The MCP server is not reading any more: {error}." + this.lastErrors()) from error

    def readMessages(this, process: subprocess.Popen) -> None:
        try:
            for line in process.stdout:
                try:
                    message = json.loads(line.decode("utf-8"))
                except ValueError:
                    continue  # not a message: a server that prints to stdout by mistake
                if isResponse(message):
                    with this._lock:
                        waiting = this._waiting.get(message.get("id"))
                    if waiting is not None:
                        waiting.response = message
                        waiting.arrived.set()
                elif isinstance(message, dict) and "method" in message and "id" in message:
                    this.answerServer(message)
                elif isinstance(message, dict) and "method" in message:
                    this.notified(message)
        except (OSError, ValueError):
            pass
        # The stream ended: nobody will answer the requests still waiting
        with this._lock:
            stillWaiting = list(this._waiting.values())
        for waiting in stillWaiting:
            waiting.arrived.set()

    def answerServer(this, message: dict[str, Any]) -> None:
        """A server of an older revision may ask the client something. A ping is answered;
        anything else is declined, because this client offers the server nothing to call."""
        if message["method"] == "ping":
            answer: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
        else:
            answer = {"jsonrpc": "2.0", "id": message["id"],
                      "error": {"code": METHOD_NOT_FOUND, "message": f"Method not found: {message['method']}"}}
        try:
            this.write(answer)
        except McpError:
            pass

    def readErrors(this, process: subprocess.Popen) -> None:
        try:
            for line in process.stderr:
                this.errors.append(line.decode("utf-8", "replace").rstrip())
        except (OSError, ValueError):
            pass

    def lastErrors(this) -> str:
        return (" Its last output: " + " | ".join(list(this.errors)[-5:])) if this.errors else ""

    def close(this) -> None:
        """Close the server's input and wait for it to leave; a server that stays is stopped."""
        process, this.process = this.process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(this.shutdownWait)
        except subprocess.TimeoutExpired:
            this.stop(process)
        for stream in (process.stdout, process.stderr):
            try:
                stream.close()
            except OSError:
                pass
        for thread in this._threads:
            thread.join(1.0)
        this._threads = []

    def stop(this, process: subprocess.Popen) -> None:
        if sys.platform == "win32":
            # A .cmd wrapper starts the real server as a child: /T stops the whole tree
            try:
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, timeout=10,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.SubprocessError):
                pass
            if process.poll() is None:
                process.kill()
        else:
            process.terminate()
            try:
                process.wait(this.shutdownWait)
            except subprocess.TimeoutExpired:
                process.kill()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            pass


class HttpTransport(Transport):
    """A server reached over Streamable HTTP: every message is one POST to one address, and the
    answer is either a JSON object or a short stream of server-sent events."""

    kind = "http"

    def __init__(this, url: str, *, headers: dict[str, str] | None = None, opener: Any = None) -> None:
        this.url = url
        this.headers = dict(headers or {})
        this.opener = opener or urllib.request.build_opener()
        # Set by the client after an `initialize` handshake, and sent with every later request
        this.protocolVersion: str | None = None
        this.sessionId: str | None = None

    def send(this, message: dict[str, Any], timeout: float | None = None, headers: dict[str, str] | None = None) -> dict[str, Any] | None:
        sending = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **this.headers}
        declared = statelessVersion(message)
        if declared:
            sending["MCP-Protocol-Version"] = declared
            sending["Mcp-Method"] = str(message.get("method", ""))
            target = NAMED_METHODS.get(sending["Mcp-Method"])
            if target and (message.get("params") or {}).get(target) is not None:
                sending["Mcp-Name"] = headerValue(message["params"][target])
        elif this.protocolVersion and message.get("method") != "initialize":
            sending["MCP-Protocol-Version"] = this.protocolVersion
        if this.sessionId and message.get("method") != "initialize":
            sending["MCP-Session-Id"] = this.sessionId
        sending.update(headers or {})
        request = urllib.request.Request(this.url, data=json.dumps(message).encode("utf-8"), headers=sending, method="POST")
        try:
            with this.opener.open(request, timeout=timeout) as response:
                if message.get("method") == "initialize" and response.headers.get("MCP-Session-Id"):
                    this.sessionId = response.headers.get("MCP-Session-Id")
                if "id" not in message or response.status == 202:
                    return None
                if "text/event-stream" in (response.headers.get("Content-Type") or ""):
                    return this.readEvents(response, message["id"], timeout)
                return this.asMessage(response.read(), response.status)
        except urllib.error.HTTPError as error:
            raise this.refused(error, hadSession="MCP-Session-Id" in sending) from error
        except TimeoutError as error:
            raise McpTimeout(f"The MCP server did not answer '{message.get('method')}' within {timeout:g} seconds.") from error
        except (urllib.error.URLError, OSError) as error:
            if isinstance(getattr(error, "reason", None), TimeoutError):
                raise McpTimeout(f"The MCP server did not answer '{message.get('method')}' within {timeout:g} seconds.") from error
            raise McpDisconnected(f"The MCP server at {this.url} could not be reached: {error}") from error

    def asMessage(this, body: bytes, status: int) -> dict[str, Any]:
        try:
            message = json.loads(body.decode("utf-8"))
        except ValueError as error:
            raise McpError(f"The MCP server answered with something that is not JSON (HTTP {status}).", status=status) from error
        if not isResponse(message):
            raise McpError(f"The MCP server answered with something that is not a response (HTTP {status}).", status=status)
        return message

    def readEvents(this, response: Any, requestId: Any, timeout: float | None) -> dict[str, Any]:
        """Read server-sent events until the response to our request arrives. Notifications on
        the way are passed on; lines that start with a colon are keep-alives."""
        data: list[str] = []
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
                continue
            if line or not data:
                continue  # an id:, event: or retry: field, a comment, or an empty event
            text, data = "\n".join(data), []
            try:
                message = json.loads(text)
            except ValueError:
                continue
            if isResponse(message) and message.get("id") == requestId:
                return message
            if isinstance(message, dict) and "method" in message and "id" in message:
                this.answerServer(message, timeout)
            elif isinstance(message, dict) and "method" in message:
                this.notified(message)
        raise McpDisconnected("The MCP server closed the stream before it answered.")

    def answerServer(this, message: dict[str, Any], timeout: float | None) -> None:
        """A server of an older revision may ask the client something in the middle of a stream."""
        if message["method"] == "ping":
            answer: dict[str, Any] = {"jsonrpc": "2.0", "id": message["id"], "result": {}}
        else:
            answer = {"jsonrpc": "2.0", "id": message["id"],
                      "error": {"code": METHOD_NOT_FOUND, "message": f"Method not found: {message['method']}"}}
        try:
            this.send(answer, timeout)
        except McpError:
            pass

    def refused(this, error: urllib.error.HTTPError, *, hadSession: bool) -> McpError:
        """An HTTP error as an McpError, with the JSON-RPC error from its body when there is one."""
        try:
            body = json.loads(error.read().decode("utf-8"))
        except (ValueError, OSError):
            body = None
        detail = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else {}
        words = detail.get("message") or error.reason or "no reason given"
        if error.code == 404 and hadSession and not detail:
            return McpDisconnected("The MCP server ended the session.", status=404)
        return McpError(f"The MCP server refused the request (HTTP {error.code}): {words}",
                        code=detail.get("code"), data=detail.get("data"), status=error.code)

    def close(this) -> None:
        """A session the server gave out is handed back. A server may refuse that; it is not an error."""
        if not this.sessionId:
            return
        headers = {**this.headers, "MCP-Session-Id": this.sessionId}
        if this.protocolVersion:
            headers["MCP-Protocol-Version"] = this.protocolVersion
        this.sessionId = None
        try:
            this.opener.open(urllib.request.Request(this.url, headers=headers, method="DELETE"), timeout=5).close()
        except (urllib.error.URLError, OSError):
            pass
