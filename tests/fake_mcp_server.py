"""A tiny MCP server of the older kind (it opens with `initialize`), written with nothing but the
standard library, so the client is tested against a real subprocess and not only against itself.

    python fake_mcp_server.py              answers server/discover with "method not found"
    python fake_mcp_server.py silent       never answers server/discover, as some old servers do
    python fake_mcp_server.py modern       serves with venom_ai's own McpServer instead
"""

import json
import sys


def legacy(silentDiscover):
    initialized = False
    for line in sys.stdin:
        message = json.loads(line)
        method, requestId = message.get("method"), message.get("id")
        if requestId is None:
            if method == "notifications/initialized":
                initialized = True
            continue
        if method == "server/discover":
            if silentDiscover:
                continue
            answer = {"error": {"code": -32601, "message": "Method not found"}}
        elif method == "initialize":
            answer = {"result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {"listChanged": True}},
                                 "serverInfo": {"name": "fake-legacy", "version": "1.0"}, "instructions": "Use add for sums."}}
        elif not initialized:
            answer = {"error": {"code": -32002, "message": "Not initialized"}}
        elif method == "tools/list":
            cursor = (message.get("params") or {}).get("cursor")
            if cursor is None:
                answer = {"result": {"tools": [{"name": "add", "description": "Add two numbers.", "inputSchema": {
                    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
                    "annotations": {"readOnlyHint": True}}],
                    "nextCursor": "page-2"}}
            else:
                answer = {"result": {"tools": [
                    {"name": "slow", "description": "Never finishes in time.", "inputSchema": {"type": "object"}},
                    {"name": "crash", "description": "Stops the server.", "inputSchema": {"type": "object"}},
                    {"name": "delete.file", "description": "Delete a file.", "inputSchema": {"type": "object"},
                     "annotations": {"readOnlyHint": False}}]}}
        elif method == "tools/call":
            name = message["params"]["name"]
            arguments = message["params"].get("arguments") or {}
            if name == "add":
                total = arguments["a"] + arguments["b"]
                answer = {"result": {"content": [{"type": "text", "text": f"The sum is {total}."}],
                                     "structuredContent": {"sum": total}}}
            elif name == "slow":
                continue  # never answered, while the server goes on reading
            elif name == "crash":
                sys.stderr.write("fatal: the fake server was told to stop\n")
                sys.stderr.flush()
                sys.exit(3)
            else:
                answer = {"result": {"content": [{"type": "text", "text": "No such file."}], "isError": True}}
        else:
            answer = {"error": {"code": -32601, "message": "Method not found"}}
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": requestId, **answer}) + "\n")
        sys.stdout.flush()


def modern():
    from venom_ai import McpServer, tool

    @tool
    def greet(name: str) -> str:
        """Greet someone by name."""
        print("this line must not reach the client")
        return f"Hello, {name}!"

    McpServer("fake-modern", tools=[greet], version="2.0").serveStdio()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "modern":
        modern()
    else:
        legacy(silentDiscover=mode == "silent")
