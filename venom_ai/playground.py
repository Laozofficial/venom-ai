"""The playground: a page for trying the app's agents while developing it.

Open /ai/playground with APP_DEBUG on. It lists your agents, lets you chat with each one (the
answer streams in as it is written), and shows the last traces: every model call with its
tokens and time, and every tool call with what went in and what came out.

It exists only while developing. The routes are registered only when APP_DEBUG is on and
APP_ENV is not 'production', and every request checks both again, so a playground left in
the code is never reachable in production. Turn it off entirely with 'playground': False in
config/ai.py; pick its address and agents with:

    'playground': {'path': '/ai/playground', 'agents': ['app.Ai.Agents.SupportAgent.SupportAgent']},

With no list, every Agent class in app/Ai/Agents is offered.
"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from venom_ai.tracing import MemoryExporter, Tracing

log = logging.getLogger("venom_ai")

PRODUCTION_NAMES = ("production", "prod", "live")


def developing(config: Any = None) -> bool:
    """True only while APP_DEBUG is on and APP_ENV does not say production."""
    if config is None:
        try:
            from venom.support.config import config
        except ImportError:
            return False
    try:
        debug, environment = config("app.debug"), config("app.env")
    except Exception:  # noqa: BLE001  (no config loaded: not a running app)
        return False
    if isinstance(debug, str):
        debug = debug.strip().lower() in ("1", "true", "yes", "on")
    return bool(debug) and str(environment or "production").strip().lower() not in PRODUCTION_NAMES


class Playground:
    def __init__(this, agents: list[Any] | None = None, path: str = "/ai/playground", config: Any = None,
                 traceLimit: int = 500) -> None:
        this.path = "/" + path.strip("/")
        this._agents = agents
        this._config = config
        this.traces = MemoryExporter(limit=traceLimit)

    # Who may see it -----------------------------------------------------------------------------

    def enabled(this) -> bool:
        return developing(this._config)

    def register(this, route: Any = None) -> bool:
        """Add the playground's routes, when developing. Returns whether it did."""
        if not this.enabled():
            return False
        if route is None:
            from venom.routing.route import Route as route
        added = [route.get(this.path, this.page), route.get(this.path + "/agents", this.agentList),
                 route.post(this.path + "/chat", this.chat), route.get(this.path + "/traces", this.traceList)]
        for definition in added:
            # Made at boot, never written to the route cache
            if hasattr(definition, "isInternal"):
                definition.isInternal = True
        if this.traces not in Tracing.exporters:
            Tracing.export(this.traces)
        return True

    def refused(this, request: Any = None) -> Any:
        """None when the request may go on; otherwise the response that turns it away."""
        from starlette.responses import JSONResponse, PlainTextResponse

        if not this.enabled():
            return PlainTextResponse("Not Found", status_code=404)
        headers = {str(name).lower(): str(value) for name, value in (getattr(request, "headers", None) or {}).items()}
        origin = headers.get("origin")
        if origin and urlsplit(origin).netloc.lower() != headers.get("host", "").lower():
            # Another site's page must not drive your agents (and their tools) through a developer's browser
            return JSONResponse({"error": "The playground only answers pages from its own address."}, status_code=403)
        return None

    # Agents -------------------------------------------------------------------------------------

    def agents(this) -> dict[str, type]:
        """The agents offered, by name."""
        from venom_ai.agent import Agent

        listed = this._agents
        if listed is None:
            listed = this.setting("agents")
        found: list[type] = []
        if listed is None:
            found = discoverAgents(Path.cwd() / "app" / "Ai" / "Agents")
        else:
            for candidate in listed:
                resolved = _resolve(candidate) if isinstance(candidate, str) else candidate
                if isinstance(resolved, Agent):
                    resolved = type(resolved)
                if isinstance(resolved, type) and issubclass(resolved, Agent):
                    found.append(resolved)
        return {agentClass().agentName(): agentClass for agentClass in found}

    def setting(this, key: str) -> Any:
        from venom_ai.manager import Ai

        settings = Ai.config("playground")
        return settings.get(key) if isinstance(settings, dict) else None

    # Routes -------------------------------------------------------------------------------------

    def page(this, request: Any = None) -> Any:
        from starlette.responses import HTMLResponse

        return this.refused(request) or HTMLResponse(PAGE.replace("__BASE__", json.dumps(this.path)),
                                                     headers={"Cache-Control": "no-store"})

    def agentList(this, request: Any = None) -> Any:
        from starlette.responses import JSONResponse

        refusal = this.refused(request)
        if refusal:
            return refusal
        listed = []
        for name, agentClass in this.agents().items():
            agent = agentClass()
            tools = []
            try:
                from venom_ai.tools import asTools

                tools = [{"name": tool.toolName(), "description": tool.toolDescription(), "writes": bool(tool.writes)}
                         for tool in asTools(agent.toolsFor())]
            except Exception as error:  # noqa: BLE001  (a tool server that cannot be reached is shown, not fatal)
                tools = [{"name": "(could not list tools)", "description": str(error), "writes": False}]
            listed.append({"name": name, "class": agentClass.__name__, "description": agent.description
                           or (inspect.getdoc(agentClass) or "").split("\n")[0], "provider": agent.provider or "",
                           "model": agent.model or "", "tools": tools})
        return JSONResponse({"agents": listed})

    def chat(this, request: Any = None) -> Any:
        from starlette.responses import JSONResponse

        from venom_ai.venom import streamResponse

        refusal = this.refused(request)
        if refusal:
            return refusal
        headers = {str(name).lower(): str(value) for name, value in (getattr(request, "headers", None) or {}).items()}
        if "application/json" not in headers.get("content-type", ""):
            # A JSON body cannot be sent by a plain form on another site without the browser asking first
            return JSONResponse({"error": "Send the message as JSON."}, status_code=415)
        try:
            body = json.loads(getattr(request, "body", b"") or b"{}")
        except ValueError:
            return JSONResponse({"error": "The body is not valid JSON."}, status_code=400)
        agentClass = this.agents().get(str(body.get("agent") or ""))
        if agentClass is None:
            return JSONResponse({"error": f"There is no agent named {body.get('agent')!r}."}, status_code=404)
        agent = agentClass().conversation(str(body.get("conversationId") or uuid.uuid4().hex))
        decision = body.get("decision")
        if decision == "confirm":
            events = agent.streamConfirm()
        elif decision == "reject":
            events = agent.streamReject(str(body.get("reason") or ""))
        else:
            events = agent.stream(str(body.get("message") or ""))
        return streamResponse(events)

    def traceList(this, request: Any = None) -> Any:
        from starlette.responses import JSONResponse

        refusal = this.refused(request)
        if refusal:
            return refusal
        traces = this.traces.traces()[-20:]
        return JSONResponse({"traces": [[span.toDict() for span in trace] for trace in reversed(traces)]})


def discoverAgents(folder: Path) -> list[type]:
    """Every Agent class defined in the files of a folder, such as app/Ai/Agents."""
    from venom_ai.agent import Agent

    found: list[type] = []
    if not folder.is_dir():
        return found
    root = Path.cwd()
    for file in sorted(folder.glob("*.py")):
        if file.name.startswith("_"):
            continue
        try:
            moduleName = ".".join(file.resolve().relative_to(root.resolve()).with_suffix("").parts)
            module = importlib.import_module(moduleName)
        except Exception:  # noqa: BLE001  (one broken file does not hide the others)
            log.exception("The playground could not load %s", file)
            continue
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, Agent) and value is not Agent \
                    and value.__module__ == module.__name__ and value not in found:
                found.append(value)
    return found


def _resolve(path: str) -> Any:
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>Agent playground</title>
<style>
  :root { --ink: #16181d; --muted: #646b78; --line: #e3e6eb; --soft: #f5f6f8; --accent: #3b5bdb; --bad: #c92a2a; --good: #2b8a3e; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink); background: #fff; }
  header { padding: 14px 20px; border-bottom: 1px solid var(--line); display: flex; gap: 12px; align-items: baseline; }
  header h1 { font-size: 16px; margin: 0; }
  header span { color: var(--muted); font-size: 13px; }
  main { display: grid; grid-template-columns: 240px 1fr 380px; height: calc(100vh - 50px); }
  aside, section { overflow: auto; }
  #agents { border-right: 1px solid var(--line); padding: 10px; }
  .agent { padding: 8px 10px; border-radius: 8px; cursor: pointer; margin-bottom: 4px; }
  .agent:hover { background: var(--soft); }
  .agent.chosen { background: #edf2ff; }
  .agent b { display: block; }
  .agent small { color: var(--muted); }
  #chat { display: flex; flex-direction: column; }
  #messages { flex: 1; overflow: auto; padding: 16px 20px; }
  .message { max-width: 720px; margin: 0 0 12px; padding: 10px 12px; border-radius: 10px; white-space: pre-wrap; }
  .user { background: var(--soft); margin-left: auto; }
  .assistant { border: 1px solid var(--line); }
  .tool { font: 12px/1.4 ui-monospace, Consolas, monospace; color: var(--muted); margin: 0 0 8px; }
  .error { color: var(--bad); }
  .confirm button { margin-right: 8px; }
  form { display: flex; gap: 8px; padding: 12px 20px; border-top: 1px solid var(--line); }
  textarea { flex: 1; resize: vertical; min-height: 44px; padding: 10px; border: 1px solid var(--line); border-radius: 8px; font: inherit; }
  button { padding: 8px 14px; border: 0; border-radius: 8px; background: var(--accent); color: #fff; font: inherit; cursor: pointer; }
  button.plain { background: var(--soft); color: var(--ink); }
  button:disabled { opacity: .5; cursor: default; }
  #traces { border-left: 1px solid var(--line); padding: 10px 14px; }
  #traces h2 { font-size: 13px; margin: 6px 0 10px; display: flex; justify-content: space-between; align-items: center; }
  .trace { border: 1px solid var(--line); border-radius: 8px; padding: 8px; margin-bottom: 10px; }
  .span { display: grid; grid-template-columns: 1fr auto; gap: 4px; font-size: 12px; padding: 2px 0; }
  .span .details { grid-column: 1 / -1; color: var(--muted); font: 11px/1.4 ui-monospace, Consolas, monospace; white-space: pre-wrap; word-break: break-word; }
  .kind { display: inline-block; min-width: 46px; font-size: 11px; color: var(--muted); }
  .failed { color: var(--bad); }
  .empty { color: var(--muted); padding: 12px 4px; }
</style>
</head>
<body>
<header><h1>Agent playground</h1><span>Shown only while APP_DEBUG is on. Tools really run: point the app at test data.</span></header>
<main>
  <aside id="agents"><div class="empty">Loading agents...</div></aside>
  <section id="chat">
    <div id="messages"><div class="empty">Pick an agent and send it a message.</div></div>
    <form id="send">
      <textarea id="text" placeholder="Write a message" disabled></textarea>
      <button id="go" disabled>Send</button>
      <button id="restart" class="plain" type="button" disabled title="Start a new conversation">New</button>
    </form>
  </section>
  <aside id="traces"><h2>Last traces <button class="plain" id="reload" type="button">Refresh</button></h2><div id="traceList"></div></aside>
</main>
<script>
const base = __BASE__;
let chosen = null, conversationId = null, busy = false;
const element = (tag, className, text) => { const made = document.createElement(tag); if (className) made.className = className; if (text !== undefined) made.textContent = text; return made; };
const messages = document.getElementById('messages');

async function loadAgents() {
  const list = document.getElementById('agents');
  const answer = await fetch(base + '/agents').then(response => response.json());
  list.innerHTML = '';
  if (!answer.agents.length) { list.append(element('div', 'empty', 'No agents found in app/Ai/Agents.')); return; }
  for (const agent of answer.agents) {
    const row = element('div', 'agent');
    row.append(element('b', '', agent.name), element('small', '', agent.description || agent.class));
    row.title = agent.tools.map(tool => tool.name + (tool.writes ? ' (writes)' : '')).join(', ') || 'No tools';
    row.onclick = () => choose(agent, row);
    list.append(row);
  }
}

function choose(agent, row) {
  chosen = agent.name;
  document.querySelectorAll('.agent').forEach(other => other.classList.remove('chosen'));
  row.classList.add('chosen');
  restart();
  for (const id of ['text', 'go', 'restart']) document.getElementById(id).disabled = false;
  document.getElementById('text').focus();
}

function restart() {
  conversationId = crypto.randomUUID ? crypto.randomUUID() : String(Date.now());
  messages.innerHTML = '';
}

async function send(body) {
  if (busy || !chosen) return;
  busy = true;
  document.getElementById('go').disabled = true;
  const answer = element('div', 'message assistant', '');
  messages.append(answer);
  try {
    const response = await fetch(base + '/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ agent: chosen, conversationId, ...body }) });
    if (!response.ok) { answer.textContent = (await response.json()).error; answer.classList.add('error'); return; }
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let waiting = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      waiting += decoder.decode(value, { stream: true });
      let end;
      while ((end = waiting.indexOf('\n\n')) >= 0) {
        const block = waiting.slice(0, end); waiting = waiting.slice(end + 2);
        for (const line of block.split('\n')) if (line.startsWith('data: ')) show(JSON.parse(line.slice(6)), answer);
      }
    }
  } catch (error) {
    answer.textContent = 'The request failed: ' + error; answer.classList.add('error');
  } finally {
    busy = false;
    document.getElementById('go').disabled = false;
    messages.scrollTop = messages.scrollHeight;
    loadTraces();
  }
}

function show(event, answer) {
  if (event.type === 'text') answer.textContent += event.text;
  else if (event.type === 'reset') answer.textContent = '';
  else if (event.type === 'tool_call') answer.before(element('div', 'tool', 'calling ' + event.tool + ' ' + JSON.stringify(event.arguments)));
  else if (event.type === 'tool_result') answer.before(element('div', 'tool' + (event.isError ? ' error' : ''), event.tool + (event.isError ? ' failed (see the trace)' : ' finished (its result is in the trace)')));
  else if (event.type === 'error') { answer.textContent = event.message; answer.classList.add('error'); }
  else if (event.type === 'confirmation') {
    answer.textContent = event.text;
    const box = element('div', 'confirm');
    const yes = element('button', '', 'Confirm'), no = element('button', 'plain', 'Decline');
    yes.onclick = () => { box.remove(); send({ decision: 'confirm' }); };
    no.onclick = () => { box.remove(); send({ decision: 'reject' }); };
    box.append(yes, no);
    answer.after(box);
  } else if (event.type === 'done' && !answer.textContent) answer.textContent = event.text;
  messages.scrollTop = messages.scrollHeight;
}

async function loadTraces() {
  const list = document.getElementById('traceList');
  const answer = await fetch(base + '/traces').then(response => response.json());
  list.innerHTML = '';
  if (!answer.traces.length) { list.append(element('div', 'empty', 'No traces yet.')); return; }
  for (const trace of answer.traces) {
    const box = element('div', 'trace');
    for (const span of trace) {
      const row = element('div', 'span' + (span.status === 'error' ? ' failed' : ''));
      const name = element('div'); name.append(element('span', 'kind', span.kind), document.createTextNode(span.name));
      row.append(name, element('div', '', span.duration.toFixed(0) + ' ms'));
      const facts = [];
      const a = span.attributes;
      if (a.model) facts.push(a.model);
      if (a.inputTokens !== undefined) facts.push(a.inputTokens + ' in / ' + a.outputTokens + ' out tokens');
      if (span.kind === 'tool' && a.input) facts.push('in: ' + a.input);
      if (span.kind === 'tool' && a.output) facts.push('out: ' + a.output);
      if (span.error) facts.push(span.error);
      if (facts.length) row.append(element('div', 'details', facts.join('\n')));
      box.append(row);
    }
    list.append(box);
  }
}

document.getElementById('send').onsubmit = event => {
  event.preventDefault();
  const box = document.getElementById('text'), text = box.value.trim();
  if (!text) return;
  messages.querySelector('.empty')?.remove();
  messages.append(element('div', 'message user', text));
  box.value = '';
  send({ message: text });
};
document.getElementById('text').onkeydown = event => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); document.getElementById('send').requestSubmit(); } };
document.getElementById('restart').onclick = restart;
document.getElementById('reload').onclick = loadTraces;
loadAgents(); loadTraces();
</script>
</body>
</html>
"""
