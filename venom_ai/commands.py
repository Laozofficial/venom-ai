"""The console commands: ai:install, ai:eval, make:agent, make:tool, make:router, make:workflow and make:eval."""

from __future__ import annotations

import time
from pathlib import Path

from venom.console import Command

CONFIG_STUB = '''from venom import env

# The AI providers this app can talk to, and which one agents use when they do not say.
config = {
    'default': env('AI_PROVIDER', 'anthropic'),

    'providers': {
        'anthropic': {
            'driver': 'anthropic',
            'key': env('ANTHROPIC_API_KEY'),
            'model': env('ANTHROPIC_MODEL', 'claude-opus-5-5'),
        },
        'openai': {
            'driver': 'openai',
            'key': env('OPENAI_API_KEY'),
            'model': env('OPENAI_MODEL'),
            # Point this at any server that speaks the same API, a local model server included
            'base_url': env('OPENAI_BASE_URL'),
        },
    },

    # Where conversations are kept between requests: 'file', 'database' or 'memory'.
    # 'database' needs the ai_conversations table: run `venom migrate`.
    'memory': {
        'store': env('AI_MEMORY_STORE', 'file'),
        'table': 'ai_conversations',
    },

    # Embeddings turn text into vectors, for searching documents and recalling old messages.
    # They have their own provider, because not every chat provider offers them.
    'embeddings': {
        'default': env('AI_EMBEDDING_PROVIDER', 'openai'),

        'providers': {
            'openai': {
                'driver': 'openai',
                'key': env('OPENAI_API_KEY'),
                'model': env('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
                'base_url': env('OPENAI_BASE_URL'),
            },
        },
    },

    # Where vectors are kept: 'sqlite' (one file in storage/), 'pgvector' (PostgreSQL) or 'memory'.
    'vectors': {
        'store': env('AI_VECTOR_STORE', 'sqlite'),
        'connection': env('AI_VECTOR_CONNECTION'),
    },

    # How many times one run may call the model before the agent gives up.
    'max_steps': 10,

    # How many times a failed call is tried again before the next provider is used.
    'retries': 2,

    # Where traces of agent runs go: 'log', 'console', 'file' (storage/logs/ai-traces.jsonl)
    # or 'otel'. Empty means tracing is off and costs nothing.
    'tracing': {'exporters': []},

    # MCP servers whose tools your agents can use: Mcp.client('docs').
    # 'mcp': {'servers': {'docs': {'command': 'npx', 'args': ['-y', '@acme/docs-server']}}},

    # The page at /ai/playground, shown only while APP_DEBUG is on. False turns it off.
    'playground': True,
}
'''

MIGRATION_STUB = '''from venomorm import Migration, Schema


class CreateAiConversationsTable(Migration):
    def up(this):
        with Schema.create('ai_conversations') as table:
            table.string('id').primary()
            table.string('agent').nullable().index()
            table.longText('messages')
            table.integer('updated_at').index()

    def down(this):
        Schema.dropIfExists('ai_conversations')
'''

# What differs between a Claude agent and an OpenAI agent. Everything else in the file is the same,
# which is the point: tools, conversations and streaming are written once and work on both.
AGENT_PROVIDERS = {
    'claude': {
        'label': 'Claude (Anthropic)',
        'provider': 'anthropic',
        'title': 'Claude',
        'install': 'pip install "venom-ai[anthropic]"',
        'envKey': 'ANTHROPIC_API_KEY',
        'model': '''    # The Claude model to use. Leave it empty to use ANTHROPIC_MODEL from .env.
    model = 'claude-opus-5-5'
''',
        'tuning': '''    # How hard Claude thinks before it answers: 'low', 'medium' or 'high'.
    # Higher is slower and costs more. Remove the # to set it.
    # effort = 'medium'
''',
        'other': 'openai',
    },
    'openai': {
        'label': 'OpenAI',
        'provider': 'openai',
        'title': 'OpenAI',
        'install': 'pip install "venom-ai[openai]"',
        'envKey': 'OPENAI_API_KEY',
        'model': '''    # The OpenAI model to use. Empty means OPENAI_MODEL from .env, so set that there,
    # or write the model's name here.
    model = ''
''',
        'tuning': '''    # How varied the answers are, from 0 (always the same) to 1 (more creative).
    # Some OpenAI models do not accept it. Remove the # to set it.
    # temperature = 0.7
''',
        'other': 'anthropic',
    },
}

AGENT_STUB = '''from venom_ai import Agent, ToolError, tool


# ---------------------------------------------------------------------------
# Tools: what this agent is allowed to do.
#
# A tool is a normal function with @tool above it. {title} reads the text in
# the triple quotes to decide when to call it, so write it like an instruction.
# Each "name (type): ..." line describes one input. The types you can write are:
# text, number, whole number, yes/no, list of text, one of a, b or c.
# ---------------------------------------------------------------------------

@tool
def lookUpOrder(orderNumber):
    """Look up an order and say where it is.

    orderNumber (text): The order number the customer gave.
    """
    # Replace this with your own code, for example:
    #   order = Order.where('number', orderNumber).first()
    order = None

    if order is None:
        # ToolError tells {title} what went wrong, in your own words.
        # It can then try again or explain the problem to the user.
        raise ToolError('There is no order numbered ' + orderNumber + '.')

    return order


@tool(writes=True)
def refundOrder(orderNumber, reason):
    """Refund an order to the customer.

    orderNumber (text): The order number to refund.
    reason (text): Why the customer wants a refund.
    """
    # writes=True marks a tool that changes something. The agent does not run it
    # on {title}'s word alone: it stops and asks the user to confirm first.
    # See approve() below, and "Confirm an action" at the bottom of this file.
    return 'Order ' + orderNumber + ' was refunded.'


# ---------------------------------------------------------------------------
# The agent.
# ---------------------------------------------------------------------------

class {name}(Agent):
    # This agent runs on {title}. Your key goes in .env as {envKey}.
    provider = '{provider}'

{model}
    # What the agent is told about its job: what it is for, who it is talking to,
    # and how its answers should read.
    instructions = """
    You are a helpful assistant for our customers. Be brief and friendly.
    If you do not know something, say so.
    """

    # The tools from above that this agent may call.
    tools = [lookUpOrder, refundOrder]

    # How many times one question may go back and forth with {title} (each tool call is one).
    maxSteps = 10

    # How many earlier messages of a conversation are sent along with a new one.
    maxHistory = 20

{tuning}
    # If {title} is down, try these providers next. Remove the # to turn it on.
    # fallback = ['{other}']

    def approve(this, call):
        """Asked before any tool marked writes=True runs. Your code decides, not {title}.
        Return one of:
          'confirm'   stop and ask the user to confirm (nothing runs until they say yes)
          True        run it now
          'escalate'  do not run it, send it to a member of staff to review
          a sentence  do not run it, and tell {title} why"""
        return 'confirm'


# ---------------------------------------------------------------------------
# How to use it, from a controller or anywhere else:
#
#   from app.Ai.Agents.{name} import {name}
#
#   Ask one question:
#       answer = {name}().prompt('Where is order 1042?')
#       answer.text
#
#   Keep a conversation going (save answer.conversationId in the session):
#       answer = {name}().conversation().prompt('My order number is 1042.')
#       {name}().conversation(answer.conversationId).prompt('Has it shipped?')
#
#   Tell the agent who it is talking to. A tool that has an input named
#   "context" receives this; {title} never sees it:
#       {name}().using(user=request.user()).prompt('Where is my order?')
#
#   Confirm an action. When a writes=True tool is waiting, the answer says so:
#       answer = {name}().conversation().prompt('Refund order 1042')
#       answer.needsConfirmation      # True
#       answer.text                   # 'Please confirm: refundOrder (...)'
#   When the user presses Yes (or No), in a later request:
#       {name}().conversation(answer.conversationId).confirm()
#       {name}().conversation(answer.conversationId).reject()
#
#   Show the answer as it is written (in a controller):
#       from venom_ai.venom import streamResponse
#       return streamResponse({name}().stream(request.input('message')))
#
#   Test it without calling {title}:
#       from venom_ai import Ai
#       Ai.fake(['Order 1042 has shipped.'])
#
# The full guide: https://venom.twelveai.app/docs/0.x/ai
# ---------------------------------------------------------------------------
'''

TOOL_STUB = '''from venom_ai import tool


@tool
def {function}(query):
    """Say in one sentence what this tool does. The model reads this to decide when to call it.

    query (text): Describe each input on its own line, like this one.
    """
    return 'Replace this with the real result.'
'''

ROUTER_STUB = '''from venom_ai import Router

# Import the agents this router chooses between, for example:
#   from app.Ai.Agents.OrdersAgent import OrdersAgent
#   from app.Ai.Agents.BillingAgent import BillingAgent


class {name}(Router):
    # One message goes to one of these agents. Give every agent a `description`
    # (one sentence on what it is for) and `keywords` (words that mean a message
    # is for it). The last agent in the list answers when nothing else fits.
    agents = []

    # When the keywords do not settle it, the model is asked one short question
    # to choose. Set this to False to never ask.
    askModel = True

    def pick(this, text):
        """Choose in your own code. Return an agent, or None to let the router decide."""
        return None


# ---------------------------------------------------------------------------
# How to use it, exactly like an agent:
#
#   from app.Ai.Routers.{name} import {name}
#
#   answer = {name}().using(user=request.user()).conversation(conversationId).prompt(message)
#   answer.text
#   answer.agent      # the name of the agent that answered
#
# The full guide: https://venom.twelveai.app/docs/0.x/ai
# ---------------------------------------------------------------------------
'''

WORKFLOW_STUB = '''from venom_ai import Workflow, step


# ---------------------------------------------------------------------------
# Steps: the work, one piece at a time.
#
# A step is a normal function with @step above it. It receives what the step
# before it returned, and what it returns goes to the next one. Return plain
# data (text, numbers, lists, dicts) so a run can be saved and resumed.
# ---------------------------------------------------------------------------

@step
def prepare(data):
    """The first step receives what the workflow was started with."""
    return {{'request': data}}


@step(retries=2)
def process(data, flow):
    """A step that names a second input, flow, is given the run around it:
    flow.state (values shared by every step), flow.context (what using() was
    given), flow.result('prepare') (what an earlier step returned).

    retries=2 tries the step two more times when it raises."""
    flow.state['processed'] = True
    return {{**data, 'done': True}}


@step
def approve(data, flow):
    """A step that waits for a person. The first time it runs it suspends, and
    the run is saved. When the run is resumed, the step runs again with what
    the person answered in flow.resumeData."""
    if not flow.resumed:
        flow.suspend({{'question': 'Is this right?', 'details': data}})
    return {{**data, 'approved': bool(flow.resumeData)}}


# ---------------------------------------------------------------------------
# The workflow: the steps, in the order your code decides.
# ---------------------------------------------------------------------------

class {name}(Workflow):
    # One sentence on what it does. Agents and networks read it.
    description = ''

    def define(this):
        this.then(prepare).then(process).then(approve)

        # More ways to arrange steps:
        #   this.parallel([stepA, stepB])              side by side; next gets a dict by step name
        #   this.branch([(isLarge, stepA)], otherwise=stepB)   the first case that is true
        #   this.foreach(stepA, concurrency=4)         once per item of a list
        #   this.dountil(stepA, lambda data: data['ready'])    again until the condition is true
        #   this.map(lambda data: data['items'])       reshape the data between two steps
        # An agent, a tool or another workflow can be a step too: this.then(SupportAgent)


# ---------------------------------------------------------------------------
# How to use it, from a controller or anywhere else:
#
#   from app.Ai.Workflows.{name} import {name}
#
#   run = {name}().using(user=request.user()).start({{'order': '1042'}})
#   run.status            # 'success', 'failed' or 'suspended'
#   run.output            # what the last step returned
#   run.steps             # what every step did, by name
#
#   When a step suspended, keep run.id. In a later request:
#       run.suspendPayload                     # what to show the person
#       run = {name}().resume(runId, True)     # carry on with their answer
#
#   Show progress as it happens (in a controller):
#       from venom_ai.venom import streamResponse
#       return streamResponse({name}().stream({{'order': '1042'}}))
#
# The full guide: https://venom.twelveai.app/docs/0.x/ai-workflows
# ---------------------------------------------------------------------------
'''

EVAL_STUB = '''from venom_ai import Case

# The agent (or router) these cases are for, for example:
#   from app.Ai.Agents.SupportAgent import SupportAgent
#   agent = SupportAgent
agent = None

# Each case is one message and what must be true of the answer.
# The tools never really run: `tools` says what each one returns in this case.
cases = [
    Case(
        'Where is order 1042?',
        tools={{'lookUpOrder': {{'status': 'shipped', 'total': 45000}}}},
        mustCall=['lookUpOrder'],
        mustInclude=['shipped'],
        # Every number in the answer must be one of these: no invented figures
        onlyTheseNumbers=['1042', '45000'],
    ),
    Case(
        'Refund order 1042, it arrived broken',
        # The refund must wait for the user to confirm, not run by itself
        mustConfirm=['refundOrder'],
    ),
]

# Run them with: venom ai:eval
# This calls the real model, so it needs your key and costs a little.
'''


def _write(command: Command, path: Path, content: str, force: bool) -> bool:
    if path.exists() and not force:
        command.error(f"{path} already exists. Use --force to overwrite it.")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    package = path.parent
    while package != Path.cwd() and package.name not in ("", "app", "database"):
        (package / "__init__.py").touch(exist_ok=True)
        package = package.parent
    path.write_text(content, encoding="utf-8")
    command.info(f"Created {path.as_posix()}")
    return True


class AiInstallCommand(Command):
    signature = "ai:install {--force : Overwrite the files if they exist}"
    description = "Publish config/ai.py and the migration for stored conversations"

    def handle(this) -> int:
        force = bool(this.option("force"))
        _write(this, Path("config/ai.py"), CONFIG_STUB, force)
        migrations = Path("database/migrations")
        existing = list(migrations.glob("*_create_ai_conversations_table.py")) if migrations.is_dir() else []
        if existing and not force:
            this.comment(f"{existing[0].as_posix()} is already there.")
        else:
            target = existing[0] if existing else migrations / f"{time.strftime('%Y_%m_%d_%H%M%S')}_create_ai_conversations_table.py"
            _write(this, target, MIGRATION_STUB, True)
        this.comment("Add ANTHROPIC_API_KEY or OPENAI_API_KEY to .env, then make an agent: venom make:agent Support")
        return 0


class MakeAgentCommand(Command):
    signature = ("make:agent {name : The name of the agent} "
                 "{--provider= : claude or openai. Asked when left out} "
                 "{--force : Overwrite if it exists}")
    description = "Create a new AI agent, written for Claude or for OpenAI"

    def handle(this) -> int:
        name = str(this.argument("name")).replace("/", ".").rsplit(".", 1)[-1]
        name = name[:1].upper() + name[1:]
        if not name.endswith("Agent"):
            name += "Agent"
        chosen = this.chosenProvider()
        if chosen is None:
            return 1
        details = AGENT_PROVIDERS[chosen]
        content = AGENT_STUB.format(name=name, **{key: details[key] for key in ("title", "provider", "envKey", "model", "tuning", "other")})
        written = _write(this, Path("app/Ai/Agents") / f"{name}.py", content, bool(this.option("force")))
        if not written:
            return 1
        this.comment(f"{name} runs on {details['title']}. To finish:")
        this.comment(f"  1. {details['install']}")
        this.comment(f"  2. Add {details['envKey']}=your-key to .env")
        if not Path("config/ai.py").exists():
            this.comment("  3. venom ai:install")
        this.comment(f"Then: from app.Ai.Agents.{name} import {name}; {name}().prompt('Hello').text")
        return 0

    def chosenProvider(this) -> str | None:
        """'claude' or 'openai': from --provider when given, else by asking."""
        given = str(this.option("provider") or "").strip().lower()
        if given:
            named = {"claude": "claude", "anthropic": "claude", "openai": "openai", "gpt": "openai"}.get(given)
            if named is None:
                this.error(f"Unknown provider '{given}'. Use --provider=claude or --provider=openai.")
            return named
        labels = [details["label"] for details in AGENT_PROVIDERS.values()]
        answer = this.choice("Which AI should this agent run on?", labels, 0)
        return next((key for key, details in AGENT_PROVIDERS.items() if details["label"] == answer), "claude")


class MakeToolCommand(Command):
    signature = "make:tool {name : The name of the tool} {--force : Overwrite if it exists}"
    description = "Create a new tool an AI agent can call"

    def handle(this) -> int:
        name = str(this.argument("name")).replace("/", ".").rsplit(".", 1)[-1]
        function = name[:1].lower() + name[1:]
        fileName = name[:1].upper() + name[1:]
        written = _write(this, Path("app/Ai/Tools") / f"{fileName}.py", TOOL_STUB.format(function=function), bool(this.option("force")))
        if written:
            this.comment(f"List it on an agent: tools = [{function}]")
        return 0 if written else 1

class MakeRouterCommand(Command):
    signature = "make:router {name : The name of the router} {--force : Overwrite if it exists}"
    description = "Create a router that sends each message to one of several agents"

    def handle(this) -> int:
        name = str(this.argument("name")).replace("/", ".").rsplit(".", 1)[-1]
        name = name[:1].upper() + name[1:]
        written = _write(this, Path("app/Ai/Routers") / f"{name}.py", ROUTER_STUB.format(name=name), bool(this.option("force")))
        if written:
            this.comment("List your agents in `agents`, and give each one a description and keywords.")
        return 0 if written else 1


class MakeWorkflowCommand(Command):
    signature = "make:workflow {name : The name of the workflow} {--force : Overwrite if it exists}"
    description = "Create a workflow: steps that run in an order your code decides"

    def handle(this) -> int:
        name = str(this.argument("name")).replace("/", ".").rsplit(".", 1)[-1]
        name = name[:1].upper() + name[1:]
        if not name.endswith("Workflow"):
            name += "Workflow"
        written = _write(this, Path("app/Ai/Workflows") / f"{name}.py", WORKFLOW_STUB.format(name=name), bool(this.option("force")))
        if written:
            this.comment(f"Then: from app.Ai.Workflows.{name} import {name}; {name}().start({{'order': '1042'}}).status")
        return 0 if written else 1


class MakeEvalCommand(Command):
    signature = "make:eval {name : The name of the eval file} {--force : Overwrite if it exists}"
    description = "Create a file of cases that check how an agent behaves"

    def handle(this) -> int:
        name = str(this.argument("name")).replace("/", ".").rsplit(".", 1)[-1]
        name = name[:1].upper() + name[1:]
        written = _write(this, Path("app/Ai/Evals") / f"{name}.py", EVAL_STUB.format(name=name), bool(this.option("force")))
        if written:
            this.comment("Set `agent`, write your cases, then run: venom ai:eval")
        return 0 if written else 1


class AiEvalCommand(Command):
    signature = "ai:eval {name? : Run only this eval file} {--path=app/Ai/Evals : Where the eval files are}"
    description = "Run the eval cases against your agents and report what failed"

    def handle(this) -> int:
        import importlib.util
        import sys

        from venom_ai.evals import runCases

        folder = Path(str(this.option("path") or "app/Ai/Evals"))
        only = str(this.argument("name") or "").removesuffix(".py").lower()
        files = sorted(file for file in folder.glob("*.py") if file.name != "__init__.py"
                       and (not only or file.stem.lower() == only)) if folder.is_dir() else []
        if not files:
            this.error(f"No eval files in {folder.as_posix()}. Make one: venom make:eval Support")
            return 1
        if str(Path.cwd()) not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        total = failed = 0
        for file in files:
            spec = importlib.util.spec_from_file_location(f"venom_ai_eval_{file.stem}", file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            agent, cases = getattr(module, "agent", None), getattr(module, "cases", [])
            if agent is None:
                this.error(f"{file.name} does not say which agent it is for. Set `agent = YourAgent`.")
                failed += 1
                continue
            this.info(file.stem)
            for result in runCases(agent, cases).results:
                total += 1
                if result.passed:
                    this.comment(f"  passed  {result.case.title()}")
                    continue
                failed += 1
                this.error(f"  FAILED  {result.case.title()}")
                for failure in result.failures:
                    this.comment(f"          {failure}")
        this.info(f"{total - failed} of {total} cases passed") if not failed else this.error(f"{failed} of {total} cases failed")
        return 1 if failed else 0


class AiMcpCommand(Command):
    signature = ("ai:mcp {server=app.Ai.mcp : The module that makes the server, or module:name} "
                 "{--list : Show the tools the server offers instead of serving}")
    description = "Serve your tools and agents over MCP on standard input and output"

    def handle(this) -> int:
        import importlib
        import sys

        from venom_ai.mcp.server import McpServer

        target = str(this.argument("server") or "app.Ai.mcp")
        moduleName, _, attribute = target.partition(":")
        if str(Path.cwd()) not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        try:
            module = importlib.import_module(moduleName)
        except ModuleNotFoundError:
            this.error(f"No module named {moduleName}. Make app/Ai/mcp.py with server = McpServer('my-app', tools=[...]).")
            return 1
        server = getattr(module, attribute or "server", None)
        if not isinstance(server, McpServer):
            this.error(f"{moduleName} has no McpServer named '{attribute or 'server'}'. Add: server = McpServer('my-app', tools=[...])")
            return 1
        if this.option("list"):
            for name, offered in server.tools().items():
                this.line(f"{name}  {offered.toolDescription()}")
            return 0
        # Standard output now carries MCP messages and nothing else
        server.serveStdio()
        return 0
