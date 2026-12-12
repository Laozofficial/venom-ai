"""The console commands: ai:install, make:agent and make:tool."""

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

    # How many times one run may call the model before the agent gives up.
    'max_steps': 10,

    # How many times a failed call is tried again before the next provider is used.
    'retries': 2,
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


@tool(needsApproval=True)
def refundOrder(orderNumber, reason):
    """Refund an order to the customer.

    orderNumber (text): The order number to refund.
    reason (text): Why the customer wants a refund.
    """
    # needsApproval=True means this only runs when approve() below says yes.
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
        """Asked before any tool marked needsApproval=True runs.
        Return True to allow it, or a sentence saying why not."""
        if call.name == 'refundOrder':
            return 'Refunds have to be approved by a member of staff.'
        return True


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
