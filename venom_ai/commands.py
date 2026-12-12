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

AGENT_STUB = '''from venom_ai import Agent


class {name}(Agent):
    instructions = """
    You are a helpful assistant. Describe this agent's job here: what it is for,
    who it is talking to, and how its answers should read.
    """

    # Functions marked with @tool, or Tool classes: what this agent is allowed to do.
    tools = []
'''

TOOL_STUB = '''from venom_ai import tool


@tool
def {function}(query: str) -> str:
    """Say in one sentence what this tool does. The model reads this to decide when to call it.

    query: Describe each argument on its own line, like this one.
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
    signature = "make:agent {name : The name of the agent} {--force : Overwrite if it exists}"
    description = "Create a new AI agent class"

    def handle(this) -> int:
        name = str(this.argument("name")).replace("/", ".").rsplit(".", 1)[-1]
        name = name[:1].upper() + name[1:]
        if not name.endswith("Agent"):
            name += "Agent"
        written = _write(this, Path("app/Ai/Agents") / f"{name}.py", AGENT_STUB.format(name=name), bool(this.option("force")))
        if written:
            this.comment(f"Use it: from app.Ai.Agents.{name} import {name}; {name}().prompt('Hello')")
        return 0 if written else 1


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
