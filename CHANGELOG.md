# Changelog

## [Unreleased]

## [0.0.1]

The first release.

- `Agent`: instructions, tools and a model, run in a loop until the model has its answer, with a step limit.
- Tools from plain functions (`@tool`) or classes (`Tool`): the name, docstring and type hints become what the model sees. Arguments are checked before the tool runs, a failing tool is reported to the model instead of ending the run, and several calls in one turn run side by side.
- `needsApproval` on a tool and `approve()` on an agent, for actions that should not happen on the model's word alone.
- Structured answers: give an agent a dataclass, a TypedDict or a JSON Schema and read `response.data`. An answer that does not fit is sent back once for correction.
- Streaming: `agent.stream()` yields text as it is written, tools starting and finishing, and the final answer. `streamResponse()` turns that into a server-sent events response in a Venom app.
- Conversations: `agent.conversation(id)` loads and saves the messages, in memory, in files or in a database table.
- Providers: Claude (`venom-ai[anthropic]`) and OpenAI (`venom-ai[openai]`, and any server that speaks the same API), chosen in `config/ai.py`. `Ai.extend()` adds another.
- Failures that may pass (rate limits, overload, dropped connections) are retried with a growing wait, then the agent's `fallback` providers are tried.
- `Ai.fake()` answers from a script in tests, with assertions, and `Ai.preventStrayRequests()` stops a test reaching a real model.
- In a Venom app: `venom ai:install`, `venom make:agent`, `venom make:tool`, and `agent.queue()` to run on the queue.
