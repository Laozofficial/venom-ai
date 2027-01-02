# Changelog

## [Unreleased]

## [0.0.9] - 2027-01-02

- Claude: a conversation goes on after a tool was used. The newest Claude models refuse their own earlier reasoning when anything sent before it has changed, and an agent changes it often: `grounded = True` marks earlier tool results, `maxHistory` trims old messages, working memory is part of the instructions. The next message then failed with "Invalid signature in thinking block". Claude is now told to leave such reasoning out, and a model that refuses anyway is asked again without it. `drop_outdated_reasoning: False` in the provider's config turns the setting off, for a gateway that does not accept Anthropic's beta features.
- OpenAI: an account without credits is reported as that, and no longer as a rate limit. It is not tried again, because waiting does not help.

## [0.0.8] - 2027-01-01

- Messages sent to one conversation at the same moment are all kept. An agent used to write back the conversation it had loaded, so the later save dropped what the other request had added. It now adds its own messages to what is stored by then. An action that waits for the user's yes keeps waiting when another message is answered in between.
- An action confirmed twice at the same moment, by a double click for example, runs once. Both requests could run it before. The second `confirm()` raises the `ValueError` it always raised when nothing is waiting.
- What a confirmed action did is stored as soon as it has run. When the model fails after that, a second `confirm()` no longer runs the action again: it raises the same `ValueError`, and the next message carries the conversation on.
- Working memory with a schema keeps the fields that two conversations learn at the same moment.
- New: `ConversationStore.update(conversationId, change, agent)` changes a stored conversation in one step. The three stores of the package have it. A store of your own works without it, but should override it to get the same protection.

## [0.0.7] - 2027-01-01

- Two requests that save the same new conversation at the same moment no longer fail. The `database` store raised a duplicate key error for the second one; now the later save is kept, as it already was for a conversation that exists. It also works inside a transaction of your own, on Postgres too.
- The `file` store and the workflow runs kept in files shared one temporary file per conversation or run, so saves at the same moment could fail or mix. Each save has its own now, a failed save leaves none behind, and on Windows a file another request has open is waited for.

## [0.0.6] - 2026-12-22

- `flow.suspend()` is typed `NoReturn` instead of `None`, so a type checker knows the step ends there and narrows what follows. No change at runtime.

## [0.0.5] - 2026-12-12

- **Workflows.** `Workflow` runs steps you arrange with `then`, `parallel`, `branch`, `foreach`, `dowhile` and `dountil`: functions marked `@step`, agents, tools and other workflows. Steps retry, check their input and output, and stream events. A step can suspend with `flow.suspend(...)`; the run is saved and `Workflow.resume(runId, data)` carries on later, in another request. Runs are kept in memory or in files. `venom make:workflow Name`.
- **Networks.** `Network` is a supervisor that hands parts of a task to member agents, workflows and tools until the task is done, within a step limit. `response.delegations` says who did what.
- **Guardrails.** `inputGuardrails` and `outputGuardrails` on an agent or a network, with `RedactPii`, `DetectPromptInjection`, `LimitLength`, `NormalizeUnicode`, `BlockWords` and the model-backed `Moderate`, each able to block, warn or rewrite. `GuardrailBlocked`, or `blockedAnswer` instead.
- **Memory.** `workingMemory` is a note the agent keeps about each user or conversation and updates through a built-in tool; `semanticRecall` brings back older messages about the same thing; `maxHistoryTokens` and `historyProcessors` keep the history within a budget.
- **Documents and search.** `Ai.embed()`, `Document.fromText/fromMarkdown/fromHtml/fromJson(...).chunk(...)`, vector stores in memory, SQLite or pgvector with metadata filters, `Retriever`, `GraphRetriever`, rerankers and `vectorQueryTool()` so an agent answers from your own documents.
- **MCP.** `McpClient.stdio(...)` and `McpClient.http(...)` give an agent every tool of an MCP server; `McpServer` offers your tools and agents to other programs, over stdio (`venom ai:mcp`) or a route.
- **Tracing.** Spans for each run, model call and tool call, sent to the log, a JSON lines file or OpenTelemetry. Nothing is recorded until an exporter is set.
- **Voice.** `Voice.speak()`, `Voice.listen()` and `agent.answerAloud()`, on OpenAI's speech models.
- **More providers.** Gemini, and any server that speaks OpenAI's API: Groq, Mistral, OpenRouter, Ollama, DeepSeek, Together, Fireworks and xAI. `model = 'groq/llama-3.3-70b-versatile'` picks the provider and the model in one name.
- **Playground.** `/ai/playground` while `APP_DEBUG` is on and the app is not in production: chat with your agents and read their traces.
- New extras: `gemini`, `otel` and `pgvector`.

## [0.0.4] - 2026-12-12

- `images=` takes an uploaded file from a Venom request as it is, and one picture or a list of them.
- `agent.streamReject()`, `router.streamConfirm()` and `router.streamReject()`.
- `streamText()` sends an agent's stream as plain text.
- The Claude and OpenAI drivers are tested against the real SDKs with the network replaced by the test: streamed text, streamed tool calls, images. No test calls a real model.

## [0.0.3] - 2026-12-12

- **Tools that change something are confirmed by the user.** Mark a tool `@tool(writes=True)` and the agent stops and asks before it runs. `response.needsConfirmation` and `response.pending` say what is waiting; `agent.confirm()` runs exactly what was shown and `agent.reject()` runs nothing. The action waits in the stored conversation, so the yes can come in a later request. `approve()` may now return `'confirm'`, `True`, `'escalate'` or a refusal.
- **Context.** `agent.using(user=request.user())` hands the request's user to the agent, and any tool with an input named `context` receives it. The model never sees it.
- **Permissions.** `@tool(permission='refund-orders')` is checked before every call, against the context user's `can()` or the agent's `permissions` list.
- **Grounded answers.** `grounded = True` tells the model to state only what a tool returned in this turn, marks older tool results as history, and sends an answer back once when it states a number no tool returned.
- **Routers.** A `Router` sends each message to one of several agents: by your own `pick()`, then keywords, then one short question to the model, then a fallback. Follow-ups stay with the same agent. `venom make:router HelpDesk`.
- **Agents as tools.** List an agent in another agent's `tools` and the first can ask the second a question. The agent that is asked can read but not write.
- **Images.** `agent.prompt(text, images=[...])` sends pictures to Claude or OpenAI: bytes, a path, an address or an upload.
- **Guardrails.** `checkInput()` and `checkOutput()` on an agent, `maxToolCalls`, and `answerAtStepLimit = True` to end in an answer at the step limit instead of an error.
- **Evals.** `Case(...)` and `venom ai:eval` check the real model's behaviour with stubbed tools and plain-code checks: tools called, confirmation asked, text included, and no invented numbers. `venom make:eval Support`.
- **Sandbox mode.** `Ai.sandbox()` makes every `writes=True` tool return its `sample` instead of running.
- `make:agent` writes its sample refund tool with `writes=True` and shows how to confirm it.
- New stream events: `confirmation`, `agent` and `reset`. New `Ai.listen` events: `confirmation_required`, `escalated`, `ungrounded` and `routed`.
- `needsApproval=True` keeps working as before.

## [0.0.2] - 2026-12-12

- `venom make:agent` asks whether the agent runs on Claude or OpenAI (or takes `--provider=claude` / `--provider=openai`) and writes a complete file for that choice: two sample tools, approval, every common setting explained in a comment, and examples of calling it.
- Tools no longer need type hints. An input's type can be said in plain words in the docstring (`orderNumber (text): ...`, `limit (whole number): ...`, `size (one of small, medium or large): ...`) or is taken from its default value. Type hints still work and win when both are there.
- The stubs and the examples no longer use return arrows or type hints.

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
