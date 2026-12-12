# venom-ai

AI agents for [Venom](https://github.com/Laozofficial/venom), and for any Python project. Write an agent the way you write a controller: a class, a few lines, and the framework does the rest.

```python
from venom_ai import Agent, tool


@tool
def orderStatus(orderNumber):
    """Look up where an order is.

    orderNumber (text): The number printed on the receipt.
    """
    return Order.where('number', orderNumber).firstOrFail().only('status', 'eta')


class SupportAgent(Agent):
    instructions = 'You help customers with their orders. Be brief.'
    tools = [orderStatus]


response = SupportAgent().prompt('Where is order 1042?')
print(response.text)
```

The agent sends the message to the model. When the model asks for `orderStatus`, the agent runs it, sends the result back, and repeats until the model answers in words.

## Install

```bash
pip install "venom-ai[anthropic]"    # Claude
pip install "venom-ai[openai]"       # OpenAI, or any server that speaks the same API
pip install "venom-ai[gemini]"       # Google Gemini
```

In a Venom app:

```bash
venom ai:install          # writes config/ai.py and a migration for stored conversations
venom make:agent Support  # app/Ai/Agents/SupportAgent.py
venom make:tool OrderStatus
```

Put `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in `.env`. You bring your own key; the agent runs in your app, on your server.

## What is in the box

| | |
|---|---|
| **Tools** | A function with a docstring that describes its inputs in plain words. Arguments are checked before it runs. A tool that fails is reported to the model, not raised. |
| **Confirmed actions** | `@tool(writes=True)`: the agent stops and asks the user, and `agent.confirm()` runs exactly what was shown. `approve()` can also refuse or send it to a person. |
| **Context and permissions** | `agent.using(user=user)` reaches every tool that asks for `context`; `permission='refund-orders'` is checked in code. |
| **Grounded answers** | `grounded = True`: the agent states only what a tool returned, and a number from nowhere is sent back. |
| **Routers** | `Router` sends each message to one of several agents; an agent can also ask another agent. |
| **Images** | `agent.prompt(text, images=[...])` on Claude and OpenAI. |
| **Evals** | `venom ai:eval` checks the real model calls the right tools and invents nothing. |
| **Structured answers** | `schema = Review` (a dataclass) and read `response.data`. An answer that does not fit is sent back for correction. |
| **Streaming** | `agent.stream(text)` yields text as it is written. `streamResponse(...)` sends it to the browser. |
| **Conversations** | `agent.conversation(id)` remembers earlier messages, in files or a database table. |
| **Memory** | `workingMemory` is a note the agent keeps about each user; `semanticRecall` brings back older messages about the same thing; `maxHistoryTokens` keeps the history inside a budget. |
| **Documents and search** | `Document.fromMarkdown(text).chunk()`, `Ai.embed(text)`, vector stores in memory, SQLite or pgvector, and `Retriever(...).asTool()` so an agent answers from your own documents. |
| **Providers** | Claude, OpenAI, Gemini, and Groq, Mistral, OpenRouter, Ollama or any server that speaks OpenAI's API. `model = 'groq/llama-3.3-70b-versatile'` picks both at once. |
| **MCP** | `McpClient.stdio(...)` or `McpClient.http(...)` in an agent's `tools` gives it every tool of that MCP server. `McpServer` offers your tools and agents to other programs; `venom ai:mcp` serves them. |
| **Tracing** | Spans for every run, model call (model, tokens, time) and tool call, to the log, a JSON lines file or OpenTelemetry. Off and free until you add an exporter. |
| **Voice** | `Voice.speak(text)`, `Voice.listen(recording)` and `agent.answerAloud(recording)`. |
| **Playground** | `/ai/playground` while `APP_DEBUG` is on: chat with your agents and read their traces. Never registered in production. |
| **Staying up** | Rate limits and dropped connections are retried; `fallback = ['openai']` moves to another provider. |
| **The queue** | `agent.queue(text)` runs the agent in the background. |
| **Tests** | `Ai.fake([...])` answers from a script. No test ever calls a real model. |

## A structured answer

```python
from dataclasses import dataclass
from typing import Literal
from venom_ai import Ai


@dataclass
class Review:
    sentiment: Literal['positive', 'negative']
    score: int


review = Ai.structured('The delivery was quick and the box was intact.', Review)
review.sentiment   # 'positive'
```

## Streaming to the browser

```python
from venom_ai.venom import streamResponse

class ChatController(Controller):
    def send(this, request):
        agent = SupportAgent().conversation(request.input('conversation'))
        return streamResponse(agent.stream(request.input('message')))
```

## Testing

```python
from venom_ai import Ai, ToolCall

def test_it_looks_the_order_up():
    fake = Ai.fake([ToolCall('1', 'orderStatus', {'orderNumber': '1042'}), 'It has shipped.'])

    assert SupportAgent().prompt('Where is order 1042?').text == 'It has shipped.'
    fake.assertToolResult('orderStatus', containing='shipped')
```

## Documentation

The full guide is at [venom.twelveai.app/docs](https://venom.twelveai.app/docs).

## License

MIT.
