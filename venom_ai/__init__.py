"""venom-ai: build AI agents in Python with the same ease as a controller.

    from venom_ai import Agent, Ai, tool

    @tool
    def orderStatus(orderNumber: str) -> str:
        '''Look up where an order is.'''
        return 'Shipped yesterday.'

    class SupportAgent(Agent):
        instructions = 'You help customers with their orders.'
        tools = [orderStatus]

    print(SupportAgent().prompt('Where is order 1042?'))
"""

from venom_ai.agent import Agent, AgentResponse
from venom_ai.evals import Case, Report, runCase, runCases
from venom_ai.exceptions import (
    AiError,
    ConfigurationError,
    MaxStepsExceeded,
    ModelRefused,
    ProviderError,
    RateLimited,
    StrayRequest,
    StructuredOutputError,
    ToolError,
)
from venom_ai.manager import Ai, AiManager
from venom_ai.memory import ConversationStore, DatabaseStore, FileStore, MemoryStore
from venom_ai.messages import Image, Message, PendingAction, ProviderRequest, ProviderResponse, StreamEvent, ToolCall, ToolResult, Usage
from venom_ai.providers.base import Provider
from venom_ai.providers.fake import FakeProvider
from venom_ai.router import Router
from venom_ai.tools import AgentTool, Tool, tool

__version__ = "0.0.4"

__all__ = [
    "Agent", "AgentResponse", "AgentTool", "Ai", "AiError", "AiManager", "Case", "ConfigurationError",
    "ConversationStore", "DatabaseStore", "FakeProvider", "FileStore", "Image", "MaxStepsExceeded",
    "MemoryStore", "Message", "ModelRefused", "PendingAction", "Provider", "ProviderError", "ProviderRequest",
    "ProviderResponse", "RateLimited", "Report", "Router", "runCase", "runCases", "StrayRequest", "StreamEvent",
    "StructuredOutputError", "Tool", "tool", "ToolCall", "ToolError", "ToolResult", "Usage", "__version__",
]

# MCP, tracing, voice and the playground -------------------------------------------------------
from venom_ai.mcp import Mcp, McpClient, McpDisconnected, McpError, McpServer, McpTimeout, McpTool  # noqa: E402
from venom_ai.tracing import Exporter, MemoryExporter, Span, Tracer, Tracing  # noqa: E402
from venom_ai.voice import Audio, FakeVoice, OpenAiVoice, Voice, VoiceProvider  # noqa: E402

__all__ += ["Audio", "Exporter", "FakeVoice", "Mcp", "McpClient", "McpDisconnected", "McpError", "McpServer", "McpTimeout",
            "McpTool", "MemoryExporter", "OpenAiVoice", "Span", "Tracer", "Tracing", "Voice", "VoiceProvider"]
# End of MCP, tracing, voice and the playground ------------------------------------------------
