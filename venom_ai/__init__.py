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
from venom_ai.messages import Message, ProviderRequest, ProviderResponse, StreamEvent, ToolCall, ToolResult, Usage
from venom_ai.providers.base import Provider
from venom_ai.providers.fake import FakeProvider
from venom_ai.tools import Tool, tool

__version__ = "0.0.2"

__all__ = [
    "Agent", "AgentResponse", "Ai", "AiError", "AiManager", "ConfigurationError", "ConversationStore",
    "DatabaseStore", "FakeProvider", "FileStore", "MaxStepsExceeded", "MemoryStore", "Message", "ModelRefused",
    "Provider", "ProviderError", "ProviderRequest", "ProviderResponse", "RateLimited", "StrayRequest",
    "StreamEvent", "StructuredOutputError", "Tool", "ToolCall", "ToolError", "ToolResult", "Usage",
    "__version__", "tool",
]
