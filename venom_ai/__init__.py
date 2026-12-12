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

# Workflows, networks and guardrails
from venom_ai.guardrails import (
    BlockWords,
    DetectPromptInjection,
    Finding,
    Guardrail,
    GuardrailBlocked,
    LimitLength,
    Moderate,
    NormalizeUnicode,
    RedactPii,
    applyGuardrails,
    guardrail,
)
from venom_ai.network import Delegation, MemberTool, Network, NetworkResponse
from venom_ai.workflows import (
    AgentStep,
    FileRunStore,
    MemoryRunStore,
    RunStore,
    Step,
    StepContext,
    StepResult,
    StepSuspended,
    ToolStep,
    Workflow,
    WorkflowError,
    WorkflowEvent,
    WorkflowFailed,
    WorkflowRun,
    WorkflowStep,
    WorkflowTool,
    step,
)

# Memory and retrieval ---------------------------------------------------------------------------
from venom_ai.agent_memory import SemanticRecall, TokenLimit, ToolCallFilter, WorkingMemory
from venom_ai.documents import Chunk, Document, estimateTokens
from venom_ai.embeddings import Embedder, FakeEmbedder, OpenAiEmbedder, cosineSimilarity
from venom_ai.retrieval import (
    AgentReranker,
    GraphRetriever,
    LexicalReranker,
    Reranker,
    Retriever,
    VectorQueryTool,
    vectorQueryTool,
)
from venom_ai.vectors import MemoryVectorStore, PgVectorStore, SqliteVectorStore, VectorMatch, VectorStore, matchesFilter

__version__ = "0.0.4"

__all__ = [
    "Agent", "AgentResponse", "AgentTool", "Ai", "AiError", "AiManager", "Case", "ConfigurationError",
    "ConversationStore", "DatabaseStore", "FakeProvider", "FileStore", "Image", "MaxStepsExceeded",
    "MemoryStore", "Message", "ModelRefused", "PendingAction", "Provider", "ProviderError", "ProviderRequest",
    "ProviderResponse", "RateLimited", "Report", "Router", "runCase", "runCases", "StrayRequest", "StreamEvent",
    "StructuredOutputError", "Tool", "tool", "ToolCall", "ToolError", "ToolResult", "Usage", "__version__",
]

# Workflows, networks and guardrails
__all__ += [
    "AgentStep", "applyGuardrails", "BlockWords", "Delegation", "DetectPromptInjection", "FileRunStore",
    "Finding", "Guardrail", "guardrail", "GuardrailBlocked", "LimitLength", "MemberTool", "MemoryRunStore", "Moderate",
    "Network", "NetworkResponse", "NormalizeUnicode", "RedactPii", "RunStore", "Step", "step", "StepContext", "StepResult",
    "StepSuspended", "ToolStep", "Workflow", "WorkflowError", "WorkflowEvent", "WorkflowFailed", "WorkflowRun",
    "WorkflowStep", "WorkflowTool",
]

# Memory and retrieval
__all__ += [
    "AgentReranker", "Chunk", "cosineSimilarity", "Document", "Embedder", "estimateTokens", "FakeEmbedder",
    "GraphRetriever", "LexicalReranker", "matchesFilter", "MemoryVectorStore", "OpenAiEmbedder", "PgVectorStore",
    "Reranker", "Retriever", "SemanticRecall", "SqliteVectorStore", "TokenLimit", "ToolCallFilter", "VectorMatch",
    "VectorQueryTool", "vectorQueryTool", "VectorStore", "WorkingMemory",
]

# MCP, tracing, voice and the playground -------------------------------------------------------
from venom_ai.mcp import Mcp, McpClient, McpDisconnected, McpError, McpServer, McpTimeout, McpTool  # noqa: E402
from venom_ai.tracing import Exporter, MemoryExporter, Span, Tracer, Tracing  # noqa: E402
from venom_ai.voice import Audio, FakeVoice, OpenAiVoice, Voice, VoiceProvider  # noqa: E402

__all__ += ["Audio", "Exporter", "FakeVoice", "Mcp", "McpClient", "McpDisconnected", "McpError", "McpServer", "McpTimeout",
            "McpTool", "MemoryExporter", "OpenAiVoice", "Span", "Tracer", "Tracing", "Voice", "VoiceProvider"]
# End of MCP, tracing, voice and the playground ------------------------------------------------
