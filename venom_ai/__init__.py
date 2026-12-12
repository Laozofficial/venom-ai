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
    estimateTokens,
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
    "AgentStep", "applyGuardrails", "BlockWords", "Delegation", "DetectPromptInjection", "estimateTokens", "FileRunStore",
    "Finding", "Guardrail", "guardrail", "GuardrailBlocked", "LimitLength", "MemberTool", "MemoryRunStore", "Moderate",
    "Network", "NetworkResponse", "NormalizeUnicode", "RedactPii", "RunStore", "Step", "step", "StepContext", "StepResult",
    "StepSuspended", "ToolStep", "Workflow", "WorkflowError", "WorkflowEvent", "WorkflowFailed", "WorkflowRun",
    "WorkflowStep", "WorkflowTool",
]
