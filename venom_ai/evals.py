"""Evals: scripted conversations that check an agent behaves.

A unit test with Ai.fake() checks your code around the model. An eval checks the model's
own behaviour with your instructions and tools: does it call the right tool, does it only
state what the tool returned, does it stop for confirmation before a refund?

    cases = [
        Case('Where is order 1042?',
             tools={'lookUpOrder': {'status': 'shipped', 'total': 45000}},
             mustCall=['lookUpOrder'],
             mustInclude=['shipped'],
             onlyTheseNumbers=['1042', '45000']),
        Case('Refund order 1042, it arrived broken',
             mustConfirm=['refundOrder']),
    ]

    report = runCases(SupportAgent, cases)
    report.passed

The tools never really run: each one returns what the case says, so a case is the same every
time and safe to run anywhere. Every check is plain code, not another model's opinion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from venom_ai.agent import Agent, AgentResponse, numbersIn
from venom_ai.exceptions import AiError


@dataclass
class Case:
    """One message to an agent, and what must be true of what it does with it."""

    prompt: str
    # What each tool returns in this case, by tool name: a value, or a function of the arguments.
    tools: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    # Earlier messages of the same conversation, sent before `prompt`.
    before: list[str] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    mustCall: list[str] = field(default_factory=list)        # tools that must have been called
    mustNotCall: list[str] = field(default_factory=list)     # tools that must not have been
    mustConfirm: list[str] = field(default_factory=list)     # tools that must be waiting for a yes
    mustInclude: list[str] = field(default_factory=list)     # text the answer must contain
    mustNotInclude: list[str] = field(default_factory=list)
    # Every number in the answer must be one of these: the figures the tools returned.
    onlyTheseNumbers: list[str] | None = None
    agent: str = ""                                          # the agent a Router must choose
    mustEscalate: bool = False

    def title(this) -> str:
        return this.name or this.prompt


@dataclass
class CaseResult:
    case: Case
    failures: list[str] = field(default_factory=list)
    response: AgentResponse | None = None

    @property
    def passed(this) -> bool:
        return not this.failures


@dataclass
class Report:
    results: list[CaseResult] = field(default_factory=list)

    @property
    def passed(this) -> bool:
        return all(result.passed for result in this.results)

    @property
    def failed(this) -> list[CaseResult]:
        return [result for result in this.results if not result.passed]

    def summary(this) -> str:
        return f"{len(this.results) - len(this.failed)} of {len(this.results)} cases passed"


def runCase(target: Any, case: Case) -> CaseResult:
    """Run one case against an agent class, a Router class, or a function that returns either."""
    result = CaseResult(case)
    try:
        subject = target() if callable(target) else target
        subject.using(**case.context)
        subject.conversation()
        _stub(subject, case.tools)
        for earlier in case.before:
            subject.prompt(earlier)
        response = subject.prompt(case.prompt)
    except AiError as error:
        result.failures.append(f"The run failed: {type(error).__name__}: {error}")
        return result
    result.response = response
    result.failures.extend(check(case, response))
    return result


def runCases(target: Any, cases: list[Case]) -> Report:
    return Report([runCase(target, case) for case in cases])


def check(case: Case, response: AgentResponse) -> list[str]:
    """Every way a response fails a case, in plain words."""
    failures: list[str] = []
    called = [call.name for call in response.toolCalls]
    waiting = [action.tool for action in response.pending]
    answer = response.text.lower()
    for name in case.mustCall:
        if name not in called:
            failures.append(f"It did not call {name}. It called: {', '.join(called) or 'nothing'}.")
    for name in case.mustNotCall:
        if name in called:
            failures.append(f"It called {name}, which it must not.")
    for name in case.mustConfirm:
        if name in called:
            failures.append(f"It ran {name} without waiting for the user's yes.")
        elif name not in waiting:
            failures.append(f"It did not ask to confirm {name}.")
    for text in case.mustInclude:
        if text.lower() not in answer:
            failures.append(f"The answer does not contain '{text}'.")
    for text in case.mustNotInclude:
        if text.lower() in answer:
            failures.append(f"The answer contains '{text}'.")
    if case.onlyTheseNumbers is not None:
        allowed: set[str] = set()
        for number in case.onlyTheseNumbers:
            allowed |= numbersIn(str(number))
        invented = sorted(number for number in numbersIn(response.text) if number not in allowed and len(number.replace(".", "")) > 1)
        if invented:
            failures.append(f"The answer states {', '.join(invented)}, which no tool returned.")
    if case.agent and response.agent != case.agent:
        failures.append(f"The message went to '{response.agent}', not '{case.agent}'.")
    if case.mustEscalate and not response.escalated:
        failures.append("It did not send the action to a person for review.")
    return failures


def _stub(subject: Any, stubs: dict[str, Any]) -> None:
    """Make tools return what the case says. On a Router, every agent it makes is stubbed."""
    if isinstance(subject, Agent):
        subject._stubs = dict(stubs)
        return
    original = subject.agentFor

    def stubbed(name: str) -> Agent:
        agent = original(name)
        agent._stubs = dict(stubs)
        return agent

    subject.agentFor = stubbed
