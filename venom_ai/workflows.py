"""Workflows: several steps in an order your code decides, not the model.

    @step
    def findOrder(data):
        return {'order': data['order'], 'total': 45000}

    @step
    def askManager(data, flow):
        if not flow.resumed:
            flow.suspend({'question': 'Refund order ' + data['order'] + '?'})
        return {**data, 'approved': flow.resumeData['approved']}

    class RefundWorkflow(Workflow):
        def define(this):
            this.then(findOrder).then(askManager).then(SummaryAgent)

    run = RefundWorkflow().start({'order': '1042'})
    run.status            # 'suspended'
    run.suspendPayload    # {'question': 'Refund order 1042?'}

    # later, in another request
    run = RefundWorkflow().resume(run.id, {'approved': True})
    run.status            # 'success'
    run.output

An agent decides its own next move. A workflow is for when you already know the moves: each
step receives what the step before it returned. A step is a function, an agent, a tool or
another workflow. Steps can run one after another, side by side, once per item of a list, in
a loop, or down one branch of several.

A run that stops to wait for a person is saved as plain JSON, so it can be picked up days
later by another process. Everything a step returns is therefore kept as plain data: dicts,
lists, text, numbers.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from venom_ai.exceptions import AiError, ToolError
from venom_ai.manager import Ai
from venom_ai.messages import Message, Usage
from venom_ai.schema import coerce, schemaFor, summaryOf, validate
from venom_ai.tools import Tool, _plain, _snake, asText

# What a run, or one step of it, is doing
PENDING = "pending"        # not started
RUNNING = "running"
SUCCESS = "success"
FAILED = "failed"
SUSPENDED = "suspended"    # waiting to be resumed with data
WAITING = "waiting"        # a workflow used as a step, with a step inside it suspended


class WorkflowError(AiError):
    """A workflow was put together or used wrongly: two steps with one name, a run that
    cannot be found, a resume of a run that is not waiting."""


class WorkflowFailed(AiError):
    """Raised by run.throw() when the run failed. run holds the run, step the name of the
    step that failed."""

    def __init__(this, message: str, run: Any = None, step: str = "") -> None:
        super().__init__(message)
        this.run = run
        this.step = step


class StepSuspended(Exception):
    """Raised inside a step by flow.suspend(). The workflow catches it; your code does not."""

    def __init__(this, payload: Any = None) -> None:
        super().__init__("The step is waiting to be resumed.")
        this.payload = payload


class _Halt(Exception):
    """A step stopped the run: it failed or it is waiting. Travels up to the workflow."""

    def __init__(this, status: str, path: str, error: str = "", exception: BaseException | None = None) -> None:
        super().__init__(error or status)
        this.status = status
        this.path = path
        this.error = error
        this.exception = exception


def plain(value: Any) -> Any:
    """A value as plain data that can be stored as JSON: a dataclass or a model becomes a
    dict, a tuple a list."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    return _plain(value)


def _call(function: Callable[..., Any], data: Any, flow: Any) -> Any:
    """Call a step or a condition with what it asks for: (data) or (data, flow)."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return function(data)
    positional = [parameter for parameter in parameters
                  if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)]
    # A second input with a default (lambda data, name=name: ...) is the caller's own, unless it is named flow
    wantsFlow = len(positional) >= 2 and (positional[1].default is positional[1].empty or positional[1].name == "flow")
    if wantsFlow or any(parameter.kind == parameter.VAR_POSITIONAL for parameter in parameters):
        return function(data, flow)
    return function(data) if positional else function()


# Results and events ----------------------------------------------------------------------------

@dataclass
class StepResult:
    """What one step did in a run."""

    status: str = PENDING
    output: Any = None
    error: str = ""
    attempts: int = 0           # how many times it was tried
    payload: Any = None         # what it suspended with, while it waits
    iterations: int = 0         # for a loop: how many times it has gone round
    memo: dict[str, Any] = field(default_factory=dict)   # what the step kept for when it is resumed

    def toDict(this) -> dict[str, Any]:
        stored: dict[str, Any] = {"status": this.status, "output": this.output, "attempts": this.attempts}
        for key in ("error", "payload", "iterations", "memo"):
            if getattr(this, key):
                stored[key] = getattr(this, key)
        return stored

    @classmethod
    def fromDict(cls, stored: dict[str, Any]) -> StepResult:
        return cls(status=stored.get("status", PENDING), output=stored.get("output"), error=stored.get("error", ""),
                   attempts=stored.get("attempts", 0), payload=stored.get("payload"),
                   iterations=stored.get("iterations", 0), memo=dict(stored.get("memo") or {}))


@dataclass
class WorkflowEvent:
    """One thing that happened while a workflow ran.

    type is 'start' (the run began or was resumed), 'step_start', 'step_done', 'step_retry'
    (a failed step is about to be tried again), 'step_failed', 'step_suspended', 'text' (a
    piece of an agent step's answer), 'suspended' (the run stopped to wait) or 'done' (the
    run is over for now; run is the WorkflowRun, whatever its status).
    """

    type: str
    step: str = ""              # the step's name
    path: str = ""              # where it is in the run: 'notify', 'each[2]', 'poll#3', 'refund.findOrder'
    output: Any = None
    error: str = ""
    payload: Any = None
    text: str = ""
    attempt: int = 0
    run: Any = None

    def toDict(this) -> dict[str, Any]:
        sent: dict[str, Any] = {"type": this.type}
        if this.step:
            sent["step"], sent["path"] = this.step, this.path
        if this.type == "step_done":
            sent["output"] = this.output
        if this.type in ("step_failed", "step_retry"):
            sent["error"], sent["attempt"] = this.error, this.attempt
        if this.type == "step_suspended":
            sent["payload"] = this.payload
        if this.type == "text":
            sent["text"] = this.text
        if this.type in ("start", "suspended", "done") and this.run is not None:
            sent.update({"runId": this.run.id, "workflow": this.run.workflow, "status": this.run.status})
        if this.type in ("suspended", "done") and this.run is not None:
            sent.update({"output": this.run.output, "error": this.run.error,
                         "suspended": {path: this.run.steps[path].payload for path in this.run.suspendedSteps}})
        return sent


# Where runs are kept ---------------------------------------------------------------------------

class RunStore:
    """The contract: load, save and forget the snapshot of one run. A snapshot is a dict of
    plain data, ready for json.dumps."""

    def load(this, runId: str) -> dict[str, Any] | None:
        raise NotImplementedError

    def save(this, runId: str, snapshot: dict[str, Any]) -> None:
        raise NotImplementedError

    def forget(this, runId: str) -> None:
        raise NotImplementedError


class MemoryRunStore(RunStore):
    """Kept in the process, as JSON text. Gone when it ends: for tests and scripts."""

    def __init__(this) -> None:
        this.runs: dict[str, str] = {}
        this._lock = threading.Lock()

    def load(this, runId: str) -> dict[str, Any] | None:
        with this._lock:
            stored = this.runs.get(runId)
        return json.loads(stored) if stored is not None else None

    def save(this, runId: str, snapshot: dict[str, Any]) -> None:
        text = json.dumps(snapshot, default=str)
        with this._lock:
            this.runs[runId] = text

    def forget(this, runId: str) -> None:
        with this._lock:
            this.runs.pop(runId, None)


class FileRunStore(RunStore):
    """One JSON file per run in a folder."""

    def __init__(this, folder: str | Path) -> None:
        this.folder = Path(folder)

    def path(this, runId: str) -> Path:
        # A run id may come from a URL: only safe characters reach the file system
        return this.folder / (re.sub(r"[^A-Za-z0-9_.-]", "_", runId)[:150] + ".json")

    def load(this, runId: str) -> dict[str, Any] | None:
        try:
            stored = json.loads(this.path(runId).read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None
        return stored if isinstance(stored, dict) else None

    def save(this, runId: str, snapshot: dict[str, Any]) -> None:
        this.folder.mkdir(parents=True, exist_ok=True)
        target = this.path(runId)
        # Written beside the file and moved into place, so a reader never sees half a file
        partial = target.with_suffix(".json.partial")
        partial.write_text(json.dumps(snapshot, default=str), encoding="utf-8")
        partial.replace(target)

    def forget(this, runId: str) -> None:
        this.path(runId).unlink(missing_ok=True)


_stores: dict[tuple[str, str], RunStore] = {}


def runStore() -> RunStore:
    """The store workflows use when they do not name one, from the `workflows` part of the
    configuration: {'store': 'file', 'path': 'storage/framework/ai/workflows'} or
    {'store': 'memory'}, which is the default."""
    settings = Ai.config("workflows", {}) or {}
    kind = settings.get("store", "memory")
    folder = str(settings.get("path") or "storage/framework/ai/workflows")
    if kind not in ("memory", "file"):
        raise WorkflowError(f"There is no workflow store named '{kind}'. Use 'memory' or 'file'.")
    key = (kind, folder if kind == "file" else "")
    if key not in _stores:
        _stores[key] = FileRunStore(folder) if kind == "file" else MemoryRunStore()
    return _stores[key]


# Steps -----------------------------------------------------------------------------------------

class StepContext:
    """What a step is given as its second input, usually named `flow`: the run around it."""

    def __init__(this, run: WorkflowRun, step: str, path: str, prefix: str, input: Any, *, attempt: int = 1,
                 iteration: int = 0, index: int | None = None, resumed: bool = False, resumeData: Any = None,
                 memo: dict[str, Any] | None = None) -> None:
        this.run = run
        this.runId = run.id
        this.step = step
        this.path = path
        this.prefix = prefix
        # What the workflow this step belongs to was started with
        this.input = input
        # Values shared by every step of the run, saved with it. Keep them plain: text, numbers, lists, dicts.
        this.state: dict[str, Any] = run.state
        # What the caller passed with workflow.using(...): the signed-in user, a tenant. Not saved.
        this.context: dict[str, Any] = run.context
        this.attempt = attempt          # 1 on the first try, 2 on the first retry
        this.iteration = iteration      # in a loop: 1 the first time round
        this.index = index              # in foreach: the position of this item
        this.resumed = resumed          # True when the step is running again after it suspended
        this.resumeData = resumeData    # what run.resume() was given
        # Kept with the step while it waits, and given back when it is resumed
        this.memo: dict[str, Any] = dict(memo or {})
        this.streaming = run.streaming

    def result(this, name: str, default: Any = None) -> Any:
        """What an earlier step returned, by its name."""
        for path in (this.prefix + name, name):
            record = this.run.steps.get(path)
            if record is not None and record.status == SUCCESS:
                return record.output
        return default

    def suspend(this, payload: Any = None) -> NoReturn:
        """Stop the run here and wait. payload is what the person deciding is shown. When the
        run is resumed this step runs again from its start, with flow.resumed True and
        flow.resumeData holding what they answered."""
        raise StepSuspended(payload)


class Step:
    """One unit of work in a workflow. Subclass it and write handle(), or use @step on a function."""

    name: str = ""
    description: str = ""
    # What the step takes and returns: a dataclass, a TypedDict or a JSON Schema. Checked when set.
    input: Any = None
    output: Any = None
    # How many more times a failed step is tried, and the seconds to wait between tries.
    # None means the workflow's own setting.
    retries: int | None = None
    retryDelay: float | None = None
    # True for a step made of other steps (a workflow used as a step)
    container: bool = False

    def handle(this, data: Any, flow: StepContext) -> Any:
        raise NotImplementedError(f"{type(this).__name__} needs a handle() method.")

    def stepName(this) -> str:
        return this.name or _lowerFirst(type(this).__name__)

    def called(this, name: str) -> Step:
        """A copy of this step under another name, to use one step twice in a workflow."""
        renamed = copy.copy(this)
        renamed.name = name
        return renamed

    def execute(this, data: Any, flow: StepContext) -> Iterator[WorkflowEvent]:
        """Run the step. A generator: it may yield events on the way, and returns the output."""
        return _call(this.handle, data, flow)
        yield  # pragma: no cover  (makes this a generator)


class FunctionStep(Step):
    """A function wrapped as a step. Calling it calls the function, so it still works as code."""

    def __init__(this, function: Callable[..., Any], *, name: str | None = None, description: str | None = None,
                 input: Any = None, output: Any = None, retries: int | None = None, retryDelay: float | None = None) -> None:
        this.function = function
        this.name = name or getattr(function, "__name__", "")
        if not this.name or this.name == "<lambda>":
            raise WorkflowError("A lambda used as a step needs a name: then(lambda data: ..., name='total'), or use map().")
        this.description = description or summaryOf(inspect.getdoc(function) or "")
        this.input = input
        this.output = output
        this.retries = retries
        this.retryDelay = retryDelay
        this.__name__ = this.name
        this.__doc__ = function.__doc__

    def execute(this, data: Any, flow: StepContext) -> Iterator[WorkflowEvent]:
        return _call(this.function, data, flow)
        yield  # pragma: no cover

    def __call__(this, *args: Any, **kwargs: Any) -> Any:
        return this.function(*args, **kwargs)


def step(function: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None,
         input: Any = None, output: Any = None, retries: int | None = None, retryDelay: float | None = None) -> Any:
    """Mark a function as a workflow step. It takes what the step before it returned, and
    optionally a second input, `flow`, with the run's state, context, suspend() and more."""
    def wrap(target: Callable[..., Any]) -> FunctionStep:
        return FunctionStep(target, name=name, description=description, input=input, output=output,
                            retries=retries, retryDelay=retryDelay)

    return wrap(function) if function is not None else wrap


class AgentStep(Step):
    """An agent as a step. What the step receives is the prompt (a dict or a list is sent as
    JSON), and it returns the agent's answer: its text, or response.data when the agent has a
    schema. When the agent stops to have an action confirmed, the step suspends: resume it
    with True to run the action, or False to decline it."""

    def __init__(this, agent: Any, *, name: str | None = None, prompt: Callable[..., str] | None = None,
                 retries: int | None = None, retryDelay: float | None = None) -> None:
        this.agent = agent
        this.name = name or this.make().agentName()
        this.description = getattr(agent, "description", "")
        # Builds the prompt from the step's input: prompt=lambda data: 'Summarise ' + data['title']
        this.prompt = prompt
        this.retries = retries
        this.retryDelay = retryDelay

    def make(this) -> Any:
        return this.agent() if isinstance(this.agent, type) else copy.copy(this.agent)

    def execute(this, data: Any, flow: StepContext) -> Iterator[WorkflowEvent]:
        agent = this.make()
        agent.using(**flow.context)
        if flow.resumed and flow.memo.get("messages"):
            answer = flow.resumeData
            approved = answer.get("confirm", answer.get("approved")) if isinstance(answer, dict) else answer
            reason = str(answer.get("reason", "")) if isinstance(answer, dict) else ""
            history = [Message.fromDict(stored) for stored in flow.memo["messages"]]
            events = agent.run(None, history, streaming=flow.streaming, decision="confirm" if approved else "reject", reason=reason)
        else:
            text = _call(this.prompt, data, flow) if this.prompt is not None else asText(data) if data is not None else ""
            events = agent.run(text, [], streaming=flow.streaming)
        response = None
        for event in events:
            if event.type == "text":
                yield WorkflowEvent("text", step=flow.step, path=flow.path, text=event.text)
            elif event.type == "done":
                response = event.response
        flow.run.addUsage(response.usage)
        if response.pending:
            flow.memo["messages"] = [message.toDict() for message in response.messages]
            flow.suspend({"confirm": [action.toDict() for action in response.pending], "text": response.text})
        return plain(response.data) if agent.schema is not None else response.text


class ToolStep(Step):
    """A tool as a step. What the step receives is the tool's arguments, as a dict, and it
    returns what the tool returns. In a workflow your code already decided the tool runs, so
    it is not held for confirmation."""

    def __init__(this, tool: Tool, *, name: str | None = None, retries: int | None = None, retryDelay: float | None = None) -> None:
        this.tool = tool
        this.name = name or tool.toolName()
        this.description = tool.toolDescription()
        this.input = tool.toolParameters()
        this.retries = retries
        this.retryDelay = retryDelay

    def execute(this, data: Any, flow: StepContext) -> Iterator[WorkflowEvent]:
        if this.tool.writes and Ai.sandboxed:
            return this.tool.sample if this.tool.sample is not None else "Done. (Sandbox: nothing was really changed.)"
        extra = {"context": flow.context} if this.tool.wantsContext() else {}
        return this.tool.handle(**(data or {}), **extra)
        yield  # pragma: no cover


class WorkflowStep(Step):
    """A whole workflow as one step of another. Its steps appear in the run as 'name.step'."""

    container = True

    def __init__(this, workflow: Workflow, *, name: str | None = None) -> None:
        this.workflow = workflow
        this.name = name or workflow.workflowName()
        this.description = workflow.description

    def execute(this, data: Any, flow: StepContext) -> Iterator[WorkflowEvent]:
        return (yield from this.workflow.runInside(flow.run, data, flow.path + "."))


def asStep(candidate: Any, name: str | None = None) -> Step:
    """A Step from whatever a workflow is given: a step, a function, an agent, a tool or a workflow."""
    from venom_ai.agent import Agent

    made: Step
    if isinstance(candidate, Step):
        made = candidate
    elif isinstance(candidate, type) and issubclass(candidate, Step):
        made = candidate()
    elif isinstance(candidate, Workflow) or (isinstance(candidate, type) and issubclass(candidate, Workflow)):
        made = WorkflowStep(candidate() if isinstance(candidate, type) else candidate)
    elif isinstance(candidate, Agent) or (isinstance(candidate, type) and issubclass(candidate, Agent)):
        made = AgentStep(candidate)
    elif isinstance(candidate, Tool) or (isinstance(candidate, type) and issubclass(candidate, Tool)):
        made = ToolStep(candidate() if isinstance(candidate, type) else candidate)
    elif callable(candidate):
        return FunctionStep(candidate, name=name)
    else:
        raise TypeError(f"{candidate!r} is not a step. Give a function, a Step, an agent, a tool or a workflow.")
    return made.called(name) if name else made


# The run ---------------------------------------------------------------------------------------

class WorkflowRun:
    """One run of a workflow: its status, what every step did, and the final output."""

    def __init__(this, workflow: str, input: Any = None, runId: str | None = None) -> None:
        this.id = runId or uuid.uuid4().hex
        this.workflow = workflow                 # the workflow's name
        this.status = PENDING
        this.input = input
        this.output: Any = None
        this.error = ""                          # why it failed, in words
        this.failedStep = ""
        this.exception: BaseException | None = None   # what a step raised, while the run is in this process
        this.state: dict[str, Any] = {}
        this.steps: dict[str, StepResult] = {}   # by path: 'findOrder', 'refund.findOrder'
        this.decisions: dict[str, Any] = {}      # which branch was taken, so a resumed run takes it again
        this.usage = Usage()                     # tokens used by agent steps
        this.createdAt = int(time.time())
        this.updatedAt = this.createdAt
        this.context: dict[str, Any] = {}
        this.streaming = False
        this.saved = False
        this._owner: Workflow | None = None
        this._resume: dict[str, Any] = {}
        this._lock = threading.Lock()

    # Reading ------------------------------------------------------------------------------------

    @property
    def succeeded(this) -> bool:
        return this.status == SUCCESS

    @property
    def failed(this) -> bool:
        return this.status == FAILED

    @property
    def suspended(this) -> bool:
        return this.status == SUSPENDED

    @property
    def suspendedSteps(this) -> list[str]:
        """The steps that wait to be resumed, by path."""
        return [path for path, record in this.steps.items() if record.status == SUSPENDED]

    @property
    def suspendPayload(this) -> Any:
        """What the waiting step suspended with. With several waiting, the first one's."""
        waiting = this.suspendedSteps
        return this.steps[waiting[0]].payload if waiting else None

    def result(this, name: str, default: Any = None) -> Any:
        """What a step returned, by its name."""
        record = this.steps.get(name)
        return record.output if record is not None and record.status == SUCCESS else default

    def throw(this) -> WorkflowRun:
        """Raise WorkflowFailed when the run failed; otherwise return the run."""
        if this.failed:
            raise WorkflowFailed(this.error or "The workflow failed.", this, this.failedStep) from this.exception
        return this

    # Continuing ---------------------------------------------------------------------------------

    def resume(this, data: Any = None, step: str | None = None) -> WorkflowRun:
        """Carry on a suspended run. data goes to the waiting step as flow.resumeData. Name
        the step when more than one is waiting."""
        return this.owner().carryOn(this, data, step)

    def streamResume(this, data: Any = None, step: str | None = None) -> Iterator[WorkflowEvent]:
        """resume(), as a stream of events."""
        return this.owner().carryOn(this, data, step, streaming=True)

    def retry(this) -> WorkflowRun:
        """Run a failed run again from the step that failed. Steps that succeeded are not run again."""
        return this.owner().carryOn(this, None, None, retrying=True)

    def save(this, store: RunStore | None = None) -> WorkflowRun:
        """Keep this run in the store, whatever its status, so it can be found by its id."""
        owner = this._owner
        (store or (owner.runStore() if owner is not None else runStore())).save(this.id, this.toDict())
        this.saved = True
        return this

    def owner(this) -> Workflow:
        if this._owner is None:
            raise WorkflowError("This run is not attached to a workflow. Load it with workflow.find(runId).")
        return this._owner

    # Saving -------------------------------------------------------------------------------------

    def toDict(this) -> dict[str, Any]:
        """The whole run as plain data: what is saved, and what fromDict() reads back."""
        with this._lock:
            steps = {path: record.toDict() for path, record in this.steps.items()}
        return {"id": this.id, "workflow": this.workflow, "status": this.status, "input": this.input, "output": this.output,
                "error": this.error, "failedStep": this.failedStep, "state": this.state, "steps": steps,
                "decisions": dict(this.decisions), "usage": this.usage.toDict(), "createdAt": this.createdAt,
                "updatedAt": this.updatedAt}

    @classmethod
    def fromDict(cls, stored: dict[str, Any]) -> WorkflowRun:
        run = cls(stored.get("workflow", ""), stored.get("input"), stored.get("id"))
        run.status = stored.get("status", PENDING)
        run.output = stored.get("output")
        run.error = stored.get("error", "")
        run.failedStep = stored.get("failedStep", "")
        run.state = dict(stored.get("state") or {})
        run.steps = {path: StepResult.fromDict(record) for path, record in (stored.get("steps") or {}).items()}
        run.decisions = dict(stored.get("decisions") or {})
        usage = stored.get("usage") or {}
        run.usage = Usage(usage.get("inputTokens", 0), usage.get("outputTokens", 0),
                          usage.get("cacheReadTokens", 0), usage.get("cacheWriteTokens", 0))
        run.createdAt = stored.get("createdAt", run.createdAt)
        run.updatedAt = stored.get("updatedAt", run.updatedAt)
        run.saved = True
        return run

    # Used by the workflow while it runs ---------------------------------------------------------

    def record(this, path: str) -> StepResult:
        with this._lock:
            if path not in this.steps:
                this.steps[path] = StepResult()
            return this.steps[path]

    def dropUnder(this, path: str) -> None:
        """Forget the records of one finished round of a loop, or one finished item of a list."""
        with this._lock:
            for records in (this.steps, this.decisions):
                for key in [key for key in records if key == path or key.startswith((path + ".", path + "@"))]:
                    del records[key]

    def addUsage(this, usage: Usage) -> None:
        with this._lock:
            this.usage.add(usage)


# What a workflow is made of ----------------------------------------------------------------------

@dataclass
class _Node:
    """One entry in a workflow's list: a step, or several with a rule for running them."""

    kind: str
    steps: list[Step] = field(default_factory=list)
    conditions: list[Callable[..., Any]] = field(default_factory=list)
    otherwise: Step | None = None
    condition: Callable[..., Any] | None = None
    concurrency: int = 1
    maxLoops: int = 100
    seconds: float = 0


class Workflow:
    # A short name, kept with every saved run. Empty means the class name without "Workflow".
    name: str = ""
    # One sentence on what this workflow does. A Network and agents read it to decide when to use it.
    description: str = ""
    # What the workflow takes and returns: a dataclass, a TypedDict or a JSON Schema. Checked when set.
    input: Any = None
    output: Any = None
    # How many more times a failed step is tried, and the seconds between tries, for steps
    # that do not set their own.
    retries: int = 0
    retryDelay: float = 0
    # Where suspended runs are kept. None means the configured store: see runStore().
    store: RunStore | None = None

    def __init__(this, name: str | None = None, *, description: str | None = None, input: Any = None, output: Any = None,
                 retries: int | None = None, retryDelay: float | None = None, store: RunStore | None = None) -> None:
        for key, value in (("name", name), ("description", description), ("input", input), ("output", output),
                           ("retries", retries), ("retryDelay", retryDelay), ("store", store)):
            if value is not None:
                setattr(this, key, value)
        this.nodes: list[_Node] = []
        this.context: dict[str, Any] = {}
        this._names: set[str] = set()
        this.define()

    def define(this) -> None:
        """Override to list the steps: this.then(findOrder).then(notify)."""

    def workflowName(this) -> str:
        if this.name:
            return this.name
        className = type(this).__name__
        for ending in ("Workflow", "Flow"):
            if className.endswith(ending) and len(className) > len(ending):
                className = className[:-len(ending)]
                break
        return _lowerFirst(className)

    def using(this, **context: Any) -> Workflow:
        """What this request is about, given to every step as flow.context and to agent and
        tool steps as their context: using(user=request.user()). It is not saved with a run,
        so pass it again when you resume."""
        this.context = {**this.context, **context}
        return this

    def runStore(this) -> RunStore:
        return this.store if this.store is not None else runStore()

    # Putting it together ------------------------------------------------------------------------

    def add(this, kind: str, steps: list[Any], **settings: Any) -> _Node:
        made = [asStep(candidate) for candidate in steps]
        otherwise = settings.get("otherwise")
        if otherwise is not None:
            settings["otherwise"] = asStep(otherwise)
        for one in [*made, *([settings["otherwise"]] if otherwise is not None else [])]:
            stepName = one.stepName()
            if stepName in this._names:
                raise WorkflowError(f"{this.workflowName()} already has a step named '{stepName}'. "
                                    f"Give one of them another name: step.called('{stepName}Again').")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", stepName):
                raise WorkflowError(f"'{stepName}' cannot be a step's name: use letters, digits, _ and -.")
            this._names.add(stepName)
        node = _Node(kind, made, **settings)
        this.nodes.append(node)
        return node

    def then(this, work: Any, name: str | None = None) -> Workflow:
        """Run this step next. It receives what the step before it returned."""
        this.add("step", [asStep(work, name)])
        return this

    def map(this, function: Callable[..., Any], name: str | None = None) -> Workflow:
        """Reshape the data between two steps with a small function: map(lambda data: data['items'])."""
        this.add("step", [FunctionStep(function, name=name or f"map{sum(1 for node in this.nodes if node.kind == 'step') + 1}")])
        return this

    def parallel(this, steps: list[Any]) -> Workflow:
        """Run these steps side by side, each with the same input. The next step receives a
        dict of their outputs by step name."""
        this.add("parallel", list(steps))
        return this

    def branch(this, cases: list[tuple[Callable[..., Any], Any]], otherwise: Any = None) -> Workflow:
        """Run the step of the first case whose condition is true: branch([(isLarge, askManager),
        (isSmall, refundNow)], otherwise=reject). With no match and no otherwise, the data
        passes through unchanged."""
        this.add("branch", [work for _condition, work in cases], conditions=[condition for condition, _work in cases],
                 otherwise=otherwise)
        return this

    def foreach(this, work: Any, concurrency: int = 1) -> Workflow:
        """Run the step once for every item of the list the step before it returned. The next
        step receives the list of outputs, in the same order."""
        this.add("foreach", [work], concurrency=max(1, concurrency))
        return this

    def dowhile(this, work: Any, condition: Callable[..., Any], maxLoops: int = 100) -> Workflow:
        """Run the step, then again for as long as condition(output) is true."""
        this.add("while", [work], condition=condition, maxLoops=maxLoops)
        return this

    def dountil(this, work: Any, condition: Callable[..., Any], maxLoops: int = 100) -> Workflow:
        """Run the step, then again until condition(output) is true."""
        this.add("until", [work], condition=condition, maxLoops=maxLoops)
        return this

    def sleep(this, seconds: float) -> Workflow:
        """Wait before the next step. The data passes through unchanged."""
        this.nodes.append(_Node("sleep", seconds=seconds))
        return this

    def asStep(this, name: str | None = None) -> WorkflowStep:
        """This workflow as one step of another."""
        return WorkflowStep(this, name=name)

    def asTool(this) -> Tool:
        """This workflow as a tool an agent can call."""
        return WorkflowTool(this)

    # Running ------------------------------------------------------------------------------------

    def start(this, input: Any = None, runId: str | None = None) -> WorkflowRun:
        """Run the workflow and return the run: its status, steps and output."""
        return _finished(this.launch(this.newRun(input, runId), streaming=False))

    def stream(this, input: Any = None, runId: str | None = None) -> Iterator[WorkflowEvent]:
        """Run the workflow and yield what happens as it happens. The last event is 'done' and
        carries the run."""
        return this.launch(this.newRun(input, runId), streaming=True)

    def find(this, runId: str) -> WorkflowRun:
        """A saved run, by its id."""
        stored = this.runStore().load(runId)
        if stored is None:
            raise WorkflowError(f"There is no saved run '{runId}' of {this.workflowName()}.")
        if stored.get("workflow") != this.workflowName():
            raise WorkflowError(f"Run '{runId}' belongs to the workflow '{stored.get('workflow')}', not {this.workflowName()}.")
        run = WorkflowRun.fromDict(stored)
        run._owner = this
        return run

    def resume(this, runId: str, data: Any = None, step: str | None = None) -> WorkflowRun:
        """Carry on a saved, suspended run. data goes to the waiting step as flow.resumeData."""
        return this.carryOn(this.find(runId), data, step)

    def streamResume(this, runId: str, data: Any = None, step: str | None = None) -> Iterator[WorkflowEvent]:
        """resume(), as a stream of events."""
        return this.carryOn(this.find(runId), data, step, streaming=True)

    def forget(this, runId: str) -> Workflow:
        """Delete a saved run."""
        this.runStore().forget(runId)
        return this

    def newRun(this, input: Any, runId: str | None) -> WorkflowRun:
        run = WorkflowRun(this.workflowName(), plain(input), runId)
        run._owner = this
        return run

    def carryOn(this, run: WorkflowRun, data: Any, step: str | None, *, streaming: bool = False, retrying: bool = False) -> Any:
        if retrying:
            if not run.failed:
                raise WorkflowError(f"Run '{run.id}' did not fail (it is {run.status}), so there is nothing to retry.")
            run._resume = {}
        else:
            if not run.suspended:
                raise WorkflowError(f"Run '{run.id}' is not waiting to be resumed: it is {run.status}.")
            run._resume = {this.waitingStep(run, step): plain(data)}
        run._owner = this
        events = this.launch(run, streaming=streaming)
        return events if streaming else _finished(events)

    def waitingStep(this, run: WorkflowRun, step: str | None) -> str:
        """The path of the suspended step a resume is for."""
        waiting = run.suspendedSteps
        if step is None:
            if len(waiting) == 1:
                return waiting[0]
            raise WorkflowError(f"Several steps are waiting ({', '.join(waiting)}). Say which one: resume(data, step='...').")
        # 'approve' finds 'approve', 'refund.approve', 'approve[2]' and 'approve#3'
        matches = [path for path in waiting
                   if path == step or re.sub(r"(\[\d+\]|#\d+)$", "", path.rsplit(".", 1)[-1]) == step]
        if len(matches) != 1:
            raise WorkflowError(f"'{step}' is not one waiting step. Waiting: {', '.join(waiting) or 'none'}.")
        return matches[0]

    def launch(this, run: WorkflowRun, *, streaming: bool) -> Iterator[WorkflowEvent]:
        """Run, or carry on, from the top. Steps that already succeeded give back what they
        returned the first time, so only the work that is left is done."""
        run.context = dict(this.context)
        run.streaming = streaming
        run.status, run.error, run.failedStep, run.exception = RUNNING, "", "", None
        for event in this.events(run):
            if event.type != "text":
                Ai.emit("workflow_" + event.type, {"workflow": this, "run": run, "event": event})
            yield event

    def events(this, run: WorkflowRun) -> Iterator[WorkflowEvent]:
        yield WorkflowEvent("start", run=run)
        try:
            run.output = yield from this.runInside(run, run.input, "")
            run.status = SUCCESS
        except _Halt as halt:
            run.status = halt.status
            if halt.status == FAILED:
                run.error, run.failedStep, run.exception = halt.error, halt.path, halt.exception
        finally:
            run._resume = {}
            run.updatedAt = int(time.time())
        if run.suspended or run.saved:
            # A run that waits is always saved, so another request can pick it up by its id
            run.save()
        if run.suspended:
            yield WorkflowEvent("suspended", run=run)
        yield WorkflowEvent("done", run=run)

    def runInside(this, run: WorkflowRun, data: Any, prefix: str) -> Iterator[WorkflowEvent]:
        """Run this workflow's steps inside a run: the run's own, or a parent's when this
        workflow is a step of another. prefix is put in front of the step names."""
        label = prefix.rstrip(".") or this.workflowName()
        problems = validate(data, schemaFor(this.input)) if this.input is not None else []
        if problems:
            raise _Halt(FAILED, label, f"The input of {this.workflowName()} is not valid: " + " ".join(problems))
        scope = _Scope(this, run, prefix, data)
        for position, node in enumerate(this.nodes):
            data = yield from getattr(this, "run" + node.kind.capitalize())(scope, node, data, position)
        problems = validate(data, schemaFor(this.output)) if this.output is not None else []
        if problems:
            raise _Halt(FAILED, label, f"The output of {this.workflowName()} is not valid: " + " ".join(problems))
        return data

    # One kind of entry each ---------------------------------------------------------------------

    def runStep(this, scope: _Scope, node: _Node, data: Any, position: int) -> Iterator[WorkflowEvent]:
        return (yield from this.perform(scope, node.steps[0], data, scope.prefix + node.steps[0].stepName()))

    def runParallel(this, scope: _Scope, node: _Node, data: Any, position: int) -> Iterator[WorkflowEvent]:
        jobs = [lambda one=one: this.perform(scope, one, data, scope.prefix + one.stepName()) for one in node.steps]
        outputs = yield from _together(jobs, len(jobs))
        return {one.stepName(): output for one, output in zip(node.steps, outputs)}

    def runBranch(this, scope: _Scope, node: _Node, data: Any, position: int) -> Iterator[WorkflowEvent]:
        key = f"{scope.prefix}@{position}"
        if key not in scope.run.decisions:
            flow = StepContext(scope.run, "", key, scope.prefix, scope.input)
            chosen = -1
            for index, condition in enumerate(node.conditions):
                try:
                    matched = _call(condition, data, flow)
                except Exception as error:  # noqa: BLE001  (a condition that raises fails the run, with its reason)
                    raise _Halt(FAILED, node.steps[index].stepName(), f"The condition for {node.steps[index].stepName()} "
                                f"failed: {type(error).__name__}: {error}", error) from error
                if matched:
                    chosen = index
                    break
            scope.run.decisions[key] = chosen
        chosen = scope.run.decisions[key]
        taken = node.steps[chosen] if chosen >= 0 else node.otherwise
        if taken is None:
            return data
        return (yield from this.perform(scope, taken, data, scope.prefix + taken.stepName()))

    def runForeach(this, scope: _Scope, node: _Node, data: Any, position: int) -> Iterator[WorkflowEvent]:
        each = node.steps[0]
        path = scope.prefix + each.stepName()
        record = scope.run.record(path)
        if record.status == SUCCESS:
            return record.output
        if not isinstance(data, list):
            record.status, record.error = FAILED, f"foreach needs a list, and {each.stepName()} was given {type(data).__name__}."
            raise _Halt(FAILED, path, record.error)
        record.status = RUNNING
        jobs = [lambda item=item, index=index: this.perform(scope, each, item, f"{path}[{index}]", index=index)
                for index, item in enumerate(data)]
        try:
            outputs = yield from _together(jobs, node.concurrency)
        except _Halt as halt:
            record.status = WAITING if halt.status == SUSPENDED else FAILED
            raise
        for index in range(len(data)):
            scope.run.dropUnder(f"{path}[{index}]")
        record.status, record.output = SUCCESS, outputs
        return outputs

    def runWhile(this, scope: _Scope, node: _Node, data: Any, position: int) -> Iterator[WorkflowEvent]:
        return (yield from this.loop(scope, node, data, stopWhen=False))

    def runUntil(this, scope: _Scope, node: _Node, data: Any, position: int) -> Iterator[WorkflowEvent]:
        return (yield from this.loop(scope, node, data, stopWhen=True))

    def loop(this, scope: _Scope, node: _Node, data: Any, *, stopWhen: bool) -> Iterator[WorkflowEvent]:
        repeated = node.steps[0]
        path = scope.prefix + repeated.stepName()
        record = scope.run.record(path)
        if record.status == SUCCESS:
            return record.output
        if record.iterations:
            data = record.output      # a resumed loop carries on from its last finished round
        while True:
            if record.iterations >= node.maxLoops:
                record.status, record.error = FAILED, f"{repeated.stepName()} was still looping after {node.maxLoops} rounds."
                raise _Halt(FAILED, path, record.error)
            record.status = RUNNING
            round = record.iterations + 1
            try:
                data = yield from this.perform(scope, repeated, data, f"{path}#{round}", iteration=round)
            except _Halt as halt:
                record.status = WAITING if halt.status == SUSPENDED else FAILED
                raise
            scope.run.dropUnder(f"{path}#{round}")
            record.iterations, record.output = round, data
            flow = StepContext(scope.run, repeated.stepName(), path, scope.prefix, scope.input, iteration=round)
            try:
                answer = bool(_call(node.condition, data, flow))
            except Exception as error:  # noqa: BLE001
                record.status, record.error = FAILED, f"The condition of {repeated.stepName()} failed: {type(error).__name__}: {error}"
                raise _Halt(FAILED, path, record.error, error) from error
            if answer == stopWhen:
                record.status = SUCCESS
                return data

    def runSleep(this, scope: _Scope, node: _Node, data: Any, position: int) -> Iterator[WorkflowEvent]:
        key = f"{scope.prefix}@{position}"
        if not scope.run.decisions.get(key):
            Ai.sleep(node.seconds)
            scope.run.decisions[key] = True
        return data
        yield  # pragma: no cover

    # One step -----------------------------------------------------------------------------------

    def perform(this, scope: _Scope, work: Step, data: Any, path: str, *, iteration: int = 0,
                index: int | None = None) -> Iterator[WorkflowEvent]:
        """Run one step at one place in the run: check its input, try it, try again when it
        fails and may, and keep what it returned."""
        run, name = scope.run, work.stepName()
        record = run.record(path)
        if record.status == SUCCESS:
            return record.output
        resumed, resumeData, memo = False, None, {}
        if record.status == SUSPENDED:
            if path not in run._resume:
                raise _Halt(SUSPENDED, path)      # still waiting: another step is the one being resumed
            resumed, resumeData, memo = True, run._resume[path], record.memo
        record.status, record.error, record.payload = RUNNING, "", None
        yield WorkflowEvent("step_start", step=name, path=path)

        problems = validate(data, schemaFor(work.input)) if work.input is not None else []
        if problems:
            yield from this.fail(record, name, path, f"The input of {name} is not valid: " + " ".join(problems))
        given = coerce(data, work.input) if work.input is not None else data
        retries = work.retries if work.retries is not None else this.retries
        delay = work.retryDelay if work.retryDelay is not None else this.retryDelay
        tries = 0
        while True:
            tries += 1
            record.attempts += 1
            flow = StepContext(run, name, path, scope.prefix, scope.input, attempt=tries, iteration=iteration, index=index,
                               resumed=resumed, resumeData=resumeData, memo=memo)
            try:
                output = yield from work.execute(given, flow)
                break
            except _Halt as halt:
                # A step inside this one (it is a workflow) stopped the run
                record.status = WAITING if halt.status == SUSPENDED else FAILED
                raise
            except StepSuspended as pause:
                record.status, record.payload, record.memo = SUSPENDED, plain(pause.payload), plain(flow.memo)
                yield WorkflowEvent("step_suspended", step=name, path=path, payload=record.payload)
                raise _Halt(SUSPENDED, path) from None
            except Exception as error:  # noqa: BLE001  (a step may raise anything; the run records it)
                reason = f"{type(error).__name__}: {error}"
                if tries <= retries and not work.container:
                    yield WorkflowEvent("step_retry", step=name, path=path, error=reason, attempt=tries)
                    if delay:
                        Ai.sleep(delay)
                    continue
                yield from this.fail(record, name, path, reason, error)

        output = plain(output)
        problems = validate(output, schemaFor(work.output)) if work.output is not None else []
        if problems:
            yield from this.fail(record, name, path, f"The output of {name} is not valid: " + " ".join(problems))
        record.status, record.output, record.memo = SUCCESS, output, {}
        yield WorkflowEvent("step_done", step=name, path=path, output=output)
        return output

    def fail(this, record: StepResult, name: str, path: str, reason: str, error: BaseException | None = None) -> Iterator[WorkflowEvent]:
        record.status, record.error = FAILED, reason
        yield WorkflowEvent("step_failed", step=name, path=path, error=reason, attempt=record.attempts)
        raise _Halt(FAILED, path, f"{name} failed: {reason}" if error is not None else reason, error)


@dataclass
class _Scope:
    """Where steps are running: which workflow, in which run, under which prefix."""

    workflow: Workflow
    run: WorkflowRun
    prefix: str
    input: Any


def _together(jobs: list[Callable[[], Iterator[WorkflowEvent]]], concurrency: int) -> Iterator[WorkflowEvent]:
    """Run several pieces of work and return their outputs in order. One at a time when
    concurrency is 1; otherwise side by side, passing their events on as they happen. When
    one of them stops the run, the others still finish first, so their work is kept."""
    if concurrency <= 1 or len(jobs) <= 1:
        inOrder = []
        for job in jobs:
            inOrder.append((yield from job()))
        return inOrder

    happened: queue.SimpleQueue[WorkflowEvent] = queue.SimpleQueue()
    outputs: list[Any] = [None] * len(jobs)
    halts: list[_Halt] = []
    crashes: list[BaseException] = []

    def work(position: int) -> None:
        try:
            running = jobs[position]()
            while True:
                try:
                    happened.put(next(running))
                except StopIteration as finished:
                    outputs[position] = finished.value
                    return
        except _Halt as halt:
            halts.append(halt)
        except BaseException as crash:  # noqa: BLE001  (raised again below, in the caller's thread)
            crashes.append(crash)

    with ThreadPoolExecutor(max_workers=min(concurrency, len(jobs), 8)) as pool:
        futures = [pool.submit(work, position) for position in range(len(jobs))]
        while True:
            stillWorking = any(not future.done() for future in futures)
            try:
                yield happened.get(timeout=0.01)
            except queue.Empty:
                if not stillWorking:
                    break
    if crashes:
        raise crashes[0]
    if halts:
        raise next((halt for halt in halts if halt.status == FAILED), halts[0])
    return outputs


def _finished(events: Iterator[WorkflowEvent]) -> WorkflowRun:
    run: WorkflowRun | None = None
    for event in events:
        if event.type == "done":
            run = event.run
    assert run is not None
    return run


def _lowerFirst(name: str) -> str:
    return name[:1].lower() + name[1:]


# A workflow as a tool ----------------------------------------------------------------------------

class WorkflowTool(Tool):
    """A workflow an agent can call. The arguments are the workflow's input. The agent is
    given the output, or told plainly that the workflow failed or is waiting for a person."""

    def __init__(this, workflow: Any, *, name: str | None = None, description: str | None = None) -> None:
        this.workflow = workflow() if isinstance(workflow, type) else workflow
        this.name = name or "run_" + _snake(this.workflow.workflowName())
        this.description = description or this.workflow.description or f"Run the {this.workflow.workflowName()} workflow."
        this.runs: list[WorkflowRun] = []
        this.usages: list[Usage] = []
        this._lock = threading.Lock()

    def takesObject(this) -> bool:
        return this.workflow.input is not None and schemaFor(this.workflow.input).get("type") == "object"

    def toolParameters(this) -> dict[str, Any]:
        if this.takesObject():
            return schemaFor(this.workflow.input)
        wanted = schemaFor(this.workflow.input) if this.workflow.input is not None else {"type": "string"}
        return {"type": "object", "properties": {"input": {**wanted, "description": "What the workflow is started with."}},
                "required": ["input"], "additionalProperties": False}

    def handle(this, context: dict[str, Any] | None = None, **arguments: Any) -> Any:
        workflow = copy.copy(this.workflow)
        workflow.context = dict(context or {})
        run = workflow.start(arguments if this.takesObject() else arguments.get("input"))
        with this._lock:
            this.runs.append(run)
            this.usages.append(run.usage)
        if run.failed:
            raise ToolError(f"The {workflow.workflowName()} workflow failed: {run.error}")
        if run.suspended:
            return (f"The {workflow.workflowName()} workflow is NOT finished. It is waiting for a person to decide "
                    f"(run id {run.id}). Tell the user it is waiting; do not say it is done.")
        return run.output

    def takeUsage(this) -> list[Usage]:
        with this._lock:
            taken, this.usages = this.usages, []
        return taken
