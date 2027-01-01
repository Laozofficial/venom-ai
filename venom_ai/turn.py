"""Adding one run to a conversation that other requests may be using at the same time.

An agent loads a conversation, thinks for a while and saves. Another message, or a second yes
to the same question, can arrive in between. So a run never writes back the conversation it
loaded: it adds its own messages to the one that is stored by then, in one step.
"""

from __future__ import annotations

from typing import Any, Callable

from venom_ai.memory import ConversationStore, updateStored
from venom_ai.messages import STATE, TOOL, USER, Message, ToolResult

# The parts of a conversation's state that belong to the conversation, not to one run
_SHARED = ("pending", "running", "recalled", "agent")

Change = Callable[[list[Message], dict[str, Any]], "tuple[list[Message], dict[str, Any]]"]


def splitState(messages: list[Message]) -> tuple[list[Message], dict[str, Any]]:
    """The conversation, and what the agent itself kept with it."""
    state: dict[str, Any] = {}
    for message in messages:
        if message.role == STATE:
            state.update(message.stateValues())
    return [message for message in messages if message.role != STATE], state


def withState(messages: list[Message], state: dict[str, Any]) -> list[Message]:
    return [*messages, Message.state(state)] if state else list(messages)


def callIds(action: dict[str, Any] | None) -> set[str]:
    """The ids of all the calls the model made together with a waiting action."""
    if not action:
        return set()
    return {call["id"] for call in action.get("calls", [])} | {done["callId"] for done in action.get("results", [])}


def closed(action: dict[str, Any], why: str) -> Message:
    """The results of an action that is not run: what did run beside it, and why it was not."""
    return Message.tool([*(ToolResult(**done) for done in action.get("results", [])),
                         *(ToolResult(call["id"], call["name"], why, isError=True) for call in action.get("calls", []))])


class Turn:
    """One run's part of a stored conversation."""

    def __init__(this, store: ConversationStore, conversationId: str, agent: str) -> None:
        this.store = store
        this.conversationId = conversationId
        this.agent = agent
        # How this run dealt with the action that was waiting when it began
        this.settlement: Message | None = None
        this.confirming = False

    def change(this, change: Change) -> list[Message]:
        """Change what is stored now, in one step. May be called again when another request was first."""
        def apply(stored: list[Message]) -> list[Message]:
            return withState(*change(*splitState(stored)))

        return updateStored(this.store, this.conversationId, apply, this.agent)

    # An action that was waiting ------------------------------------------------------------------

    def claim(this, action: dict[str, Any]) -> bool:
        """Take a waiting action, so that only one request can run it."""
        taken = False

        def take(messages: list[Message], state: dict[str, Any]) -> tuple[list[Message], dict[str, Any]]:
            nonlocal taken
            taken = callIds(state.get("pending")) == callIds(action)
            if taken:
                state["running"] = state.pop("pending")
            return messages, state

        this.change(take)
        return taken

    def release(this, action: dict[str, Any]) -> None:
        """Put an action back that was taken and not started."""
        def putBack(messages: list[Message], state: dict[str, Any]) -> tuple[list[Message], dict[str, Any]]:
            if callIds(state.get("running")) == callIds(action) and not state.get("pending"):
                state["pending"] = state.pop("running")
            return messages, state

        this.change(putBack)

    def settle(this, settlement: Message, messages: list[Message], *, confirming: bool) -> None:
        """Add the results of the waiting action to this run's messages. Those of an action that
        was confirmed are stored at once: whatever happens next, it is known that it was done."""
        messages.append(settlement)
        this.settlement, this.confirming = settlement, confirming
        if confirming:
            this.keep([], {})

    # Saving --------------------------------------------------------------------------------------

    def keep(this, added: list[Message], state: dict[str, Any]) -> list[Message]:
        """Add this run's messages and return the whole conversation as it is stored now."""
        return this.change(lambda messages, current: this.merge(messages, current, added, state))

    def merge(this, messages: list[Message], current: dict[str, Any], added: list[Message],
              state: dict[str, Any]) -> tuple[list[Message], dict[str, Any]]:
        recalled = int(current.get("recalled", 0) or 0)
        ours = state.get("pending")
        # An action that waits or runs keeps the end of the conversation: its results have to
        # follow its calls. Remember where its turn starts, since messages may go in before it
        other = current.get("pending") or current.get("running")
        opening = messages[_startOf(messages, other)] if other and messages else None

        end = None
        if this.settlement is not None:
            end = _answer(messages, this.settlement, replace=this.confirming)
            if end is not None:
                recalled = min(recalled, end - 1)
            elif this.confirming:
                return messages, current  # the conversation was forgotten in the meantime
            ids = {done.callId for done in this.settlement.toolResults}
            if other and callIds(other) == ids:
                current.pop("pending", None)
                current.pop("running", None)
                other = None
        if other and ours:
            # Both wait for a yes, and a yes can only mean one of them: the last one asked for
            why = "Not done: another action was waiting for the user's yes." if current.get("pending") else _UNKNOWN
            _answer(messages, closed(other, why), replace=False)
            current.pop("pending", None)
            current.pop("running", None)
            other = None

        if other:
            at = next((index for index, message in enumerate(messages) if message is opening), len(messages))
        elif this.confirming and not ours and end is not None:
            at = end
        else:
            at = len(messages)
        messages[at:at] = added
        recalled = min(recalled, at)
        if other:
            other["startsAt"] = at + len(added) if opening is not None else 0
        if ours:
            current["pending"] = {**ours, "startsAt": at}

        current.update({name: value for name, value in state.items() if name not in _SHARED})
        if "agent" in state and not other:
            current["agent"] = state["agent"]  # otherwise the agent that asked has to get the yes
        if "recalled" in current:
            current["recalled"] = recalled
        return messages, current

    def noteRecalled(this, kept: list[Message], reached: int) -> None:
        """Write down how far the conversation was embedded. Messages that moved since are not
        counted, so they are embedded again the next time."""
        embedded = [message.toDict() for message in splitState(kept)[0]]

        def note(messages: list[Message], state: dict[str, Any]) -> tuple[list[Message], dict[str, Any]]:
            same = 0
            for message, before in zip(messages, embedded):
                if message.toDict() != before:
                    break
                same += 1
            earlier = int(state.get("recalled", 0) or 0)
            state["recalled"] = max(earlier, reached) if same == len(embedded) else min(earlier, same)
            return messages, state

        this.change(note)


_UNKNOWN = "This action was started. It is not known yet whether it was done: do not say that it was, or that it was not."


def closing(pending: dict[str, Any] | None, running: dict[str, Any] | None) -> Message | None:
    """What a new message makes of an action that was still waiting, or that is running."""
    if pending:
        return closed(pending, "Not done: the user moved on without confirming.")
    return closed(running, _UNKNOWN) if running else None


def interrupted(action: dict[str, Any], done: list[ToolResult], started: str) -> Message:
    """The results of a confirmed action that was cut short while the call `started` ran."""
    known = {result.callId for result in done}
    return Message.tool([*done, *(
        ToolResult(call["id"], call["name"], _UNKNOWN if call["id"] == started else "Not done: an earlier action was cut short.", isError=True)
        for call in action.get("calls", []) if call["id"] not in known)])


def _callsAt(messages: list[Message], ids: set[str]) -> int | None:
    return next((index for index in range(len(messages) - 1, -1, -1)
                 if messages[index].toolCalls and {call.id for call in messages[index].toolCalls} == ids), None)


def _answer(messages: list[Message], results: Message, *, replace: bool) -> int | None:
    """Put results behind the calls they belong to, in the order of the calls. Results that are
    there already stay, unless `replace` is set. Returns the position behind them, or None when
    the calls are not in the conversation."""
    at = _callsAt(messages, {done.callId for done in results.toolResults})
    if at is None:
        return None
    order = {call.id: position for position, call in enumerate(messages[at].toolCalls)}
    ordered = Message.tool(sorted(results.toolResults, key=lambda done: order[done.callId]))
    if at + 1 < len(messages) and messages[at + 1].role == TOOL:
        if replace:
            messages[at + 1] = ordered
    else:
        messages.insert(at + 1, ordered)
    return at + 2


def _startOf(messages: list[Message], action: dict[str, Any]) -> int:
    """Where the turn that asked for an action begins."""
    start = action.get("startsAt")
    if isinstance(start, int) and 0 <= start < len(messages):
        return start
    calls = _callsAt(messages, callIds(action))
    last = len(messages) - 1 if calls is None else calls
    return next((index for index in range(last, -1, -1) if messages[index].role == USER), 0)
