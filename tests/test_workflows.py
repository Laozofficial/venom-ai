"""Workflows: steps in an order the code decides, against a scripted model."""
import json
import threading
from dataclasses import dataclass

import pytest

from venom_ai import (
    Agent,
    Ai,
    FileRunStore,
    MemoryRunStore,
    Step,
    Tool,
    ToolCall,
    ToolError,
    Workflow,
    WorkflowError,
    WorkflowFailed,
    WorkflowRun,
    WorkflowTool,
    step,
    tool,
)


@step
def findOrder(data):
    """Look the order up."""
    return {"order": data["order"], "total": 45000}


@step
def addFee(data):
    return {**data, "total": data["total"] + 50}


@step
def askManager(data, flow):
    if not flow.resumed:
        flow.suspend({"question": f"Refund order {data['order']}?"})
    return {**data, "approved": flow.resumeData["approved"]}


def statuses(run):
    return {path: record.status for path, record in run.steps.items()}


# Steps one after another --------------------------------------------------------------------------

def test_each_step_receives_what_the_one_before_returned():
    run = Workflow("refund").then(findOrder).then(addFee).start({"order": "1042"})
    assert run.succeeded and run.status == "success"
    assert run.output == {"order": "1042", "total": 45050}
    assert run.steps["findOrder"].output == {"order": "1042", "total": 45000} and run.steps["findOrder"].attempts == 1
    assert run.result("addFee") == run.output and run.result("missing", "none") == "none"
    assert run.workflow == "refund" and run.input == {"order": "1042"} and len(run.id) == 32
    # A step is still a function
    assert findOrder({"order": "7"}) == {"order": "7", "total": 45000}


def test_a_workflow_can_be_a_class():
    class RefundWorkflow(Workflow):
        description = "Refund an order."

        def define(this):
            this.then(findOrder).then(addFee)

    workflow = RefundWorkflow()
    assert workflow.workflowName() == "refund"
    assert workflow.start({"order": "9"}).output["total"] == 45050


def test_a_step_can_be_a_class_a_lambda_or_a_plain_function():
    class Double(Step):
        def handle(this, data):
            return data * 2

    def addOne(data):
        return data + 1

    run = Workflow("sums").then(Double).then(addOne).then(lambda data: data * 10, name="timesTen").map(lambda data: {"answer": data}).start(4)
    assert run.output == {"answer": 90}
    assert list(run.steps) == ["double", "addOne", "timesTen", "map4"]
    with pytest.raises(WorkflowError, match="needs a name"):
        Workflow("sums").then(lambda data: data)
    with pytest.raises(TypeError, match="is not a step"):
        Workflow("sums").then(42)


def test_two_steps_cannot_share_a_name_but_a_step_can_be_used_twice_under_another():
    with pytest.raises(WorkflowError, match="already has a step named 'addFee'"):
        Workflow("fees").then(addFee).then(addFee)
    run = Workflow("fees").then(findOrder).then(addFee).then(addFee.called("addFeeAgain")).start({"order": "1"})
    assert run.output["total"] == 45100 and "addFeeAgain" in run.steps


def test_steps_share_state_and_see_context_and_earlier_results():
    @step
    def first(data, flow):
        flow.state["seen"] = [flow.context["user"]]
        return data + 1

    @step
    def second(data, flow):
        flow.state["seen"].append(flow.result("first"))
        return {"input": flow.input, "attempt": flow.attempt, "runId": flow.runId, "missing": flow.result("nothing", "none")}

    run = Workflow("shared").then(first).then(second).using(user="ada").start(1)
    assert run.state == {"seen": ["ada", 2]}
    assert run.output == {"input": 1, "attempt": 1, "runId": run.id, "missing": "none"}


def test_what_a_step_returns_is_kept_as_plain_data():
    @dataclass
    class Order:
        number: str
        items: tuple

    run = Workflow("plain").then(lambda data: Order("1042", ("kettle", "iron")), name="load").start()
    assert run.output == {"number": "1042", "items": ["kettle", "iron"]}
    json.dumps(run.toDict())


# Schemas ------------------------------------------------------------------------------------------

def test_the_input_and_output_of_a_workflow_and_a_step_are_checked():
    @dataclass
    class RefundRequest:
        order: str
        amount: int

    @step(input=RefundRequest, output={"type": "object", "properties": {"refunded": {"type": "integer"}}, "required": ["refunded"]})
    def refund(request):
        # A step with a dataclass as its input is given one
        return {"refunded": request.amount} if request.amount < 100 else {"refunded": "all of it"}

    workflow = Workflow("refund", input=RefundRequest).then(refund)
    assert workflow.start({"order": "1042", "amount": 50}).output == {"refunded": 50}

    wrongInput = workflow.start({"order": "1042"})
    assert wrongInput.failed and wrongInput.error == "The input of refund is not valid: amount is required."
    assert wrongInput.steps == {}

    wrongOutput = workflow.start({"order": "1042", "amount": 500})
    assert wrongOutput.failed and "The output of refund is not valid: refunded must be an integer" in wrongOutput.error
    assert wrongOutput.steps["refund"].status == "failed"

    stepInput = Workflow("loose").then(refund).start({"order": 7})
    assert stepInput.failed and "The input of refund is not valid" in stepInput.error and stepInput.failedStep == "refund"

    final = Workflow("typed", output={"type": "string"}).then(findOrder).start({"order": "1"})
    assert final.failed and final.error.startswith("The output of typed is not valid")


# Failing and retrying -----------------------------------------------------------------------------

def test_a_failing_step_fails_the_run_and_later_steps_do_not_run():
    ran = []

    @step
    def explode(data):
        raise RuntimeError("the gateway is down")

    run = Workflow("pay").then(findOrder).then(explode).then(lambda data: ran.append(data), name="after").start({"order": "1"})
    assert run.failed and run.error == "explode failed: RuntimeError: the gateway is down" and run.failedStep == "explode"
    assert statuses(run) == {"findOrder": "success", "explode": "failed"} and ran == []
    assert run.steps["explode"].error == "RuntimeError: the gateway is down" and run.output is None
    with pytest.raises(WorkflowFailed, match="the gateway is down") as raised:
        run.throw()
    assert raised.value.run is run and raised.value.step == "explode" and isinstance(raised.value.__cause__, RuntimeError)
    assert Workflow("ok").then(findOrder).start({"order": "1"}).throw().succeeded


def test_a_step_is_tried_again_as_often_as_it_says():
    attempts = []

    @step(retries=2, retryDelay=1.5)
    def flaky(data, flow):
        attempts.append(flow.attempt)
        if flow.attempt < 3:
            raise ConnectionError("try again")
        return "paid"

    events = list(Workflow("pay").then(flaky).stream())
    run = events[-1].run
    assert run.succeeded and run.output == "paid" and attempts == [1, 2, 3] and run.steps["flaky"].attempts == 3
    assert [event.type for event in events] == ["start", "step_start", "step_retry", "step_retry", "step_done", "done"]
    assert events[2].error == "ConnectionError: try again" and events[2].attempt == 1
    assert Ai.waits == [1.5, 1.5]


def test_the_workflow_sets_retries_for_steps_that_do_not():
    calls = {"count": 0}

    @step
    def unreliable(data):
        calls["count"] += 1
        raise ValueError("no")

    run = Workflow("pay", retries=1).then(unreliable).start()
    assert run.failed and calls["count"] == 2 and run.steps["unreliable"].attempts == 2

    calls["count"] = 0
    assert Workflow("pay", retries=3).then(step(unreliable.function, name="once", retries=0)).start().failed
    assert calls["count"] == 1


def test_a_failed_run_can_be_retried_from_the_step_that_failed():
    ran = []
    gateway = {"up": False}

    @step
    def charge(data):
        ran.append("charge")
        if not gateway["up"]:
            raise ConnectionError("down")
        return "charged"

    workflow = Workflow("pay").then(lambda data: ran.append("load") or "loaded", name="load").then(charge)
    run = workflow.start()
    assert run.failed and ran == ["load", "charge"]
    gateway["up"] = True
    again = run.retry()
    assert again is run and run.succeeded and run.output == "charged" and run.error == ""
    assert ran == ["load", "charge", "charge"]
    with pytest.raises(WorkflowError, match="nothing to retry"):
        run.retry()


# Side by side, branches, lists and loops ------------------------------------------------------------

def test_parallel_steps_run_side_by_side_with_the_same_input():
    together = threading.Barrier(2, timeout=5)

    @step
    def stock(data):
        together.wait()
        return {"inStock": True}

    @step
    def price(data):
        together.wait()
        return {"price": data["order"] + "-45000"}

    run = Workflow("check").parallel([stock, price]).then(lambda data: sorted(data), name="names").start({"order": "1042"})
    assert run.steps["stock"].output == {"inStock": True} and run.steps["price"].output == {"price": "1042-45000"}
    assert run.output == ["price", "stock"]


def test_a_failure_in_one_parallel_step_fails_the_run_but_keeps_the_others_work():
    @step
    def works(data):
        return "fine"

    @step
    def breaks(data):
        raise RuntimeError("broken")

    run = Workflow("check").parallel([works, breaks]).start()
    assert run.failed and run.failedStep == "breaks" and statuses(run) == {"works": "success", "breaks": "failed"}


def test_a_branch_takes_the_first_case_that_is_true():
    workflow = (Workflow("refund").then(findOrder)
                .branch([(lambda data: data["total"] > 100000, step(lambda data: "manager", name="askBoss")),
                         (lambda data, flow: data["total"] > flow.input["limit"], step(lambda data: "review", name="review"))],
                        otherwise=step(lambda data: "auto", name="automatic"))
                .then(lambda data: "Decision: " + data, name="report"))
    assert workflow.start({"order": "1", "limit": 1000}).output == "Decision: review"
    small = workflow.start({"order": "1", "limit": 99999})
    assert small.output == "Decision: auto" and list(small.steps) == ["findOrder", "automatic", "report"]

    # With no match and no otherwise, the data passes through
    passed = Workflow("pass").branch([(lambda data: False, addFee)]).start({"total": 1})
    assert passed.output == {"total": 1} and passed.steps == {}

    broken = Workflow("broken").branch([(lambda data: data["missing"], addFee)]).start({})
    assert broken.failed and "The condition for addFee failed: KeyError" in broken.error


def test_foreach_runs_a_step_for_every_item_in_order():
    @step
    def label(item, flow):
        return f"{flow.index}:{item.upper()}"

    run = Workflow("labels").foreach(label, concurrency=3).start(["kettle", "iron", "fan", "lamp"])
    assert run.output == ["0:KETTLE", "1:IRON", "2:FAN", "3:LAMP"]
    assert statuses(run) == {"label": "success"} and run.steps["label"].output == run.output
    assert Workflow("labels").foreach(label).start([]).output == []
    notAList = Workflow("labels").foreach(label).start("kettle")
    assert notAList.failed and notAList.error == "foreach needs a list, and label was given str."


def test_dountil_and_dowhile_repeat_a_step():
    @step
    def double(data, flow):
        return {"value": data["value"] * 2, "round": flow.iteration}

    until = Workflow("grow").dountil(double, lambda data: data["value"] >= 20).start({"value": 3})
    assert until.output == {"value": 24, "round": 3} and until.steps["double"].iterations == 3
    assert list(until.steps) == ["double"]

    whileTrue = Workflow("grow").dowhile(double, lambda data, flow: flow.iteration < 2).start({"value": 1})
    assert whileTrue.output == {"value": 4, "round": 2}

    endless = Workflow("grow").dowhile(double, lambda data: True, maxLoops=5).start({"value": 1})
    assert endless.failed and endless.error == "double was still looping after 5 rounds."


def test_sleep_waits_between_steps_without_really_waiting_in_tests():
    run = Workflow("slow").then(findOrder).sleep(30).then(addFee).start({"order": "1"})
    assert run.succeeded and Ai.waits == [30]


# Workflows inside workflows -------------------------------------------------------------------------

def test_a_workflow_can_be_a_step_of_another():
    class PricingWorkflow(Workflow):
        input = {"type": "object", "required": ["order"]}

        def define(this):
            this.then(findOrder).then(addFee)

    run = Workflow("refund").then(PricingWorkflow).then(lambda data: data["total"], name="total").start({"order": "1042"})
    assert run.output == 45050
    assert statuses(run) == {"pricing": "success", "pricing.findOrder": "success", "pricing.addFee": "success", "total": "success"}
    assert run.steps["pricing"].output == {"order": "1042", "total": 45050}

    wrong = Workflow("refund").then(PricingWorkflow().asStep("prices")).start({})
    assert wrong.failed and wrong.error == "The input of pricing is not valid: order is required."


def test_a_step_inside_a_nested_workflow_finds_its_neighbours():
    inner = Workflow("inner").then(findOrder).then(lambda data, flow: flow.result("findOrder")["total"] + flow.input["tip"], name="sum")
    run = Workflow("outer").map(lambda data: {**data, "tip": 5}).then(inner).start({"order": "1"})
    assert run.output == 45005


# Agents and tools as steps --------------------------------------------------------------------------

def test_an_agent_is_a_step_and_its_tokens_are_counted():
    class Summariser(Agent):
        instructions = "Summarise the order in one line."

    fake = Ai.fake(["Order 1042 costs 45000.", "Short."])
    workflow = Workflow("report").then(findOrder).then(Summariser).using(user="ada")
    run = workflow.start({"order": "1042"})
    assert run.output == "Order 1042 costs 45000." and run.usage.totalTokens == 15
    assert json.loads(fake.prompts()[0]) == {"order": "1042", "total": 45000}
    assert list(run.steps) == ["findOrder", "summariser"]

    from venom_ai import AgentStep

    custom = Workflow("report").then(findOrder).then(AgentStep(Summariser, name="shorten", prompt=lambda data: f"Order {data['order']}"))
    assert custom.start({"order": "7"}).output == "Short." and fake.prompts()[-1] == "Order 7"


def test_an_agent_step_with_a_schema_returns_data_and_streams_its_text():
    class Classifier(Agent):
        schema = {"type": "object", "properties": {"urgent": {"type": "boolean"}}, "required": ["urgent"]}

    Ai.fake([{"urgent": True}])
    run = Workflow("triage").then(Classifier).then(lambda data: "page" if data["urgent"] else "queue", name="decide").start("The site is down")
    assert run.output == "page" and run.steps["classifier"].output == {"urgent": True}

    class Writer(Agent):
        pass

    Ai.fake(["Two words."])
    events = list(Workflow("write").then(Writer).stream("Write"))
    assert [(event.step, event.text) for event in events if event.type == "text"] == [("writer", "Two "), ("writer", "words.")]


def test_an_agent_step_that_needs_a_yes_suspends_the_run():
    done = []

    @tool(writes=True)
    def refundOrder(orderNumber):
        done.append(orderNumber)
        return "Refunded " + orderNumber

    class Refunder(Agent):
        tools = [refundOrder]

    fake = Ai.fake([ToolCall("1", "refundOrder", {"orderNumber": "1042"}), "The refund is done.",
                    ToolCall("2", "refundOrder", {"orderNumber": "7"}), "Left as it is."])
    workflow = Workflow("refund", store=MemoryRunStore()).then(Refunder)
    run = workflow.start("Refund order 1042")
    assert run.suspended and done == []
    assert run.suspendPayload["confirm"][0]["tool"] == "refundOrder" and "Please confirm" in run.suspendPayload["text"]
    finished = workflow.resume(run.id, True)
    assert finished.succeeded and finished.output == "The refund is done." and done == ["1042"]
    assert finished.usage.totalTokens == 30
    fake.assertToolResult("refundOrder", containing="Refunded 1042")

    declined = workflow.start("Refund order 7").resume({"confirm": False, "reason": "too late"})
    assert declined.output == "Left as it is." and done == ["1042"]
    fake.assertToolResult("refundOrder", containing="Their reason: too late")


def test_a_tool_is_a_step():
    @tool
    def orderStatus(orderNumber: str, context=None):
        """Look up where an order is."""
        return {"order": orderNumber, "status": "shipped", "for": (context or {}).get("user")}

    class Stamp(Tool):
        def handle(this, status: str):
            if status != "shipped":
                raise ToolError("Only shipped orders are stamped.")
            return "stamped"

    workflow = Workflow("status").then(orderStatus).map(lambda data: {"status": data["status"]}).then(Stamp).using(user="ada")
    run = workflow.start({"orderNumber": "1042"})
    assert run.output == "stamped" and run.steps["orderStatus"].output == {"order": "1042", "status": "shipped", "for": "ada"}
    wrong = workflow.start({"orderNumber": 1042})
    assert wrong.failed and "orderNumber must be a string" in wrong.error

    @tool(writes=True, sample={"sent": "sample"})
    def sendEmail(address):
        raise AssertionError("must not run in the sandbox")

    Ai.sandbox()
    try:
        assert Workflow("mail").then(sendEmail).start({"address": "a@b.co"}).output == {"sent": "sample"}
    finally:
        Ai.sandbox(False)


# Suspend and resume ---------------------------------------------------------------------------------

def test_a_step_can_suspend_the_run_and_be_resumed_with_data():
    ran = []

    @step
    def load(data):
        ran.append("load")
        return {"order": data["order"]}

    workflow = Workflow("refund", store=MemoryRunStore()).then(load).then(askManager).then(addFee.called("finish"))
    with pytest.raises(WorkflowError, match="There is no saved run 'nope'"):
        workflow.find("nope")
    run = workflow.start({"order": "1042", "total": 1})
    assert run.suspended and run.status == "suspended" and run.output is None
    assert run.suspendedSteps == ["askManager"] and run.suspendPayload == {"question": "Refund order 1042?"}
    assert statuses(run) == {"load": "success", "askManager": "suspended"}

    # Another request: the run is found by its id, and only the remaining steps run
    found = workflow.find(run.id)
    assert found.suspended and found.suspendPayload == {"question": "Refund order 1042?"} and found.id == run.id
    resumed = Workflow("refund", store=workflow.store).then(load).then(askManager).then(
        step(lambda data: {**data, "finished": True}, name="finish")).resume(run.id, {"approved": True})
    assert resumed.succeeded and resumed.output == {"order": "1042", "approved": True, "finished": True}
    assert ran == ["load"] and resumed.steps["askManager"].attempts == 2 and resumed.steps["askManager"].payload is None

    # The saved run now says it is finished, so it cannot be resumed twice
    with pytest.raises(WorkflowError, match="is not waiting to be resumed: it is success"):
        workflow.resume(run.id, {"approved": True})
    workflow.forget(run.id)
    with pytest.raises(WorkflowError):
        workflow.find(run.id)


def test_a_run_can_be_resumed_from_the_run_itself_and_suspend_again():
    @step
    def twoSignatures(data, flow):
        signed = flow.memo.get("signed", [])
        if flow.resumed:
            signed = [*signed, flow.resumeData]
        if len(signed) < 2:
            flow.memo["signed"] = signed
            flow.suspend({"have": signed})
        return signed

    run = Workflow("sign").then(twoSignatures).start()
    assert run.suspendPayload == {"have": []}
    assert run.resume("ada").suspendPayload == {"have": ["ada"]}
    assert run.resume("grace").output == ["ada", "grace"]


def test_a_snapshot_is_plain_json_and_survives_a_file_store(tmp_path):
    store = FileRunStore(tmp_path / "runs")

    class RefundWorkflow(Workflow):
        def define(this):
            this.then(findOrder).then(askManager)

    first = RefundWorkflow(store=store)
    first.using(user="ada")
    run = first.start({"order": "1042"}, runId="refund/1042")
    assert run.id == "refund/1042" and store.path(run.id).name == "refund_1042.json"
    onDisk = json.loads(store.path(run.id).read_text(encoding="utf-8"))
    assert onDisk["status"] == "suspended" and onDisk["workflow"] == "refund" and onDisk["input"] == {"order": "1042"}
    assert onDisk["steps"]["askManager"] == {"status": "suspended", "output": None, "attempts": 1,
                                              "payload": {"question": "Refund order 1042?"}}
    assert "user" not in json.dumps(onDisk)      # the context is not saved

    rebuilt = WorkflowRun.fromDict(json.loads(json.dumps(run.toDict())))
    assert rebuilt.toDict() == run.toDict()
    with pytest.raises(WorkflowError, match="not attached to a workflow"):
        rebuilt.resume({"approved": True})

    done = RefundWorkflow(store=store).resume("refund/1042", {"approved": False})
    assert done.output == {"order": "1042", "total": 45000, "approved": False}
    assert json.loads(store.path(run.id).read_text(encoding="utf-8"))["status"] == "success"
    assert store.load("missing") is None

    other = Workflow("other", store=store)
    with pytest.raises(WorkflowError, match="belongs to the workflow 'refund', not other"):
        other.find("refund/1042")


def test_runs_use_the_configured_store_when_none_is_given(tmp_path):
    Ai.configure({**Ai.config(), "workflows": {"store": "file", "path": str(tmp_path / "flows")}})
    run = Workflow("refund").then(findOrder).then(askManager).start({"order": "1"})
    assert (tmp_path / "flows" / f"{run.id}.json").exists()
    assert Workflow("refund").then(findOrder).then(askManager).resume(run.id, {"approved": True}).succeeded

    Ai.configure({**Ai.config(), "workflows": {"store": "redis"}})
    with pytest.raises(WorkflowError, match="no workflow store named 'redis'"):
        Workflow("refund").then(askManager).start({"order": "1"})


def test_a_finished_run_is_only_saved_when_asked():
    store = MemoryRunStore()
    workflow = Workflow("quick", store=store).then(findOrder)
    run = workflow.start({"order": "1"})
    assert store.runs == {}
    run.save()
    assert workflow.find(run.id).output == {"order": "1", "total": 45000}


def test_suspending_inside_a_nested_workflow_resumes_in_the_right_place():
    ran = []
    inner = Workflow("approval").then(lambda data: ran.append("prepare") or data, name="prepare").then(askManager)
    outer = Workflow("refund", store=MemoryRunStore()).then(findOrder).then(inner).then(lambda data: data["approved"], name="answer")
    run = outer.start({"order": "1042"})
    assert run.suspendedSteps == ["approval.askManager"]
    assert statuses(run) == {"findOrder": "success", "approval": "waiting", "approval.prepare": "success",
                             "approval.askManager": "suspended"}
    done = outer.resume(run.id, {"approved": True}, step="askManager")
    assert done.output is True and ran == ["prepare"] and done.steps["approval"].status == "success"


def test_parallel_steps_can_wait_at_once_and_are_resumed_by_name():
    @step
    def legal(data, flow):
        if not flow.resumed:
            flow.suspend("legal?")
        return flow.resumeData

    @step
    def finance(data, flow):
        if not flow.resumed:
            flow.suspend("finance?")
        return flow.resumeData

    counted = []
    workflow = Workflow("signoff", store=MemoryRunStore()).parallel(
        [legal, finance, step(lambda data: counted.append(1) or "counted", name="count")])
    run = workflow.start()
    assert sorted(run.suspendedSteps) == ["finance", "legal"] and run.steps["count"].status == "success"
    with pytest.raises(WorkflowError, match="Several steps are waiting"):
        run.resume("yes")
    with pytest.raises(WorkflowError, match="'nobody' is not one waiting step"):
        run.resume("yes", step="nobody")
    half = run.resume("yes", step="legal")
    assert half.suspended and half.suspendedSteps == ["finance"] and half.steps["legal"].output == "yes"
    done = workflow.resume(run.id, "no")
    assert done.output == {"legal": "yes", "finance": "no", "count": "counted"} and counted == [1]


def test_a_list_and_a_loop_resume_where_they_stopped():
    seen = []

    @step
    def review(item, flow):
        seen.append(item)
        if item == "risky" and not flow.resumed:
            flow.suspend({"item": item})
        return item.upper()

    workflow = Workflow("reviews", store=MemoryRunStore()).foreach(review)
    run = workflow.start(["safe", "risky", "plain"])
    assert run.suspendedSteps == ["review[1]"] and run.steps["review"].status == "waiting"
    done = workflow.resume(run.id, True)
    assert done.output == ["SAFE", "RISKY", "PLAIN"] and seen == ["safe", "risky", "risky", "plain"]
    assert list(done.steps) == ["review"]

    @step
    def poll(data, flow):
        if flow.iteration == 2 and not flow.resumed:
            flow.suspend({"round": 2})
        return data + 1

    loop = Workflow("polling", store=MemoryRunStore()).dountil(poll, lambda data: data >= 3)
    waiting = loop.start(0)
    assert waiting.suspendedSteps == ["poll#2"] and waiting.steps["poll"].iterations == 1
    assert loop.resume(waiting.id).output == 3


def test_a_resumed_run_takes_the_same_branch_even_when_the_state_has_changed():
    @step
    def approveLarge(data, flow):
        if not flow.resumed:
            flow.state["limit"] = 10**9      # a condition evaluated again would now choose the other branch
            flow.suspend()
        return "large"

    workflow = Workflow("branching", store=MemoryRunStore()).branch(
        [(lambda data, flow: data > flow.state.get("limit", 100), approveLarge)], otherwise=step(lambda data: "small", name="small"))
    run = workflow.start(500)
    assert run.suspended
    assert workflow.resume(run.id).output == "large"


# Events -----------------------------------------------------------------------------------------

def test_a_stream_tells_what_happens_as_it_happens():
    workflow = Workflow("refund", store=MemoryRunStore()).then(findOrder).then(askManager)
    events = list(workflow.stream({"order": "1042"}))
    assert [event.type for event in events] == ["start", "step_start", "step_done", "step_start", "step_suspended", "suspended", "done"]
    assert events[2].toDict() == {"type": "step_done", "step": "findOrder", "path": "findOrder", "output": {"order": "1042", "total": 45000}}
    assert events[4].toDict() == {"type": "step_suspended", "step": "askManager", "path": "askManager",
                                  "payload": {"question": "Refund order 1042?"}}
    last = events[-1].toDict()
    assert last["status"] == "suspended" and last["suspended"] == {"askManager": {"question": "Refund order 1042?"}}
    json.dumps([event.toDict() for event in events])

    resumed = list(workflow.streamResume(events[-1].run.id, {"approved": True}))
    assert [event.type for event in resumed] == ["start", "step_start", "step_done", "done"]
    assert resumed[-1].toDict()["output"]["approved"] is True
    again = list(workflow.stream({"order": "1"}))[-1].run
    assert [event.type for event in again.streamResume({"approved": False})][-1] == "done"


def test_a_failure_is_an_event_and_listeners_hear_everything():
    heard = []
    Ai.listen(lambda name, details: heard.append(name) if name.startswith("workflow_") else None)

    @step
    def explode(data):
        raise RuntimeError("no")

    events = list(Workflow("pay").then(explode).stream())
    assert [event.type for event in events] == ["start", "step_start", "step_failed", "done"]
    assert events[2].toDict() == {"type": "step_failed", "step": "explode", "path": "explode", "error": "RuntimeError: no", "attempt": 1}
    assert events[-1].run.failed
    assert heard == ["workflow_start", "workflow_step_start", "workflow_step_failed", "workflow_done"]


def test_events_of_parallel_steps_all_arrive():
    workflow = Workflow("wide").parallel([step(lambda data, name=name: name, name=name) for name in ("a", "b", "c")])
    events = list(workflow.stream())
    assert sorted(event.step for event in events if event.type == "step_done") == ["a", "b", "c"]
    assert events[-1].run.output == {"a": "a", "b": "b", "c": "c"}


# A workflow as a tool ---------------------------------------------------------------------------

def test_an_agent_can_run_a_workflow_as_a_tool():
    class PricingWorkflow(Workflow):
        description = "Work out what an order costs with fees."
        input = {"type": "object", "properties": {"order": {"type": "string"}}, "required": ["order"], "additionalProperties": False}

        def define(this):
            this.then(findOrder).then(addFee)

    class Assistant(Agent):
        tools = [PricingWorkflow]

    fake = Ai.fake([ToolCall("1", "run_pricing", {"order": "1042"}), "It costs 45050."])
    assert Assistant().prompt("What does order 1042 cost?").text == "It costs 45050."
    sent = fake.requests[0].tools[0]
    assert sent.toolName() == "run_pricing" and sent.toolDescription() == "Work out what an order costs with fees."
    assert sent.toolParameters() == PricingWorkflow.input
    fake.assertToolResult("run_pricing", containing='"total": 45050')


def test_a_workflow_tool_tells_the_model_when_it_failed_or_is_waiting():
    waiting = WorkflowTool(Workflow("approval", store=MemoryRunStore()).then(askManager))
    assert waiting.toolParameters()["required"] == ["input"]
    answer = waiting.run(ToolCall("1", "run_approval", {"input": "1042"}))
    assert answer.isError and "TypeError" in answer.content      # askManager needs a dict: the failure is reported

    paused = Workflow("approval", store=MemoryRunStore()).map(lambda data: {"order": data}).then(askManager).asTool()
    told = paused.run(ToolCall("1", "run_approval", {"input": "1042"}), {"user": "ada"})
    assert not told.isError and "NOT finished" in told.content and paused.runs[0].id in told.content
    assert paused.runs[0].context == {"user": "ada"}


# make:workflow ------------------------------------------------------------------------------------

def test_make_workflow_writes_a_workflow_that_runs_and_resumes(tmp_path, monkeypatch):
    pytest.importorskip("venom_console")
    import io

    from venom_console import Application as ConsoleApplication
    from venom_console.output import Output

    from venom_ai.commands import MakeWorkflowCommand

    monkeypatch.chdir(tmp_path)
    app = ConsoleApplication("Test", "0", Output(io.StringIO(), io.StringIO(), color=False))
    app._discovered = True
    app.add(MakeWorkflowCommand)
    assert app.run(["make:workflow", "Refund"]) == 0
    source = (tmp_path / "app/Ai/Workflows/RefundWorkflow.py").read_text()
    assert "class RefundWorkflow(Workflow):" in source and "->" not in source
    assert app.run(["make:workflow", "Refund"]) == 1

    scope = {}
    exec(compile(source, "RefundWorkflow.py", "exec"), scope)
    workflow = scope["RefundWorkflow"](store=MemoryRunStore())
    run = workflow.start({"order": "1042"})
    assert run.suspended and run.suspendPayload["question"] == "Is this right?"
    finished = workflow.resume(run.id, True)
    assert finished.succeeded and finished.output["approved"] is True and finished.state == {"processed": True}


def test_suspend_is_typed_as_never_returning_so_guards_narrow():
    from typing import NoReturn

    from venom_ai.workflows import StepContext

    assert StepContext.suspend.__annotations__["return"] in ("NoReturn", NoReturn)
