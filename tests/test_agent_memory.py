"""Memory on agents: the token budget, history processors, working memory and semantic recall."""
from dataclasses import dataclass

import pytest

from venom_ai import (
    Agent,
    Ai,
    MemoryStore,
    MemoryVectorStore,
    Message,
    ProviderError,
    SemanticRecall,
    StrayRequest,
    TokenLimit,
    ToolCall,
    ToolCallFilter,
    ToolResult,
    WorkingMemory,
    tool,
)
from venom_ai.agent_memory import messageTokens


@tool
def orderStatus(orderNumber: str) -> dict:
    """Look up where an order is."""
    return {"order": orderNumber, "status": "shipped"}


def sentTexts(request):
    return [message.text for message in request.messages if message.text]


# The token budget -------------------------------------------------------------------------------

def test_a_token_limit_keeps_the_newest_turns_that_fit():
    history = [Message.user("a" * 400), Message.assistant("b" * 400), Message.user("c" * 40), Message.assistant("d" * 40)]
    turn = [Message.user("What now?")]
    kept = TokenLimit(100).process(history, turn)
    assert [message.text for message in kept] == ["c" * 40, "d" * 40]
    assert TokenLimit(5).process(history, turn) == []
    assert TokenLimit(10_000).process(history, turn) == history


def test_a_token_limit_never_cuts_between_a_tool_call_and_its_result():
    call = ToolCall("1", "orderStatus", {"orderNumber": "7"})
    history = [Message.user("Where is 7?"), Message.assistant("", [call]),
               Message.tool([ToolResult("1", "orderStatus", "x" * 2000)]), Message.assistant("It shipped."),
               Message.user("Thanks"), Message.assistant("Welcome.")]
    kept = TokenLimit(60).process(history, [Message.user("Bye")])
    assert [message.role for message in kept] == ["user", "assistant"]


def test_the_agent_sends_no_more_than_max_history_tokens_and_stores_everything():
    fake = Ai.fake(["First answer.", "Second answer.", "Third answer."])
    store = MemoryStore()
    agent = Ai.agent("Be brief.", maxHistoryTokens=40).conversation("budget", store)
    agent.prompt("x" * 200)
    agent.prompt("Short question.")
    agent.prompt("y" * 400)
    # The message being answered always goes, whatever its size
    assert sentTexts(fake.requests[2])[-1] == "y" * 400
    assert "x" * 200 not in sentTexts(fake.requests[2])
    assert len([message for message in store.load("budget") if message.role in ("user", "assistant")]) == 6


def test_tool_calls_of_earlier_turns_can_be_left_out():
    fake = Ai.fake([ToolCall("1", "orderStatus", {"orderNumber": "7"}), "Order 7 shipped.", "You are welcome."])
    agent = Ai.agent("Help.", tools=[orderStatus], historyProcessors=[ToolCallFilter()]).conversation("filter", MemoryStore())
    agent.prompt("Where is order 7?")
    agent.prompt("Thanks")
    roles = [message.role for message in fake.requests[2].messages]
    assert roles == ["user", "assistant", "user"]
    # This turn's own tool calls always reach the model
    assert [message.role for message in fake.requests[1].messages] == ["user", "assistant", "tool"]


def test_a_tool_call_filter_can_name_the_tools_to_leave_out():
    call = ToolCall("1", "orderStatus", {"orderNumber": "7"})
    history = [Message.user("Where?"), Message.assistant("", [call]), Message.tool([ToolResult("1", "orderStatus", "{}")])]
    assert ToolCallFilter(exclude=["somethingElse"]).process(history, []) == history
    assert [message.role for message in ToolCallFilter(exclude=["orderStatus"]).process(history, [])] == ["user"]


def test_a_history_processor_may_be_a_plain_function():
    fake = Ai.fake(["One.", "Two."])
    seen = []

    def onlyQuestions(history, turn):
        seen.append(len(turn))
        return [message for message in history if message.role == "user"]

    agent = Ai.agent("Help.", historyProcessors=[onlyQuestions]).conversation("plain", MemoryStore())
    agent.prompt("First?")
    agent.prompt("Second?")
    assert sentTexts(fake.requests[1]) == ["First?", "Second?"] and seen == [1, 1]


def test_message_tokens_count_tool_calls_results_and_images():
    plain = messageTokens(Message.user("abcd" * 10))
    assert plain == 14
    withResult = messageTokens(Message.tool([ToolResult("1", "orderStatus", "abcd" * 100)]))
    assert withResult > 100


# Working memory ---------------------------------------------------------------------------------

class ProfileAgent(Agent):
    instructions = "You are a helpful assistant."
    workingMemory = WorkingMemory(template="# Customer\n- Name:\n- Plan:")


def test_the_template_is_in_the_instructions_and_the_agent_gets_a_tool():
    fake = Ai.fake(["Hello."])
    ProfileAgent().forUser(42).prompt("Hi")
    request = fake.requests[0]
    assert request.instructions.startswith("You are a helpful assistant.")
    assert "<working_memory>\n# Customer\n- Name:\n- Plan:\n</working_memory>" in request.instructions
    assert [tool.toolName() for tool in request.tools] == ["updateWorkingMemory"]


def test_the_agent_updates_its_note_and_reads_it_in_the_next_conversation():
    note = "# Customer\n- Name: Ada\n- Plan: Pro"
    fake = Ai.fake([ToolCall("1", "updateWorkingMemory", {"memory": note}), "Nice to meet you, Ada.", "Hello again."])
    ProfileAgent().forUser(42).conversation("first").prompt("I am Ada, on the Pro plan.")
    fake.assertToolResult("updateWorkingMemory", containing="Saved")
    ProfileAgent().forUser(42).conversation("second").prompt("Hi")
    assert f"<working_memory>\n{note}\n</working_memory>" in fake.requests[2].instructions
    assert ProfileAgent().forUser(42).readWorkingMemory() == note
    # Another user has a note of their own
    assert ProfileAgent().forUser(43).readWorkingMemory() == ""


def test_the_user_comes_from_the_context_or_a_model():
    class User:
        def __init__(this, id):
            this.id = id

    ProfileAgent().using(user={"id": 7}).writeWorkingMemory("Seven")
    assert ProfileAgent().forUser(User(7)).readWorkingMemory() == "Seven"
    assert ProfileAgent().using(user=User(7)).memoryOwner() == "7"


def test_without_a_user_there_is_no_note_and_no_tool():
    fake = Ai.fake(["Hello."])
    ProfileAgent().prompt("Hi")
    assert "<working_memory>" not in fake.requests[0].instructions and fake.requests[0].tools == []
    with pytest.raises(ValueError, match="who the user is"):
        ProfileAgent().writeWorkingMemory("Nothing to file it under")


def test_working_memory_can_be_kept_per_conversation_and_is_forgotten_with_it():
    class NotesAgent(Agent):
        workingMemory = WorkingMemory(template="Goal:", scope="conversation")

    agent = NotesAgent().conversation("trip")
    agent.writeWorkingMemory("Goal: book a flight to Accra")
    assert NotesAgent().conversation("trip").readWorkingMemory() == "Goal: book a flight to Accra"
    assert NotesAgent().conversation("other").readWorkingMemory() == ""
    agent.forget()
    assert NotesAgent().conversation("trip").readWorkingMemory() == ""


@dataclass
class CustomerProfile:
    name: str
    plan: str
    city: str


class StructuredAgent(Agent):
    workingMemory = WorkingMemory(schema=CustomerProfile)


def test_a_schema_note_is_merged_field_by_field_and_null_clears_a_field():
    fake = Ai.fake([ToolCall("1", "updateWorkingMemory", {"memory": {"name": "Ada", "plan": "Pro"}}), "Noted.",
                    ToolCall("2", "updateWorkingMemory", {"memory": {"plan": None, "city": "Lagos"}}), "Noted again."])
    agent = StructuredAgent().forUser(1)
    agent.prompt("I am Ada on Pro.")
    agent.prompt("I left Pro. I live in Lagos.")
    assert agent.readWorkingMemory() == {"name": "Ada", "city": "Lagos"}
    parameters = fake.requests[0].tools[0].toolParameters()["properties"]["memory"]
    # Every field may be left out or cleared, so one can be updated at a time
    assert "required" not in parameters
    assert parameters["properties"]["plan"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert '{"name": "Ada", "plan": "Pro"}' in fake.requests[2].instructions


def test_working_memory_settings_are_checked():
    with pytest.raises(ValueError, match="not both"):
        WorkingMemory(template="x", schema=CustomerProfile)
    with pytest.raises(ValueError, match="scope"):
        WorkingMemory(scope="team")
    with pytest.raises(ValueError, match="working memory"):
        Ai.agent("No memory here.").readWorkingMemory()
    with pytest.raises(ValueError, match="may not start"):
        ProfileAgent().conversation("working-memory.user.1")


def test_two_notes_for_one_user_are_kept_apart_by_name():
    class BillingAgent(Agent):
        workingMemory = WorkingMemory(name="billing")

    BillingAgent().forUser(5).writeWorkingMemory("Billing note")
    ProfileAgent().forUser(5).writeWorkingMemory("Profile note")
    assert BillingAgent().forUser(5).readWorkingMemory() == "Billing note"
    assert ProfileAgent().forUser(5).readWorkingMemory() == "Profile note"
    ProfileAgent().forUser(5).forgetWorkingMemory()
    assert ProfileAgent().forUser(5).readWorkingMemory() == "" and BillingAgent().forUser(5).readWorkingMemory() == "Billing note"


# Semantic recall --------------------------------------------------------------------------------

CHATTER = [
    "My dog is called Biscuit and he loves the beach.",
    "What a lovely name.",
    "I am planning a trip to Lisbon in May.",
    "Lisbon is beautiful in May.",
    "Can you suggest a good book?",
    "Try a novel you have not read.",
]


def recallingAgent(vectors, scope="conversation", messageRange=0, topK=1):
    return Ai.agent("Help.", maxHistory=2, semanticRecall=SemanticRecall(topK=topK, messageRange=messageRange, scope=scope,
                                                                       store=vectors))


def talk(agent, fake, lines):
    for line in lines[0::2]:
        agent.prompt(line)


def test_older_messages_about_the_same_thing_come_back_into_view():
    Ai.fakeEmbeddings()
    vectors = MemoryVectorStore()
    fake = Ai.fake(CHATTER[1::2] + ["Biscuit will love it."])
    agent = recallingAgent(vectors).conversation("dog")
    talk(agent, fake, CHATTER)
    agent.prompt("Is the beach near Lisbon good for my dog Biscuit?")
    instructions = fake.requests[-1].instructions
    assert "<recalled_messages>" in instructions
    assert "user: My dog is called Biscuit and he loves the beach." in instructions
    # topK is 1: only the closest older message comes back
    assert "Lisbon is beautiful" not in instructions and "Try a novel" not in instructions
    assert vectors.describeIndex("ai_messages")["count"] == 8


def test_the_message_range_brings_the_neighbours_along():
    Ai.fakeEmbeddings()
    fake = Ai.fake(CHATTER[1::2] + ["Sure."])
    agent = recallingAgent(MemoryVectorStore(), messageRange=1).conversation("range")
    talk(agent, fake, CHATTER)
    agent.prompt("Tell me about Biscuit the dog at the beach")
    instructions = fake.requests[-1].instructions
    assert "user: My dog is called Biscuit" in instructions and "assistant: What a lovely name." in instructions


def test_nothing_is_recalled_while_the_whole_conversation_is_still_sent():
    fake = Ai.fake(["One.", "Two."])
    embeddings = Ai.fakeEmbeddings()
    agent = Ai.agent("Help.", semanticRecall=SemanticRecall(store=MemoryVectorStore())).conversation("short")
    agent.prompt("Hello")
    agent.prompt("Hello again")
    assert "<recalled_messages>" not in fake.requests[1].instructions
    # Each message is embedded once, however often the conversation is saved
    embeddings.assertEmbeddedCount(4)


def test_recall_across_conversations_for_the_same_user():
    Ai.fakeEmbeddings()
    vectors = MemoryVectorStore()
    fake = Ai.fake(["Noted.", "Biscuit sounds fun.", "Other user answer."])
    recallingAgent(vectors, scope="user").forUser(9).conversation("monday").prompt("My dog Biscuit loves the beach.")
    recallingAgent(vectors, scope="user").forUser(9).conversation("tuesday").prompt("Which beach should Biscuit visit?")
    assert "From another conversation with this user:" in fake.requests[1].instructions
    assert "My dog Biscuit loves the beach." in fake.requests[1].instructions
    recallingAgent(vectors, scope="user").forUser(10).conversation("wednesday").prompt("Which beach should Biscuit visit?")
    assert "<recalled_messages>" not in fake.requests[2].instructions


def test_forgetting_a_conversation_removes_its_vectors():
    Ai.fakeEmbeddings()
    vectors = MemoryVectorStore()
    Ai.fake(["Fine."])
    agent = recallingAgent(vectors).conversation("gone")
    agent.prompt("Remember this")
    assert vectors.describeIndex("ai_messages")["count"] == 2
    agent.forget()
    assert vectors.describeIndex("ai_messages")["count"] == 0


def test_an_embedding_failure_does_not_lose_the_answer():
    failures = []
    Ai.listen(lambda name, details: failures.append(name) if name == "recall_failed" else None)
    embeddings = Ai.fakeEmbeddings(vectors=lambda text: (_ for _ in ()).throw(ProviderError("embeddings are down")))
    Ai.fake(["Still answered."])
    store = MemoryStore()
    response = recallingAgent(MemoryVectorStore()).conversation("down", store).prompt("Hello")
    assert response.text == "Still answered." and failures == ["recall_failed"]
    assert embeddings.calls == 1 and len(store.load("down")) == 2


def test_recall_without_the_fake_embedder_is_a_stray_request():
    Ai.fake(["Hi."])
    with pytest.raises(StrayRequest):
        Ai.agent("Help.", semanticRecall=SemanticRecall(store=MemoryVectorStore())).conversation("stray").prompt("Hello")
