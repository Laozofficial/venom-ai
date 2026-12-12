import enum
from dataclasses import dataclass, field
from typing import Annotated, Literal, Optional, TypedDict

from venom_ai import FileStore, Message, Tool, ToolCall, ToolResult, tool
from venom_ai.schema import schemaFor, schemaForFunction, validate
from venom_ai.tools import asText, asTool


class Size(enum.Enum):
    SMALL = "small"
    LARGE = "large"


@dataclass
class Address:
    city: str
    postcode: str | None = None


@dataclass
class Order:
    id: int
    size: Size
    address: Address
    tags: list[str] = field(default_factory=list)


class Point(TypedDict):
    x: float
    y: float


def test_types_become_json_schema():
    assert schemaFor(str) == {"type": "string"} and schemaFor(list[int]) == {"type": "array", "items": {"type": "integer"}}
    assert schemaFor(Literal["a", "b"]) == {"enum": ["a", "b"]} and schemaFor(Size) == {"enum": ["small", "large"]}
    assert schemaFor(Optional[str]) == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert schemaFor(Annotated[int, "How many"]) == {"type": "integer", "description": "How many"}
    assert schemaFor(Point) == {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                                "required": ["x", "y"], "additionalProperties": False}
    order = schemaFor(Order)
    assert order["required"] == ["id", "size", "address"]
    assert order["properties"]["address"]["properties"]["city"] == {"type": "string"}
    assert schemaFor({"type": "object"}) == {"type": "object"}


def test_a_function_signature_becomes_the_tool_schema():
    def search(query: str, limit: int = 10, exact: bool = False):
        """Search the catalogue.

        query: What to look for.
        limit: How many results at most.
        """

    schema = schemaForFunction(search)
    assert schema["required"] == ["query"]
    assert schema["properties"]["limit"] == {"type": "integer", "description": "How many results at most."}
    assert schema["properties"]["exact"] == {"type": "boolean"}


def test_validation_says_what_is_wrong_in_words():
    schema = schemaFor(Order)
    assert validate({"id": 1, "size": "small", "address": {"city": "Lagos"}}, schema) == []
    problems = validate({"id": "1", "size": "huge", "address": {"postcode": 5}, "tags": ["a", 2], "extra": True}, schema)
    assert "id must be an integer, got a string." in problems
    assert any(problem.startswith("size must be one of") for problem in problems)
    assert "address.city is required." in problems and "tags[1] must be a string, got an integer." in problems
    assert "extra is not an allowed key." in problems
    assert validate(True, {"type": "integer"}) == ["the value must be an integer, got a boolean."]


def test_tool_names_descriptions_and_results():
    class LookUpCustomer(Tool):
        """Find a customer by email."""

        def handle(this, email: str) -> dict:
            return {"email": email}

    made = asTool(LookUpCustomer)
    assert made.toolName() == "look_up_customer" and made.toolDescription() == "Find a customer by email."
    assert made.run(ToolCall("1", "look_up_customer", {"email": "a@b.c"})) == ToolResult("1", "look_up_customer", '{"email": "a@b.c"}')

    @tool(name="add", description="Add two numbers.")
    def addNumbers(a: int, b: int) -> int:
        return a + b

    assert addNumbers.toolName() == "add" and addNumbers(2, 3) == 5
    assert addNumbers.run(ToolCall("1", "add", {"a": 2, "b": 3})).content == "5"

    class Record:
        def toDict(this):
            return {"id": 7}

    assert asText(None) == "Done." and asText("plain") == "plain" and asText([Record()]) == '[{"id": 7}]'


def test_the_file_store_keeps_conversations_and_ignores_unsafe_ids(tmp_path):
    store = FileStore(tmp_path / "ai")
    messages = [Message.user("Hi"), Message.assistant("Hello", [ToolCall("1", "t", {"a": 1})]), Message.tool([ToolResult("1", "t", "ok")])]
    store.save("../../etc/passwd", messages, "SupportAgent")
    assert [path.name for path in (tmp_path / "ai").iterdir()] == [".._.._etc_passwd.json"]
    assert store.load("../../etc/passwd") == messages
    store.forget("../../etc/passwd")
    assert store.load("../../etc/passwd") == [] and store.load("never-saved") == []


def test_the_database_store_keeps_conversations_in_a_table():
    import pytest

    venomorm = pytest.importorskip("venomorm")
    from venom_ai import DatabaseStore

    venomorm.DB._connections.clear()
    venomorm.DB.configure({"default": "sqlite", "connections": {"sqlite": {"driver": "sqlite", "database": ":memory:"}}})
    try:
        with venomorm.Schema.create("ai_conversations") as table:
            table.string("id").primary()
            table.string("agent").nullable().index()
            table.longText("messages")
            table.integer("updated_at").index()
        store = DatabaseStore()
        messages = [Message.user("Hi"), Message.assistant("Hello", [ToolCall("1", "t", {"a": 1})]), Message.tool([ToolResult("1", "t", "ok")])]
        assert store.load("abc") == []
        store.save("abc", messages[:1], "SupportAgent")
        store.save("abc", messages, "SupportAgent")
        assert store.load("abc") == messages
        assert venomorm.DB.table("ai_conversations").count() == 1
        store.forget("abc")
        assert store.load("abc") == []
    finally:
        for connection in list(venomorm.DB._connections.values()):
            connection.disconnect()
        venomorm.DB._connections.clear()


def test_a_tool_without_type_hints_takes_its_types_from_the_docstring_and_defaults():
    from venom_ai.schema import schemaForFunction, schemaOfWords

    def weather(city, days=3, metric=True, tags=None, size=None, anything=None):
        """Look the weather up.

        city (text): The city to look up.
        tags (list of text): Labels to attach.
        size (one of small, medium or large): How much detail.
        days: How many days ahead.
        """

    fields = schemaForFunction(weather)
    assert fields["required"] == ["city"]
    assert fields["properties"] == {
        "city": {"type": "string", "description": "The city to look up."},
        "days": {"type": "integer", "description": "How many days ahead."},
        "metric": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}, "description": "Labels to attach."},
        "size": {"enum": ["small", "medium", "large"], "description": "How much detail."},
        "anything": {},
    }
    assert schemaOfWords("whole number") == {"type": "integer"} and schemaOfWords("yes/no") == {"type": "boolean"}
    assert schemaOfWords("list of whole numbers") == {"type": "array", "items": {"type": "integer"}}
    assert schemaOfWords("something else") == {}


def test_a_type_hint_wins_over_the_words_in_the_docstring():
    from venom_ai.schema import schemaForFunction

    def count(total: int):
        """Count.

        total (text): The total.
        """

    assert schemaForFunction(count)["properties"]["total"]["type"] == "integer"
