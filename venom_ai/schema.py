"""JSON Schema, from Python types and back.

Providers describe a tool's arguments and a structured answer with JSON Schema. Developers
should not have to write it by hand, so it is built here from type hints, dataclasses and
plain dicts, and answers are checked against it before any code trusts them.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import types
import typing
from typing import Any


def schemaFor(annotation: Any) -> dict[str, Any]:
    """The JSON Schema of one Python type: str, int, list[str], Literal['a', 'b'], an Enum, a
    dataclass, a TypedDict, or a dict that is already a schema."""
    if isinstance(annotation, dict):
        return annotation
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if annotation is str:
        return {"type": "string"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is type(None):
        return {"type": "null"}
    if annotation in (list, tuple, set):
        return {"type": "array"}
    if annotation is dict:
        return {"type": "object"}
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return {"enum": [member.value for member in annotation]}
    if dataclasses.is_dataclass(annotation):
        return _dataclassSchema(annotation)
    if typing.is_typeddict(annotation):
        return _typedDictSchema(annotation)

    origin = typing.get_origin(annotation)
    arguments = typing.get_args(annotation)
    if origin is typing.Annotated:
        described = schemaFor(arguments[0])
        note = next((extra for extra in arguments[1:] if isinstance(extra, str)), None)
        return {**described, "description": note} if note else described
    if origin is typing.Literal:
        return {"enum": list(arguments)}
    if origin in (list, tuple, set, frozenset, typing.Sequence) or (isinstance(origin, type) and issubclass(origin, (list, tuple, set))):
        items = schemaFor(arguments[0]) if arguments else {}
        return {"type": "array", "items": items} if items else {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    if origin in (typing.Union, types.UnionType):
        choices = [schemaFor(argument) for argument in arguments]
        return choices[0] if len(choices) == 1 else {"anyOf": choices}
    return {}


def _objectSchema(fields: dict[str, Any], required: list[str], descriptions: dict[str, str] | None = None) -> dict[str, Any]:
    properties = {}
    for name, annotation in fields.items():
        described = dict(schemaFor(annotation))
        if descriptions and name in descriptions and "description" not in described:
            described["description"] = descriptions[name]
        properties[name] = described
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _dataclassSchema(dataclass: Any) -> dict[str, Any]:
    hints = typing.get_type_hints(dataclass, include_extras=True)
    fields = dataclasses.fields(dataclass)
    required = [field.name for field in fields
                if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING]
    return _objectSchema({field.name: hints.get(field.name, Any) for field in fields}, required)


def _typedDictSchema(typedDict: Any) -> dict[str, Any]:
    hints = typing.get_type_hints(typedDict, include_extras=True)
    required = [name for name in hints if name in getattr(typedDict, "__required_keys__", hints)]
    return _objectSchema(hints, required)


def schemaForFunction(function: Any) -> dict[str, Any]:
    """The arguments of a function as one object schema. A parameter with a default is optional.
    A line like `city: The city to look up` in the docstring describes that parameter. Its type
    comes from a type hint when there is one, else from the docstring (`city (text): ...`), else
    from its default value."""
    signature = inspect.signature(function)
    try:
        hints = typing.get_type_hints(function, include_extras=True)
    except Exception:  # noqa: BLE001  (a hint that cannot be resolved is treated as "anything")
        hints = {}
    descriptions = parameterDescriptions(inspect.getdoc(function) or "")
    wordTypes = parameterTypes(inspect.getdoc(function) or "")
    fields: dict[str, Any] = {}
    required: list[str] = []
    for name, parameter in signature.parameters.items():
        if name in ("this", "self", "cls", "context") or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        annotation = hints.get(name, parameter.annotation)
        if annotation is inspect.Parameter.empty:
            # No type hint: take the type from the docstring, or from the default value
            annotation = wordTypes.get(name) or _schemaOfDefault(parameter.default)
        fields[name] = annotation
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
    return _objectSchema(fields, required, descriptions)


# The plain words a docstring may use for a type, as in `days (whole number): How many days`
_TYPE_WORDS = {
    "string": ("text", "string", "str", "word", "words"),
    "integer": ("whole number", "integer", "int"),
    "number": ("number", "decimal", "float"),
    "boolean": ("yes/no", "yes or no", "true/false", "true or false", "boolean", "bool"),
    "array": ("list", "array"),
    "object": ("object", "dict", "dictionary"),
}


def schemaOfWords(words: str) -> dict[str, Any]:
    """The schema a plain description of a type stands for: 'text', 'whole number', 'yes/no',
    'list of text', 'one of small, medium, large'. Words that are not understood mean "anything"."""
    words = " ".join(words.lower().split())
    if words.startswith("one of "):
        return {"enum": [choice.strip().strip("'\"") for choice in words[7:].replace(" or ", ",").split(",") if choice.strip()]}
    for prefix in ("list of ", "array of "):
        if words.startswith(prefix):
            inside = words[len(prefix):]
            # 'list of whole numbers' means the same as 'list of whole number'
            items = schemaOfWords(inside) or schemaOfWords(inside.removesuffix("s"))
            return {"type": "array", "items": items} if items else {"type": "array"}
    for jsonType, names in _TYPE_WORDS.items():
        if words in names:
            return {"type": jsonType}
    return {}


def _schemaOfDefault(default: Any) -> dict[str, Any]:
    """An argument written `limit=5` takes whole numbers; `name='x'` takes text."""
    for pythonType, jsonType in ((bool, "boolean"), (int, "integer"), (float, "number"), (str, "string"), (list, "array"), (dict, "object")):
        if isinstance(default, pythonType):
            return {"type": jsonType}
    return {}


def parameterTypes(docstring: str) -> dict[str, dict[str, Any]]:
    """The types named in brackets in a docstring: `city (text): The city to look up`."""
    named: dict[str, dict[str, Any]] = {}
    for line in docstring.splitlines()[1:]:
        head, separator, _text = line.strip().lstrip("-* ").partition(":")
        name, bracket, words = head.partition("(")
        if separator and bracket and name.strip().isidentifier() and words.rstrip().endswith(")"):
            described = schemaOfWords(words.rstrip()[:-1])
            if described:
                named[name.strip()] = described
    return named


def parameterDescriptions(docstring: str) -> dict[str, str]:
    """`name: what it is` lines of a docstring, after its first paragraph."""
    described: dict[str, str] = {}
    for line in docstring.splitlines()[1:]:
        name, separator, text = line.strip().lstrip("-* ").partition(":")
        name = name.split("(")[0].strip()
        if separator and name.isidentifier() and text.strip():
            described[name] = text.strip()
    return described


def summaryOf(docstring: str) -> str:
    """The first paragraph of a docstring, on one line."""
    paragraph = (docstring or "").strip().split("\n\n")[0]
    return " ".join(line.strip() for line in paragraph.splitlines()).strip()


def validate(value: Any, schema: dict[str, Any], path: str = "") -> list[str]:
    """Every way value fails schema, in plain words. An empty list means it fits. Covers what
    tools and structured answers use: types, required keys, enums, arrays, nested objects."""
    where = path or "the value"
    if not schema:
        return []
    if "anyOf" in schema:
        if any(not validate(value, choice, path) for choice in schema["anyOf"]):
            return []
        return [f"{where} does not match any of the allowed shapes."]
    if "enum" in schema and value not in schema["enum"]:
        return [f"{where} must be one of {schema['enum']!r}, got {value!r}."]

    expected = schema.get("type")
    if isinstance(expected, list):
        if not any(_isType(value, one) for one in expected):
            return [f"{where} must be one of the types {expected!r}, got {_typeName(value)}."]
    elif expected and not _isType(value, expected):
        return [f"{where} must be {_withArticle(expected)}, got {_typeName(value)}."]

    problems: list[str] = []
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                problems.append(f"{_child(path, name)} is required.")
        for name, item in value.items():
            if name in properties:
                problems.extend(validate(item, properties[name], _child(path, name)))
            elif schema.get("additionalProperties") is False:
                problems.append(f"{_child(path, name)} is not an allowed key.")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            problems.extend(validate(item, schema["items"], f"{path}[{index}]"))
    return problems


def _child(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _isType(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _typeName(value: Any) -> str:
    if value is None:
        return "null"
    return {bool: "a boolean", int: "an integer", float: "a number", str: "a string", list: "an array",
            dict: "an object"}.get(type(value), type(value).__name__)


def _withArticle(typeName: str) -> str:
    return f"an {typeName}" if typeName[0] in "aeio" else f"a {typeName}"


def coerce(value: Any, annotation: Any) -> Any:
    """Turn a checked answer into the type the developer asked for: a dataclass is built from
    its dict, an Enum from its value. Anything else comes back as it is."""
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type) and isinstance(value, dict):
        hints = typing.get_type_hints(annotation)
        return annotation(**{name: coerce(item, hints.get(name, Any)) for name, item in value.items()})
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return annotation(value)
    if typing.get_origin(annotation) in (list, tuple, set) and isinstance(value, list):
        arguments = typing.get_args(annotation)
        return [coerce(item, arguments[0]) for item in value] if arguments else value
    return value
