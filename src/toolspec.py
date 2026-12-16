"""toolspec: turn a typed Python function into an LLM tool definition.

Function calling needs a JSON Schema for every tool. Writing those by hand
is tedious and they drift from the code. toolspec builds the schema from the
function's own signature, type hints and docstring.

    from toolspec import tool, invoke

    def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
        '''Look up the current weather.

        Args:
            city: City name, for example "Lisbon".
            unit: Temperature unit.
        '''

    tool(get_weather)                      # OpenAI-style definition
    tool(get_weather, style="anthropic")   # Anthropic-style definition
    invoke(get_weather, '{"city": "Lisbon"}')   # check the model's arguments, then call

Standard library only.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import json
import re
import types
import typing
from typing import Any, Callable

__version__ = "0.1.0"

_SIMPLE = {str: "string", int: "integer", float: "number", bool: "boolean"}


class ToolError(ValueError):
    """The model's arguments do not fit the function."""


def _type_schema(hint: Any, where: str) -> dict:
    """The JSON Schema for one type hint."""
    if hint is Any:
        return {}
    if hint in _SIMPLE:
        return {"type": _SIMPLE[hint]}
    if hint is type(None):
        return {"type": "null"}
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is typing.Annotated:
        schema = _type_schema(args[0], where)
        notes = [note for note in args[1:] if isinstance(note, str)]
        return {**schema, "description": notes[0]} if notes else schema
    if origin is typing.Literal:
        kinds = {_SIMPLE.get(type(value)) for value in args}
        if None in kinds:
            raise TypeError(f"{where}: Literal values must be str, int, float or bool")
        return {"type": kinds.pop(), "enum": list(args)} if len(kinds) == 1 else {"enum": list(args)}
    if origin in (typing.Union, types.UnionType):
        options = [_type_schema(arg, where) for arg in args if arg is not type(None)]
        if len(options) == 1:
            return options[0] if len(args) == 1 else {"anyOf": [options[0], {"type": "null"}]}
        return {"anyOf": options + ([{"type": "null"}] if type(None) in args else [])}
    if hint in (list, set, frozenset, tuple) or origin in (list, set, frozenset, tuple):
        if origin is tuple and args and args[-1] is not Ellipsis:
            return {"type": "array", "prefixItems": [_type_schema(a, where) for a in args], "minItems": len(args), "maxItems": len(args)}
        items = _type_schema(args[0], where) if args else {}
        return {"type": "array", "items": items} if items else {"type": "array"}
    if hint is dict or origin is dict:
        if args and args[0] is not str:
            raise TypeError(f"{where}: JSON object keys are strings, so use dict[str, ...]")
        values = _type_schema(args[1], where) if args else {}
        return {"type": "object", "additionalProperties": values} if values else {"type": "object"}
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        values = [member.value for member in hint]
        kinds = {_SIMPLE.get(type(value)) for value in values}
        return {"type": kinds.pop(), "enum": values} if len(kinds) == 1 and None not in kinds else {"enum": values}
    if dataclasses.is_dataclass(hint) and isinstance(hint, type):
        hints = typing.get_type_hints(hint, include_extras=True)
        fields = dataclasses.fields(hint)
        required = [f.name for f in fields if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
        return _object({f.name: _type_schema(hints[f.name], f"{where}.{f.name}") for f in fields}, required)
    if typing.is_typeddict(hint):
        hints = typing.get_type_hints(hint, include_extras=True)
        return _object({name: _type_schema(h, f"{where}.{name}") for name, h in hints.items()}, sorted(hint.__required_keys__, key=list(hints).index))
    raise TypeError(f"{where}: cannot describe the type {hint!r} as JSON Schema")


def _object(properties: dict, required: list[str]) -> dict:
    schema: dict = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    schema["additionalProperties"] = False
    return schema


def _docstring(fn: Callable) -> tuple[str, dict[str, str]]:
    """Split a docstring into the description and the per-parameter notes (Google or reST style)."""
    doc = inspect.getdoc(fn) or ""
    notes: dict[str, str] = {}
    for name, text in re.findall(r"^:param\s+(?:[\w\[\], .|]+\s+)?(\w+):\s*(.+)$", doc, re.M):
        notes[name] = text.strip()
    section = re.search(r"^(?:Args|Arguments|Parameters):\s*\n((?:[ \t]+.*\n?|\n)+)", doc, re.M)
    if section:
        current = None
        for line in section.group(1).splitlines():
            entry = re.match(r"^[ \t]+(\*{0,2}\w+)\s*(?:\([^)]*\))?:\s*(.*)$", line)
            if entry and (current is None or len(line) - len(line.lstrip()) <= indent):
                current, indent = entry.group(1).lstrip("*"), len(line) - len(line.lstrip())
                notes[current] = entry.group(2).strip()
            elif current and line.strip():
                notes[current] = f"{notes[current]} {line.strip()}".strip()
    summary = re.split(r"^(?:Args|Arguments|Parameters|Returns|Raises|Yields|Example|Examples):\s*$|^:param ", doc, maxsplit=1, flags=re.M)[0]
    return " ".join(summary.split()), notes


def schema(fn: Callable) -> dict:
    """The JSON Schema for the arguments of ``fn``."""
    hints = typing.get_type_hints(fn, include_extras=True)
    _, notes = _docstring(fn)
    properties: dict = {}
    required: list[str] = []
    for name, parameter in inspect.signature(fn).parameters.items():
        where = f"{fn.__name__}({name})"
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            raise TypeError(f"{where}: *args and **kwargs cannot be described to a model; name each parameter")
        if name not in hints:
            raise TypeError(f"{where}: add a type hint so the model knows what to send")
        entry = _type_schema(hints[name], where)
        if name in notes and "description" not in entry:
            entry = {**entry, "description": notes[name]}
        if parameter.default is parameter.empty:
            required.append(name)
        else:
            default = parameter.default.value if isinstance(parameter.default, enum.Enum) else parameter.default
            try:
                json.dumps(default)
                entry = {**entry, "default": default}
            except TypeError:
                pass  # a default that JSON cannot express is simply not advertised
        properties[name] = entry
    return _object(properties, required)


def tool(fn: Callable, style: str = "openai", name: str | None = None, description: str | None = None) -> dict:
    """The tool definition for ``fn`` in the shape a model API expects.

    ``style`` is "openai" (also accepted by most compatible APIs) or "anthropic".
    """
    summary, _ = _docstring(fn)
    title = name or fn.__name__
    about = description or summary
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", title):
        raise ValueError(f"tool name {title!r} must be 1 to 64 letters, digits, underscores or hyphens")
    if not about:
        raise ValueError(f"{title}: add a docstring; the description is how the model decides when to call the tool")
    if style == "openai":
        return {"type": "function", "function": {"name": title, "description": about, "parameters": schema(fn)}}
    if style == "anthropic":
        return {"name": title, "description": about, "input_schema": schema(fn)}
    raise ValueError(f'unknown style {style!r}; use "openai" or "anthropic"')


def _convert(value: Any, hint: Any) -> Any:
    """Turn decoded JSON into the Python type the function asked for, where the two differ."""
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is typing.Annotated:
        return _convert(value, args[0])
    if value is None:
        return None
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        return hint(value)
    if dataclasses.is_dataclass(hint) and isinstance(hint, type) and isinstance(value, dict):
        hints = typing.get_type_hints(hint, include_extras=True)
        return hint(**{key: _convert(item, hints[key]) for key, item in value.items() if key in hints})
    if origin in (typing.Union, types.UnionType):
        for option in args:
            if option is not type(None):
                try:
                    return _convert(value, option)
                except (ValueError, TypeError):
                    continue
        return value
    if isinstance(value, list) and (origin in (list, set, frozenset, tuple)):
        items = [_convert(item, args[0]) if args else item for item in value] if not (origin is tuple and args and args[-1] is not Ellipsis) else [_convert(item, a) for item, a in zip(value, args)]
        return origin(items)
    if isinstance(value, dict) and origin is dict and len(args) == 2:
        return {key: _convert(item, args[1]) for key, item in value.items()}
    return value


def invoke(fn: Callable, arguments: str | dict) -> Any:
    """Call ``fn`` with the arguments a model produced.

    ``arguments`` is the JSON text (or already-decoded object) from the tool
    call. Missing and unknown arguments raise ToolError with a message that
    can be sent back to the model so it can correct itself.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except ValueError as error:
            raise ToolError(f"the arguments are not valid JSON: {error}") from None
    if not isinstance(arguments, dict):
        raise ToolError("the arguments must be a JSON object")
    parameters = inspect.signature(fn).parameters
    unknown = sorted(set(arguments) - set(parameters))
    missing = [name for name, p in parameters.items() if p.default is p.empty and name not in arguments]
    if unknown:
        raise ToolError(f"unknown argument(s) for {fn.__name__}: {', '.join(unknown)}. Allowed: {', '.join(parameters)}")
    if missing:
        raise ToolError(f"missing required argument(s) for {fn.__name__}: {', '.join(missing)}")
    hints = typing.get_type_hints(fn, include_extras=True)
    try:
        converted = {name: _convert(value, hints.get(name, Any)) for name, value in arguments.items()}
    except (ValueError, TypeError) as error:
        raise ToolError(f"bad argument for {fn.__name__}: {error}") from None
    return fn(**converted)
