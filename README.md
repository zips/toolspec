# toolspec

[![CI](https://github.com/zips/toolspec/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/toolspec/actions/workflows/ci.yml)

Turn a typed Python function into an LLM tool definition.

Function calling needs a JSON Schema for every tool you give the model. Written by hand, those schemas are tedious and drift from the code they describe. toolspec builds them from what the function already says: its signature, its type hints and its docstring. It also checks the arguments the model sends back and calls the function for you. Python, standard library only, one file.

```python
from typing import Literal
from toolspec import tool, invoke

def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """Look up the current weather.

    Args:
        city: City name, for example "Lisbon".
        unit: Temperature unit.
    """
    return f"18 degrees in {city}"

tool(get_weather)
```

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "Look up the current weather.",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {"type": "string", "description": "City name, for example \"Lisbon\"."},
        "unit": {"type": "string", "enum": ["c", "f"], "description": "Temperature unit.", "default": "c"}
      },
      "required": ["city"],
      "additionalProperties": false
    }
  }
}
```

## Install

```bash
pip install git+https://github.com/zips/toolspec
```

Or copy `src/toolspec.py` into your project. It has no dependencies.

## Use

```python
tools = [tool(get_weather), tool(search_orders)]            # OpenAI-style, also used by most compatible APIs
tools = [tool(get_weather, style="anthropic")]              # Anthropic-style: name, description, input_schema

# When the model asks for a tool call:
result = invoke(get_weather, call_arguments)                # JSON text or a dict
```

`invoke` raises `toolspec.ToolError` when the model's arguments do not fit, with a message written to be sent straight back to the model:

```
unknown argument(s) for get_weather: town. Allowed: city, unit
```

`schema(fn)` returns only the parameter schema, if you need to build the wrapper yourself.

## What it understands

| Python | JSON Schema |
| --- | --- |
| `str`, `int`, `float`, `bool` | `string`, `integer`, `number`, `boolean` |
| `list[T]`, `set[T]`, `tuple[T, ...]` | `array` with `items` |
| `tuple[A, B]` | fixed-length `array` |
| `dict[str, T]` | `object` with `additionalProperties` |
| `Optional[T]`, `T \| None` | `anyOf` with `null` |
| `A \| B` | `anyOf` |
| `Literal["a", "b"]`, `Enum` classes | `enum` |
| dataclasses, `TypedDict` | nested `object` with its own required fields |
| `Annotated[T, "text"]` | `T` with that description |
| A parameter with a default | not required; the default is included |

Descriptions come from the docstring: the summary becomes the tool description, and an `Args:` section (Google style) or `:param name:` lines (reST style) become the parameter descriptions.

`invoke` converts the decoded JSON back into what the function expects: enum values into enum members, objects into dataclasses, arrays into sets and tuples.

## It refuses to guess

A vague schema makes a model call tools badly, so these raise an error instead of producing one:

- A parameter with no type hint.
- `*args` or `**kwargs`.
- A type JSON cannot express, such as `complex` or `dict[int, str]`.
- A function with no docstring: the description is how the model decides when to call the tool.

## Limits

- It builds definitions and runs calls. It does not talk to any model API.
- `invoke` checks that required arguments are present and no unknown ones are sent, and converts enums and dataclasses. It does not validate every value against the schema, so a string sent for an `int` reaches your function as a string.
- NumPy-style docstrings (underlined section headers) are not parsed for parameter descriptions.
- Pydantic models are not supported as parameter types; use dataclasses or `TypedDict`.
- Async functions get a schema like any other, but `invoke` returns the coroutine for you to await.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
