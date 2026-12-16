import dataclasses
import enum
from typing import Annotated, Any, Literal, Optional, TypedDict

import pytest

from toolspec import ToolError, invoke, schema, tool


class Unit(enum.Enum):
    C = "c"
    F = "f"


@dataclasses.dataclass
class Place:
    city: str
    country: str = "PT"


class Filters(TypedDict, total=False):
    max_price: float
    tags: list[str]


def get_weather(city: str, unit: Literal["c", "f"] = "c", days: int = 1) -> str:
    """Look up the weather forecast
    for a city.

    Args:
        city: City name, for example "Lisbon".
        unit: Temperature unit.
        days (int): How many days ahead,
            between 1 and 7.

    Returns:
        A short forecast.
    """
    return f"{city}:{unit}:{days}"


def test_schema_from_signature_and_docstring():
    assert schema(get_weather) == {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": 'City name, for example "Lisbon".'},
            "unit": {"type": "string", "enum": ["c", "f"], "description": "Temperature unit.", "default": "c"},
            "days": {"type": "integer", "description": "How many days ahead, between 1 and 7.", "default": 1},
        },
        "required": ["city"],
        "additionalProperties": False,
    }


def test_tool_definitions_in_both_styles():
    openai = tool(get_weather)
    assert openai["type"] == "function"
    assert openai["function"]["name"] == "get_weather"
    assert openai["function"]["description"] == "Look up the weather forecast for a city."
    assert openai["function"]["parameters"] == schema(get_weather)
    anthropic = tool(get_weather, style="anthropic", name="weather", description="Forecast.")
    assert anthropic == {"name": "weather", "description": "Forecast.", "input_schema": schema(get_weather)}
    with pytest.raises(ValueError, match="unknown style"):
        tool(get_weather, style="gemini")
    with pytest.raises(ValueError, match="tool name"):
        tool(get_weather, name="get weather!")


def test_type_hints_become_json_schema():
    def f(
        a: list[str],
        b: dict[str, int],
        c: Optional[float],
        d: int | str,
        e: Unit,
        f: Place,
        g: Filters,
        h: Annotated[bool, "Send an email too."],
        i: tuple[float, float],
        j: Any,
        k: list,
        m: str | None = None,
    ):
        """Do it."""

    p = schema(f)["properties"]
    assert p["a"] == {"type": "array", "items": {"type": "string"}}
    assert p["b"] == {"type": "object", "additionalProperties": {"type": "integer"}}
    assert p["c"] == {"anyOf": [{"type": "number"}, {"type": "null"}]}
    assert p["d"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    assert p["e"] == {"type": "string", "enum": ["c", "f"]}
    assert p["f"] == {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}}, "required": ["city"], "additionalProperties": False}
    assert p["g"] == {"type": "object", "properties": {"max_price": {"type": "number"}, "tags": {"type": "array", "items": {"type": "string"}}}, "additionalProperties": False}
    assert p["h"] == {"type": "boolean", "description": "Send an email too."}
    assert p["i"] == {"type": "array", "prefixItems": [{"type": "number"}, {"type": "number"}], "minItems": 2, "maxItems": 2}
    assert p["j"] == {} and p["k"] == {"type": "array"}
    assert p["m"] == {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
    assert schema(f)["required"] == list("abcdefghijk")


def test_rest_style_docstrings_and_enum_defaults():
    def book(room: str, unit: Unit = Unit.C):
        """Book a room.

        :param room: The room name.
        :param Unit unit: The unit to report in.
        """

    properties = schema(book)["properties"]
    assert properties["room"]["description"] == "The room name."
    assert properties["unit"] == {"type": "string", "enum": ["c", "f"], "description": "The unit to report in.", "default": "c"}
    assert tool(book)["function"]["description"] == "Book a room."


def test_functions_that_cannot_be_described_are_refused():
    def no_hint(x):
        """Doc."""

    def star(*args: int):
        """Doc."""

    def odd_type(x: complex):
        """Doc."""

    def int_keys(x: dict[int, str]):
        """Doc."""

    def no_doc(x: int):
        pass

    for fn, message in [(no_hint, "add a type hint"), (star, "name each parameter"), (odd_type, "cannot describe the type"), (int_keys, "keys are strings")]:
        with pytest.raises(TypeError, match=message):
            schema(fn)
    with pytest.raises(ValueError, match="add a docstring"):
        tool(no_doc)


def test_invoke_calls_the_function_with_model_arguments():
    assert invoke(get_weather, '{"city": "Lisbon", "days": 3}') == "Lisbon:c:3"
    assert invoke(get_weather, {"city": "Porto", "unit": "f"}) == "Porto:f:1"

    def no_arguments() -> str:
        """Ping."""
        return "pong"

    assert invoke(no_arguments, "") == "pong"


def test_invoke_converts_enums_dataclasses_and_collections():
    def plan(place: Place, unit: Unit, stops: list[Place], point: tuple[float, float], tags: set[str], maybe: Optional[Unit] = None):
        """Plan."""
        return place, unit, stops, point, tags, maybe

    place, unit, stops, point, tags, maybe = invoke(plan, {"place": {"city": "Lisbon"}, "unit": "f", "stops": [{"city": "Porto", "country": "PT"}], "point": [38.7, -9.1], "tags": ["a", "a"], "maybe": "c"})
    assert place == Place("Lisbon") and unit is Unit.F and stops == [Place("Porto")]
    assert point == (38.7, -9.1) and tags == {"a"} and maybe is Unit.C


def test_invoke_explains_bad_arguments():
    cases = [
        ("{not json", "not valid JSON"),
        ("[1, 2]", "must be a JSON object"),
        ('{"town": "Lisbon"}', "unknown argument(s) for get_weather: town. Allowed: city, unit, days"),
        ('{"unit": "c"}', "missing required argument(s) for get_weather: city"),
    ]
    for arguments, message in cases:
        with pytest.raises(ToolError) as error:
            invoke(get_weather, arguments)
        assert message in str(error.value)

    def set_unit(unit: Unit):
        """Set."""

    with pytest.raises(ToolError, match="bad argument for set_unit"):
        invoke(set_unit, {"unit": "kelvin"})
