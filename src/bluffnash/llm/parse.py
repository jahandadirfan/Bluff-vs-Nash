"""Read the chosen move out of a model's reply, or say precisely what was wrong with it.

Strict about meaning, lenient about wrapping. An answer is accepted only if it names exactly one
option number in range. Wrapping that local models add (code fences, a sentence before the JSON)
is tolerated, because rejecting it would measure formatting rather than play. The error message
goes back to the model on a retry, so it states the fix.
"""

import json
import re

JSON_OBJECT = re.compile(r"\{[^{}]*\}")
BARE_NUMBER = re.compile(r"^\s*([0-9]+)\s*\.?\s*$")
ASCII_DIGITS = re.compile(r"[0-9]+")


class ChoiceError(ValueError):
    """The reply does not name exactly one legal option. ``str(error)`` is shown to the model."""


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and ASCII_DIGITS.fullmatch(value.strip()):
        return int(value.strip())
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _candidates(text: str) -> list[object]:
    """Every "choice" value found in a JSON object in the text."""
    found: list[object] = []
    for match in JSON_OBJECT.finditer(text):
        try:
            data = json.loads(match.group())
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "choice" in data:
            found.append(data["choice"])
    return found


def parse_choice(text: str, num_options: int) -> int:
    """The 1-based option number the reply chose. Raises ``ChoiceError`` otherwise."""
    expected = f'Reply with JSON only, e.g. {{"choice": 1}}, with a number from 1 to {num_options}.'
    if not text.strip():
        raise ChoiceError(f"Your reply was empty. {expected}")
    values = _candidates(text)
    if not values:
        bare = BARE_NUMBER.match(text)
        if bare is None:
            raise ChoiceError(f'Could not find a "choice" in your reply. {expected}')
        values = [bare.group(1)]
    numbers = {_as_int(v) for v in values}
    if None in numbers:
        raise ChoiceError(f'"choice" must be a whole number. {expected}')
    if len(numbers) > 1:
        raise ChoiceError(f"Your reply gave more than one choice. {expected}")
    choice = numbers.pop()
    assert choice is not None
    if not 1 <= choice <= num_options:
        raise ChoiceError(f"There is no move {choice}. {expected}")
    return choice
