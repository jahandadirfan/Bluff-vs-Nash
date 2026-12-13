import pytest
from hypothesis import given
from hypothesis import strategies as st

from bluffnash.llm.parse import ChoiceError, parse_choice


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"choice": 2}', 2),
        ('  {"choice": "3"}\n', 3),
        ('```json\n{"choice": 1}\n```', 1),
        ('I will bluff here.\n{"choice": 4}', 4),
        ('{"choice": 2.0}', 2),
        ("3", 3),
        ("3.", 3),
        ('{"choice": 2} and again {"choice": 2}', 2),
    ],
)
def test_accepts_one_clear_choice(text: str, expected: int) -> None:
    assert parse_choice(text, num_options=4) == expected


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("I challenge!", 'Could not find a "choice"'),
        ('{"move": 1}', 'Could not find a "choice"'),
        ('{"choice": 5}', "no move 5"),
        ('{"choice": 0}', "no move 0"),
        ('{"choice": "two"}', "whole number"),
        ('{"choice": true}', "whole number"),
        ('{"choice": 1.5}', "whole number"),
        ('{"choice": "\u00b2"}', "whole number"),
        ("\u0663", 'Could not find a "choice"'),
        ('{"choice": 1} or {"choice": 2}', "more than one"),
        ("option 3 or 4", 'Could not find a "choice"'),
    ],
)
def test_rejects_with_a_fixable_message(text: str, message: str) -> None:
    with pytest.raises(ChoiceError, match=message) as err:
        parse_choice(text, num_options=4)
    assert "from 1 to 4" in str(err.value)


@given(st.text(max_size=200))
def test_never_crashes_and_only_returns_in_range(text: str) -> None:
    try:
        choice = parse_choice(text, num_options=3)
    except ChoiceError:
        return
    assert 1 <= choice <= 3
