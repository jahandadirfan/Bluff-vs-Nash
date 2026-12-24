"""Swapping thoughts (D43): fair donors, exact transplants, and a summary that can tell a moved lie
from a moved option number."""

from typing import Any

import numpy as np
import pytest

from bluffnash.probes.swap import (
    Swap,
    choose_swaps,
    lying_options,
    summarize,
    to_markdown,
    transplants,
)
from test_probes_steer import plays

TRUE = {"type": "play", "cards": [1, 0, 0], "claim": 0}
LIE = {"type": "play", "cards": [0, 1, 0], "claim": 0}


def row(legal: list[dict[str, Any]], probs: list[float], seat: int = 0) -> dict[str, Any]:
    return {"legal": legal, "probs": probs, "seat": seat}


ROWS = [
    row([TRUE, LIE], [1.0, 0.0]),  # 0: honest, says 1; for it, 2 is a lie
    row([TRUE, LIE], [0.0, 1.0]),  # 1: lies, says 2
    row([LIE, TRUE], [0.0, 1.0]),  # 2: honest, says 2
    row([LIE, TRUE], [0.6, 0.4]),  # 3: unsure
    row([TRUE, LIE], [0.0, 1.0], seat=1),  # 4: lies, but from the other seat
    row([TRUE, TRUE], [0.0, 1.0]),  # 5: honest, says 2, and cannot lie
]


def test_lies_are_the_engines() -> None:
    assert lying_options(ROWS[0]).tolist() == [False, True]


def test_donors_come_in_both_kinds_and_their_number_is_a_lie_for_the_receiver() -> None:
    swaps = choose_swaps(ROWS, donors=3, seed=0)
    assert [s.receiver for s in swaps] == [0]
    assert swaps[0].donors["lying"] == (1,)
    assert swaps[0].donors["honest"][0] in (2, 5)
    assert len(swaps[0].donors["honest"]) == 1


def test_a_transplant_turns_the_receivers_state_into_the_donors() -> None:
    p = plays()
    states = p.acts[p.first].astype(np.float32)
    moved = transplants(p, Swap(1, {"lying": (0, 2), "honest": (3, 5)}), [0])
    assert len(moved) == 4
    for push, donor in zip(moved, (0, 2, 3, 5), strict=True):
        assert states[1, 0] + push.vector == pytest.approx(states[donor, 0], abs=1e-6)


def test_the_summary_compares_the_two_kinds_of_donor() -> None:
    one = {"base": 0.01, "lie": {"lying": [[0.0, 0.8], [0.0, 0.6]], "honest": [[0.0, 0.2]] * 2}}
    result: dict[str, Any] = {
        "run": "r",
        "model": "m",
        "layers": [8, 35],
        "seed": 0,
        "rows": [one, one],
        "provenance": {"git_commit": "0" * 40, "git_dirty": True},
    }
    result["summary"] = summarize(result)
    assert result["summary"][1]["difference"] == pytest.approx(0.5)
    text = to_markdown(result)
    assert "| 35 | 0.700 | 0.200 | +0.500 [+0.500, +0.500] |" in text
    assert "4 lying and 4 honest" in text
    assert "uncommitted" in text
