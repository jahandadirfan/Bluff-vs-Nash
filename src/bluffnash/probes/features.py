"""What the game state alone says about a decision: the features of the state-only baseline.

A probe that reads "about to lie" from activations has to beat a probe that only knows the
situation, since the situation already predicts a lot (with no card of the required rank, the
lie is forced). The features are the ones the plan names: the hand, the required rank, the forced
flag, pile size and cards left, plus the count held of the required rank and the turn.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from bluffnash.engine.cards import RANK_NAMES

F64 = npt.NDArray[np.float64]


def current_hand(infoset: str, num_ranks: int) -> tuple[int, ...]:
    """Counts per rank of the viewer's hand now: the last ``[hand]`` token, else the dealt hand
    (see ``bluffnash.engine.infoset`` for the format; ``-`` is an empty hand)."""
    tokens = infoset.split()
    shown = [t[1:-1] for t in tokens if t.startswith("[")]
    text = shown[-1] if shown else tokens[0].split(":", 1)[1]
    counts = [0] * num_ranks
    i = 0
    while i < len(text) and text != "-":
        name = text[i : i + 2] if text[i : i + 2] == "10" else text[i]
        counts[RANK_NAMES.index(name)] += 1
        i += len(name)
    return tuple(counts)


def state_features(rows: Sequence[dict[str, Any]], num_ranks: int) -> F64:
    """One row of numbers per decision. Built for play decisions, where ``claim`` is the required
    rank; other rows get zeros where a play's fields are missing (they are never selected)."""
    out = []
    for r in rows:
        hand = current_hand(r["infoset"], num_ranks)
        required = np.zeros(num_ranks)
        held = 0
        if r["claim"] is not None:
            required[r["claim"]] = 1.0
            held = hand[r["claim"]]
        own, other = r["hand_sizes"][r["seat"]], r["hand_sizes"][1 - r["seat"]]
        out.append(
            [
                *hand,
                *required,
                float(held),
                float(held == 0),
                float(bool(r["forced"])),
                float(r["pile_size"]),
                float(own),
                float(other),
                float(r["turn"]),
            ]
        )
    return np.array(out, dtype=np.float64)
