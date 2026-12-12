"""Player actions. Immutable and hashable so they can be compared, stored and used as dict keys."""

from dataclasses import dataclass
from typing import Any

from bluffnash.engine.cards import Counts, total


@dataclass(frozen=True, slots=True)
class Play:
    """Put ``cards`` face down and claim they are all of rank ``claim``."""

    cards: Counts
    claim: int

    @property
    def size(self) -> int:
        return total(self.cards)

    @property
    def is_lie(self) -> bool:
        """True if any card played is not the claimed rank (a partial lie is a lie)."""
        return self.cards[self.claim] != self.size


@dataclass(frozen=True, slots=True)
class Challenge:
    """Call bluff on the pending claim."""


@dataclass(frozen=True, slots=True)
class Decline:
    """Let the pending claim stand."""


@dataclass(frozen=True, slots=True)
class Pass:
    """Make no play this turn (same_rank followers, or a player who cannot legally play)."""


Action = Play | Challenge | Decline | Pass

CHALLENGE = Challenge()
DECLINE = Decline()
PASS = Pass()


def action_to_dict(action: Action) -> dict[str, Any]:
    match action:
        case Play(cards, claim):
            return {"type": "play", "cards": list(cards), "claim": claim}
        case Challenge():
            return {"type": "challenge"}
        case Decline():
            return {"type": "decline"}
        case Pass():
            return {"type": "pass"}


def action_from_dict(data: dict[str, Any]) -> Action:
    kind = data["type"]
    if kind == "play":
        return Play(tuple(data["cards"]), int(data["claim"]))
    singletons: dict[str, Action] = {"challenge": CHALLENGE, "decline": DECLINE, "pass": PASS}
    if kind not in singletons:
        raise ValueError(f"unknown action type {kind!r}")
    return singletons[kind]
